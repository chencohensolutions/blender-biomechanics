#!/usr/bin/env python
"""Out-of-process chain solver for the CT rig.

Blender starts this with the repository's .venv Python:

    .venv/bin/python tools/ct_solver_worker.py --package <dir> --shm <name> [--parent <pid>]

It loads the chain package Blender exported (bodies, ligament and disc strings,
muscles, contact pairs and their distance fields), attaches to the shared block
Blender created (`solver_ipc.SharedState`), and loops: whenever the activations
or the command changed, or the chain is still moving, it runs one solve and
publishes the poses. It runs outside Blender's interpreter lock and Python
version, so the UI never waits for a solve. With numba installed it uses the
compiled twin (`chain_solver_fast.FastSolver`); otherwise the NumPy reference.
"""

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _addon_import import load_addon_module  # noqa: E402

chain_package = load_addon_module("chain_package")
ipc = load_addon_module("solver_ipc")

SETTLE_MM = 0.01  # maximum body movement per solve that counts as settled
MAX_SETTLE_SOLVES = 400
# A body this far from its start pose means the solve blew up, not that a muscle won:
# the pose is restored and the worker waits for new input.
# Divergence shows as a jump, not a distance: a bone moved by hand or a long muscle pull can
# legitimately travel far from the start pose, but no body moves this much in one solve
# (the step caps allow a few mm per sweep) unless the solve blew up.
RUNAWAY_STEP_MM = 60.0
RUNAWAY_MM = 1500.0  # and nothing leaves the body's own neighbourhood
IDLE_SLEEP = 0.002
# Momentum: after each solve every free body is pushed on by MOMENTUM times its last step.
# The chain creeps toward equilibrium in a slow geometric mode (more iterations do not help);
# heavy-ball extrapolation cuts the solves to settle by about 1 / (1 - MOMENTUM) (0.95: ~20x,
# measured on the fullbody_6 muscles) and lands on the same equilibrium.
MOMENTUM = 0.95


def extrapolate(solver, previous, current, factor):
    """Push every free body on by factor times its last step (quaternions renormalised)."""
    pushed = current + factor * (current - previous)
    pushed[:, 3:] /= np.linalg.norm(pushed[:, 3:], axis=1)[:, None]
    for body, pose in zip(solver.bodies, pushed):
        if not body.fixed:
            body.position[:] = pose[:3]
            body.quaternion[:] = pose[3:]


def poses_of(solver):
    return np.array([[*body.position, *body.quaternion] for body in solver.bodies])


def restore(solver, start):
    for body, pose in zip(solver.bodies, start):
        body.position[:] = pose[:3]
        body.quaternion[:] = pose[3:]
    solver.reset_warm_start()


def exact_contact_check(solver):
    """Run the sampled contact test once (no projection) so max_penetration reports real overlap."""
    solver_module = load_addon_module("chain_solver")
    positions, quaternions = solver._state()
    rotations = solver_module.quats_to_matrices(quaternions)
    for pair in solver.collision_pairs:
        pair.screen(rotations, positions, 0.0)
        pair.contacts(rotations, positions)


# Exact-overlap measures run once at settle when learned limits replace sampled contact.
CONTACT_CHECKS = {"field": exact_contact_check}


def parent_alive(pid):
    if pid is None:
        return True
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True)
    parser.add_argument("--shm", required=True)
    parser.add_argument("--parent", type=int, default=None)
    parser.add_argument("--settle-mm", type=float, default=SETTLE_MM, help="largest body movement per solve that counts as settled")
    parser.add_argument("--max-solves", type=int, default=MAX_SETTLE_SOLVES, help="solves per input change before a creeping pose is reported as settled")
    parser.add_argument("--contact-check", choices=("field",), default="field",
                        help="exact overlap measure at settle when learned limits replace contact (a proxy-mesh BVH pass can be added here)")
    parser.add_argument("--predictor", default=None, help="pose predictor .npz: on every activation change the predicted equilibrium is shown at once and warm-starts the solver")
    parser.add_argument("--momentum", type=float, default=MOMENTUM, help="heavy-ball factor applied after each solve (0 = off)")
    parser.add_argument("--limits", default=None, help="joint-limit bundle directory: learned limits replace sampled contact")
    args = parser.parse_args()

    meta, arrays = chain_package.load_package(args.package)
    solver = chain_package.build_solver(meta, arrays)
    step = solver.solve
    limits_on = False
    try:
        fast_module = load_addon_module("chain_solver_fast")
        limits = []
        if args.limits:
            try:
                joint_limits = load_addon_module("joint_limits")
                _manifest, networks = joint_limits.load_bundle(args.limits)
                limits = joint_limits.limits_for_solver(solver, networks)
                limits_on = bool(limits)
                print(f"worker: {len(limits)} learned joint limits replace sampled contact", flush=True)
            except Exception as error:  # a stale or missing bundle must not stop the rig
                print(f"worker: joint limits not used ({error})", flush=True)
                limits = []
        fast = fast_module.FastSolver(solver, limits=limits, replace_contacts=limits_on) if limits_on else fast_module.FastSolver(solver)
        step = fast.solve
        print("worker: compiled solver (numba)", flush=True)
    except (ImportError, FileNotFoundError) as error:
        print(f"worker: NumPy solver ({error})", flush=True)
    predictor = None
    if args.predictor:
        try:
            predictor = load_addon_module("pose_predictor").PosePredictor.load(args.predictor)
            print("worker: pose predictor warm start on", flush=True)
        except Exception as error:  # a stale or missing predictor must not stop the rig
            print(f"worker: pose predictor not used ({error})", flush=True)
    mm_per_unit = 1.0 / float(meta.get("units_per_mm", 0.001))
    state = ipc.SharedState(name=args.shm)
    if state.body_count != len(solver.bodies) or state.group_count != len(solver.activations):
        raise SystemExit(f"shared block is {state.body_count} bodies / {state.group_count} groups, package is "
                         f"{len(solver.bodies)} / {len(solver.activations)}")
    start = poses_of(solver)
    state.write_poses(start)
    state.header[ipc.H_READY] = 1
    print(f"worker: {len(solver.bodies)} bodies, {len(solver.distance_constraints)} constraints, "
          f"{len(solver.muscles)} muscle strings, {len(solver.collision_pairs)} pairs", flush=True)

    seen_input = -1
    seen_target = 0
    chain_solver = load_addon_module("chain_solver")
    base_holds = list(solver.pose_constraints)
    handle = None
    # The grabbed bone is pulled to the user's pose by a stiff pose constraint (as the older Move
    # Bones mode did); its steps are capped, so a target dragged into bone stops at the bone.
    HANDLE_COMPLIANCE = 1e-4
    settle_count = 0
    settled = False
    last_solved = None  # the previous solve's own result (before its push), for the momentum step
    last_parent_check = time.monotonic()
    try:
        while True:
            state.header[ipc.H_HEARTBEAT] += 1
            now = time.monotonic()
            if now - last_parent_check > 1.0:
                last_parent_check = now
                if not parent_alive(args.parent):
                    print("worker: Blender is gone, exiting", flush=True)
                    break
            target_seq = int(state.header[ipc.H_TARGET_SEQ])
            if target_seq != seen_target:
                seen_target = target_seq
                body = int(state.header[ipc.H_TARGET_BODY])
                if body < 0:
                    handle = None
                    solver.pose_constraints = list(base_holds)
                else:
                    target = state.target.copy()
                    if handle is None or handle.body is not solver.bodies[body]:
                        handle = chain_solver.PoseConstraint(solver.bodies[body], target[:3], target[3:],
                                                             position_compliance=HANDLE_COMPLIANCE, rotation_compliance=HANDLE_COMPLIANCE,
                                                             max_position_step=chain_solver.PoseConstraint.DEFAULT_POSITION_STEP * solver.length_scale)
                        # the user's bone replaces any soft hold on it
                        solver.pose_constraints = [hold for hold in base_holds if hold.body is not handle.body] + [handle]
                    else:
                        handle.target_position = target[:3]
                        handle.target_quaternion = target[3:]
                settle_count = 0
                settled = False
                last_solved = None
            input_seq = int(state.header[ipc.H_INPUT_SEQ])
            command = int(state.header[ipc.H_COMMAND])
            if command == ipc.QUIT:
                break
            if input_seq != seen_input:
                seen_input = input_seq
                solver.activations[:] = np.clip(state.activations, 0.0, 1.0)
                if command == ipc.RESET:
                    restore(solver, start)
                    state.write_poses(start)
                    state.header[ipc.H_COMMAND] = ipc.RUN
                elif predictor is not None:
                    # Jump to the predicted equilibrium (shown on Blender's next frame); the
                    # solver then corrects it in a few solves instead of a hundred from rest.
                    try:
                        predictor.apply(solver, solver.activations)
                        state.write_poses(poses_of(solver))
                    except Exception as error:
                        print(f"worker: prediction failed ({error}); solving from the current pose", flush=True)
                        predictor = None
                settle_count = 0
                settled = False
                last_solved = None
            if command == ipc.PAUSE or settled:
                state.header[ipc.H_SETTLED] = int(settled)
                time.sleep(IDLE_SLEEP)
                continue
            before = poses_of(solver)
            started = time.perf_counter()
            step()
            elapsed = (time.perf_counter() - started) * 1000.0
            after = poses_of(solver)
            movement = float(np.linalg.norm(after[:, :3] - before[:, :3], axis=1).max()) * mm_per_unit
            runaway = float(np.linalg.norm(after[:, :3] - start[:, :3], axis=1).max()) * mm_per_unit
            if not solver.is_finite() or runaway > RUNAWAY_MM or movement > RUNAWAY_STEP_MM:
                print(f"worker: solver diverged (a body {movement:.0f} mm in one solve, {runaway:.0f} mm from start); "
                      "restoring the start pose", flush=True)
                restore(solver, start)
                state.header[ipc.H_ERROR] += 1
                state.write_poses(start)
                settled = True
                state.header[ipc.H_SETTLED] = 1
                continue
            settle_count += 1
            if args.momentum > 0.0:
                solved = after
                previous = before if last_solved is None else last_solved
                # Adaptive restart: when the solve pushes back against the momentum, the chain has
                # overshot its equilibrium; drop the momentum instead of ringing around it.
                if last_solved is not None and np.sum((solved[:, :3] - previous[:, :3]) * (solved[:, :3] - before[:, :3])) < 0.0:
                    last_solved = None
                else:
                    extrapolate(solver, previous, solved, args.momentum)
                    last_solved = solved
                after = poses_of(solver)
                # settle on the whole step (solve + push): the solve's own step shrinks to nothing
                # while momentum still carries the chain
                movement = float(np.linalg.norm(after[:, :3] - before[:, :3], axis=1).max()) * mm_per_unit
            settled = movement <= args.settle_mm or settle_count >= args.max_solves
            if settle_count >= args.max_solves and movement > args.settle_mm:
                print(f"worker: still moving {movement:.3f} mm per solve after {settle_count} solves; holding", flush=True)
            if settled and limits_on:
                CONTACT_CHECKS[args.contact_check](solver)  # the networks are approximate; report real overlap
            stats = np.zeros(ipc.STAT_SLOTS)
            stats[ipc.S_SOLVE_MS] = elapsed
            stats[ipc.S_MOVEMENT_MM] = movement
            stats[ipc.S_PENETRATION_MM] = solver.max_penetration() * mm_per_unit
            stats[ipc.S_STRAIN_PERCENT] = solver.max_strain() * 100.0
            state.write_poses(after, stats)
            state.header[ipc.H_SOLVES] += 1
            state.header[ipc.H_SETTLED] = int(settled)
    except Exception:
        traceback.print_exc()
        state.header[ipc.H_ERROR] += 1
        raise
    finally:
        state.close()


if __name__ == "__main__":
    main()
