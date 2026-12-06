#!/usr/bin/env python
"""Compare the chain solver with sampled contacts, learned limits, and both (headless).

    .venv/bin/python tools/bench_joint_limits.py --package <dir> --limits <dir> [--solves 40] [--muscle erector]

Loads the chain package, sets gravity to zero (the click-to-move configuration),
activates the muscle groups whose label contains `--muscle`, and runs the same
sequence of solves in three configurations:

    contacts   sampled distance-field contacts only (today's solver)
    both       learned joint limits projected before the sampled contacts
    limits     learned joint limits only, exact contact skipped

For each it reports time per solve, the exact maximum penetration measured
afterwards with the distance fields, how far the final poses differ from the
`contacts` run, and how much the bones jitter between the last solves.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _addon_import import load_addon_module  # noqa: E402

chain_package = load_addon_module("chain_package")
joint_limits = load_addon_module("joint_limits")


def exact_penetration_mm(solver):
    """Deepest overlap over all pairs from the fields themselves (mm, positive = overlap)."""
    units_per_mm = getattr(solver, "length_scale", 1.0) / 1000.0
    rotations = joint_limits.quats_to_matrices(np.array([b.quaternion for b in solver.bodies]))
    positions = np.array([b.position for b in solver.bodies])
    worst = 0.0
    for pair in solver.collision_pairs:
        a, b = pair.body_a.index, pair.body_b.index
        t_rel, r_rel = joint_limits.relative_pose(positions[a], rotations[a], positions[b], rotations[b])
        clearance = joint_limits.pair_clearance(pair.field_a, pair.samples_a, pair.field_b, pair.samples_b, t_rel[None], r_rel[None])[0]
        worst = max(worst, -clearance / units_per_mm)
    return worst


def run(meta, arrays, mode, networks, activations, solves, margin_mm, fast=False):
    solver = chain_package.build_solver(meta, arrays, gravity=(0.0, 0.0, 0.0))
    limits = []
    if mode != "contacts":
        limits = joint_limits.limits_for_solver(solver, networks, margin_mm)
    if fast:
        chain_solver_fast = load_addon_module("chain_solver_fast")
        engine = chain_solver_fast.FastSolver(solver, limits=limits, replace_contacts=(mode == "limits"))
        solver.joint_limits = limits
    else:
        engine = solver
        if limits:
            joint_limits.attach_limits(solver, limits, replace_contacts=(mode == "limits"))
    solver.activations[:] = activations
    free = [b for b in solver.bodies if not b.fixed]
    history = []
    if fast:
        engine.solve()  # compile outside the timing
    started = time.perf_counter()
    for _ in range(solves):
        engine.solve()
        history.append(np.array([b.position for b in free]))
    elapsed = (time.perf_counter() - started) / solves
    jitter = np.linalg.norm(history[-1] - history[-2], axis=1).max() if solves > 1 else 0.0
    units_per_mm = getattr(solver, "length_scale", 1.0) / 1000.0
    return {
        "solver": solver,
        "ms_per_solve": elapsed * 1000.0,
        "penetration_mm": exact_penetration_mm(solver),
        "final": history[-1],
        "jitter_mm": jitter / units_per_mm,
        "units_per_mm": units_per_mm,
        "limit_clearances": [l.last_clearance_mm for l in getattr(solver, "joint_limits", [])],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", required=True)
    parser.add_argument("--limits", required=True, help="directory written by train_joint_limits.py")
    parser.add_argument("--solves", type=int, default=40)
    parser.add_argument("--muscle", default="erector", help="substring of the muscle group label to activate")
    parser.add_argument("--activation", type=float, default=0.6)
    parser.add_argument("--margin-mm", type=float, default=None, help="override the per-pair suggested margin")
    parser.add_argument("--fast", action="store_true", help="run the Numba FastSolver instead of the NumPy solver")
    args = parser.parse_args(argv)

    meta, arrays = chain_package.load_package(args.package)
    _manifest, networks = joint_limits.load_bundle(args.limits)
    labels = meta.get("muscle_group_labels") or [" ".join(map(str, g)) for g in meta["muscle_groups"]]
    activations = np.zeros(len(meta["muscle_groups"]))
    chosen = [i for i, label in enumerate(labels) if args.muscle.lower() in str(label).lower()]
    activations[chosen] = args.activation
    print(f"{len(chosen)} muscle groups matching '{args.muscle}' at activation {args.activation}, gravity off, {args.solves} solves")

    results = {}
    for mode in ("contacts", "both", "limits"):
        results[mode] = run(meta, arrays, mode, networks, activations, args.solves, args.margin_mm, fast=args.fast)
    base = results["contacts"]["final"]
    print(f"{'mode':>9} | {'ms/solve':>8} | {'exact penetration mm':>20} | {'pose diff vs contacts mm':>24} | {'jitter mm':>9}")
    for mode, r in results.items():
        diff = np.linalg.norm(r["final"] - base, axis=1).max() / r["units_per_mm"]
        print(f"{mode:>9} | {r['ms_per_solve']:8.1f} | {r['penetration_mm']:20.2f} | {diff:24.2f} | {r['jitter_mm']:9.3f}")
    clearances = results["limits"]["limit_clearances"]
    if clearances:
        print(f"predicted clearance after the limits-only run: min {min(clearances):.2f} mm, median {np.median(clearances):.2f} mm")


if __name__ == "__main__":
    main()
