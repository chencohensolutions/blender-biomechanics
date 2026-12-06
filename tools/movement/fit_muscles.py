"""Muscle recipe: the contractions that bring the rig closest to the target pose.

The pose predictor (activations -> settled pose) is fitted backwards: which activation levels,
each between 0 and 1 and as few as possible, give trunk bones closest to the To pose. The
answer is then checked in the real solver, the fit is corrected by what the predictor got
wrong, and what is still off afterwards is listed as "what the muscles cannot do".

    .venv/bin/python tools/movement/fit_muscles.py                  # Scan -> last pose
    .venv/bin/python tools/movement/fit_muscles.py --to "L3 apex" --muscles 10

Writes biomechanics_cache/movement_fit.json (read by the Movement Report; also holds the
recipe that Movement > Apply Muscle Recipe sends to the running rig) and movement_fit.npz
(the pose the solver settles in, loaded with Movement > Load Solver Poses).
The pelvis is the base: the target is compared with its pelvis on the rig's pelvis.
"""

import argparse
import json
import os
import time

import numpy as np

import solve_common as sc

mm = sc.mm
pose_predictor = sc.load_addon_module("pose_predictor")


class Fit:
    """Least squares on the predictor's outputs for the trunk bones, activations boxed to 0..1."""

    def __init__(self, predictor, rows, weights, allowed):
        self.p = predictor
        self.rows = np.asarray(rows)  # indices into the predictor's free bodies
        self.weights = np.asarray(weights, dtype=np.float64)  # (len(rows), 6)
        self.allowed = np.asarray(allowed, dtype=bool)
        self.count = len(predictor.in_scale)

    def forward(self, a):
        p = self.p
        hidden = []
        x = (a / p.in_scale)[None, :]
        for w, b in zip(p.weights[:-1], p.biases[:-1]):
            x = np.tanh(x @ w + b)
            hidden.append(x)
        out = (x @ p.weights[-1] + p.biases[-1])[0] * p.out_std + p.out_mean
        if p.linear is not None:
            out = out + a @ p.linear
        return out.reshape(-1, 6), hidden

    def loss(self, a, target, l1):
        out, hidden = self.forward(a)
        residual = np.zeros_like(out)
        residual[self.rows] = (out[self.rows] - target) * self.weights
        value = 0.5 * float((residual ** 2).sum()) / len(self.rows)
        p = self.p
        g_out = np.zeros_like(out)
        g_out[self.rows] = residual[self.rows] * self.weights / len(self.rows)
        g_out = g_out.reshape(-1)
        grad = g_out @ p.linear.T if p.linear is not None else np.zeros(self.count)
        g = (g_out * p.out_std) @ p.weights[-1].T
        for layer in range(len(hidden) - 1, -1, -1):
            g = (g * (1.0 - hidden[layer][0] ** 2)) @ p.weights[layer].T
        grad = grad + g / p.in_scale
        return value + l1 * float(a.sum()), grad + l1

    def solve(self, target, l1, start=None, free=None, steps=1500, rate=0.02):
        """Projected Adam from `start`; only the muscles in `free` may be used."""
        free = self.allowed if free is None else (np.asarray(free, dtype=bool) & self.allowed)
        a = np.zeros(self.count) if start is None else np.where(free, np.clip(start, 0.0, 1.0), 0.0)
        m = np.zeros(self.count)
        v = np.zeros(self.count)
        best, best_value = a.copy(), float("inf")
        for step in range(1, steps + 1):
            value, grad = self.loss(a, target, l1)
            if value < best_value:
                best, best_value = a.copy(), value
            grad = np.where(free, grad, 0.0)
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad * grad
            a = np.clip(a - rate * (m / (1.0 - 0.9 ** step)) / (np.sqrt(v / (1.0 - 0.999 ** step)) + 1e-8), 0.0, 1.0)
            a[~free] = 0.0
        return best

    def recipe(self, target, l1, most, start=None):
        """Sparse fit: all allowed muscles with an L1 price, then the strongest `most` refitted alone."""
        a = self.solve(target, l1, start=start)
        keep = np.zeros(self.count, dtype=bool)
        order = np.argsort(-a)
        keep[[i for i in order[:most] if a[i] > 0.02]] = True
        a = self.solve(target, l1 * 0.1, start=a, free=keep, steps=800)
        a[a < 0.02] = 0.0
        return a


def trunk_muscles(session, labels):
    """Muscle groups that can move the trunk: a string end on a spine bone, rib or the sternum.

    Jaw and tongue-bone muscles are left out, and so are muscles that only reach the pelvis,
    which is the fixed base here.
    """
    trunk = {session.index[n] for n in sc.TRUNK if n in session.index}
    skip = {session.index[n] for n in ("mandible", "hyoid") if n in session.index}
    arrays = session.arrays
    allowed = np.zeros(len(labels), dtype=bool)
    barred = np.zeros(len(labels), dtype=bool)
    for a, b, group in zip(arrays["m_a"], arrays["m_b"], arrays["m_group"]):
        if int(a) in trunk or int(b) in trunk:
            allowed[int(group)] = True
        if int(a) in skip or int(b) in skip:
            barred[int(group)] = True
    return allowed & ~barred


def encode(session, pose, rows, free):
    """Predictor-style targets (mm, degrees from the rest pose) of the bones in `rows`."""
    names = [session.names[free[r]] for r in rows]
    posed = [session.body_pose(n, pose[n]) for n in names]
    index = [free[r] for r in rows]
    return pose_predictor.pose_targets(np.array([p for p, _q in posed]), np.array([q for _p, q in posed]), session.arrays["body_position"][index],
                                       session.arrays["body_quaternion"][index], session.units_per_mm)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sc.add_common_arguments(parser)
    parser.add_argument("--predictor", default=None, help="pose predictor .npz (default: <cache>/ct_pose_predictor_fullbody_6/pose_predictor.npz)")
    parser.add_argument("--muscles", type=int, default=16, help="most muscles in the recipe")
    parser.add_argument("--price", type=float, default=0.3, help="L1 price of activation (higher = fewer, weaker contractions)")
    parser.add_argument("--rounds", type=int, default=3, help="solver checks; each corrects the fit by the predictor's error")
    parser.add_argument("--out", default=None, help="output .json (default: <cache>/movement_fit.json)")
    args = parser.parse_args(argv)

    data, start, target, pose_a, pose_b = sc.load_poses(args)
    units_mm = float(data.get("mm", 1000.0))
    points = sc.sample_points(data)
    session = sc.Session(args.cache, args.package, args.limits)
    predictor = pose_predictor.PosePredictor.load(args.predictor or sc.cache_path(args.cache, sc.PREDICTOR))
    labels = [str(label) for label in (session.meta.get("muscle_group_labels") or [g for g, _side in session.meta["muscle_groups"]])]
    if len(predictor.in_scale) != len(labels) or len(predictor.neutral_positions) != len(session.names):
        raise SystemExit("the pose predictor was trained on a different rig (muscle or bone count differs)")

    # The rig's pelvis is the base: both poses are compared with their pelvis on the rest pelvis.
    rest = session.neutral
    pose_a, pose_b = sc.on_pelvis(rest, pose_a), sc.on_pelvis(rest, pose_b)
    free = [int(i) for i in predictor.free_indices]
    rows = [r for r, i in enumerate(free) if session.names[i] in sc.TRUNK and session.names[i] in pose_b]
    bones = [session.names[free[r]] for r in rows]
    goal = encode(session, pose_b, rows, free)
    reach = np.array([np.sqrt(((points[n] - points[n].mean(axis=0)) ** 2).sum(axis=1).mean()) * units_mm if n in points else 30.0 for n in bones])
    weights = np.concatenate([np.ones((len(rows), 3)), np.repeat((reach * np.pi / 180.0)[:, None], 3, axis=1)], axis=1)  # a degree counts as the mm it moves the bone's surface
    fit = Fit(predictor, rows, weights, trunk_muscles(session, labels))
    print(f"{start} -> {target}: fitting {int(fit.allowed.sum())} trunk muscles to {len(bones)} bones")

    def off(pose):
        return {n: sc.apart_mm(points[n], pose[n], pose_b[n], units_mm) for n in bones if n in points and n in pose}

    needed = off(pose_a)
    aim = goal.copy()
    best = None
    activations = None
    started = time.time()
    for round_index in range(max(1, args.rounds)):
        activations = fit.recipe(aim, args.price, args.muscles, start=activations)
        predicted, _hidden = fit.forward(activations)
        # the real solver, started from the predicted pose
        session.release()
        session.set_pose(rest)
        session.anchor(rest)
        predictor.apply(session.solver, activations)
        session.solver.activations[:] = activations
        record = session.settle(args.max_solves, args.settle_mm)
        settled = session.matrices()
        left = off(settled)
        score = float(np.mean(list(left.values())))
        expected = float(np.sqrt((((predicted[rows] - goal) * weights) ** 2).sum(axis=1)).mean())
        print(f"round {round_index + 1}: {int((activations > 0).sum())} muscles, predictor expects {expected:.1f} mm off, solver gives {score:.1f} mm "
              f"({record['solves']} solves, {'settled' if record['converged'] else 'NOT settled'})")
        if best is None or score < best["score"]:
            best = {"score": score, "activations": activations.copy(), "settled": settled, "left": left, "record": record, "expected": expected}
        # what the predictor got wrong for this recipe shifts the next aim
        aim = goal - (encode(session, settled, rows, free) - predicted[rows])
    session.solver.activations[:] = 0.0

    mean_needed = float(np.mean(list(needed.values())))
    share = 1.0 - best["score"] / mean_needed if mean_needed > 1e-9 else 0.0
    order = np.argsort(-best["activations"])
    muscles = [{"muscle": labels[i], "level": float(best["activations"][i])} for i in order if best["activations"][i] > 0.0]
    worst = sorted(bones, key=lambda n: best["left"].get(n, 0.0), reverse=True)
    left_rows = [{"bone": n, "needed_mm": needed[n], "left_mm": best["left"][n]} for n in worst[:14] if best["left"].get(n, 0.0) > 0.5]
    by_group = []
    for group, names in sc.GROUPS.items():
        members = [n for n in names if n in best["left"]]
        if members:
            by_group.append({"group": group, "needed_mm": float(np.mean([needed[n] for n in members])), "left_mm": float(np.mean([best["left"][n] for n in members]))})
    lead = (f"Fitted backwards through the pose predictor and checked in the real solver: these {len(muscles)} contractions, held together from the rest pose, "
            f"take the trunk {max(share, 0.0) * 100:.0f}% of the way to {target} (average bone distance {mean_needed:.1f} mm before, {best['score']:.1f} mm after).")
    notes = [f"The quick predictor expected {best['expected']:.1f} mm; the solver's own answer is the one shown."]
    if not best["record"]["converged"]:
        notes.append(f"The solver had not fully settled after {best['record']['solves']} solves.")
    notes.append(f"Most stretched ligament string {best['record']['strain'] * 100:.0f}%. No gravity and no resting tone, as in the rig.")
    out = {"from": start, "to": target, "made": time.strftime("%Y-%m-%d %H:%M"),
           "fit": {"lead": lead, "muscles": muscles, "left": left_rows, "groups": by_group, "note": " ".join(notes), "share": share,
                   "needed_mm": mean_needed, "left_mm": best["score"], "solver": best["record"]}}
    path = args.out or sc.cache_path(args.cache, "movement_fit.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=1)
    names = session.names
    np.savez_compressed(os.path.splitext(path)[0] + ".npz", meta=np.array(json.dumps({"from": start, "to": target, "bones": names, "poses": ["Muscle recipe"]})),
                        pose_0=np.array([best["settled"][n] for n in names]), activations=best["activations"], labels=np.array(labels))
    print(f"\n{lead}\n")
    for row in muscles:
        print(f"  {row['muscle']:34s} {row['level'] * 100:4.0f}%")
    print("\nstill off most:")
    for row in left_rows[:8]:
        print(f"  {row['bone']:20s} needed {row['needed_mm']:6.1f} mm   still off {row['left_mm']:6.1f} mm")
    print(f"\nwrote {path}  ({time.time() - started:.0f} s)")


if __name__ == "__main__":
    main()
