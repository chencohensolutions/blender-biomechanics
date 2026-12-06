"""Remove the remaining bone overlaps from a solved pose with the least motion.

    .venv/bin/python tools/ct/atlas_neutral/no_overlap.py POSE.npz OUT.npz [--hold 1e-2]

Starts from POSE.npz (start, end, names, centers; end in world), holds every body softly
at that pose (compliance --hold), sets every contact pair's margin to zero (the package
allows -1 mm at the rib joints, which is what the remaining overlaps are), switches the
solver to exact sampled contact, and settles with momentum. Reports overlap before and
after, how far bodies moved, and the ligament strains. The result is the same pose with
every bone pushed out of its neighbour by the minimum amount.
"""

import sys

import numpy as np

sys.path.insert(0, "tools")
import importlib.util  # noqa: E402

from _addon_import import load_addon_module  # noqa: E402

spec = importlib.util.spec_from_file_location("w", "tools/ct_solver_worker.py")
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)
cp = load_addon_module("chain_package")
fm = load_addon_module("chain_solver_fast")
cs = load_addon_module("chain_solver")


def overlaps(solver, mmu):
    w.exact_contact_check(solver)
    return sorted(((pair.last_penetration * mmu, pair.body_a.name, pair.body_b.name) for pair in solver.collision_pairs), reverse=True)


def main(argv):
    pose_path, out_path = argv[0], argv[1]
    hold = float(argv[argv.index("--hold") + 1]) if "--hold" in argv else 5e-2
    meta, arr = cp.load_package("biomechanics_cache/ct_chain_package_fullbody_6")
    solver = cp.build_solver(meta, arr)
    mmu = 1.0 / meta["units_per_mm"]
    data = np.load(pose_path)
    names = [str(n) for n in data["names"]]
    end = data["end"]
    by = {b.name: b for b in solver.bodies}
    for name, row in zip(names, end):
        by[name].position[:] = row[:3]
        by[name].quaternion[:] = row[3:]
    solver.reset_warm_start()
    before = overlaps(solver, mmu)
    print("before: max overlap %.2f mm" % before[0][0], [(a, b, round(x, 2)) for x, a, b in before[:6] if x > 0.05])
    # hold every body where it is, softly; exact contact with zero margin does the pushing
    holds = []
    for b in solver.bodies:
        if b.fixed:
            continue
        holds.append(cs.PoseConstraint(b, b.position.copy(), b.quaternion.copy(), position_compliance=hold, rotation_compliance=hold, max_position_step=cs.PoseConstraint.DEFAULT_POSITION_STEP * solver.length_scale))
    solver.pose_constraints = holds
    for pair in solver.collision_pairs:
        pair.margin = 0.0
    engine = fm.FastSolver(solver)  # sampled contacts, no learned limits
    start = w.poses_of(solver)
    last = None
    n = 0
    min_solves = int(argv[argv.index("--min-solves") + 1]) if "--min-solves" in argv else 300
    while n < 3000:
        before_step = w.poses_of(solver)
        engine.solve()
        after = w.poses_of(solver)
        n += 1
        prev = before_step if last is None else last
        if last is not None and np.sum((after[:, :3] - prev[:, :3]) * (after[:, :3] - before_step[:, :3])) < 0:
            last = None
        else:
            w.extrapolate(solver, prev, after, 0.95)
            last = after
        move = np.linalg.norm(w.poses_of(solver)[:, :3] - before_step[:, :3], axis=1).max() * mmu
        if n >= min_solves and move < 0.005:
            break
    final = w.poses_of(solver)
    after_list = overlaps(solver, mmu)
    moved = np.linalg.norm(final[:, :3] - start[:, :3], axis=1) * mmu
    print("after %d solves: max overlap %.2f mm" % (n, after_list[0][0]), [(a, b, round(x, 2)) for x, a, b in after_list[:6] if x > 0.05])
    print("bodies moved: max %.2f mm (%s), mean %.2f mm" % (moved.max(), names[int(np.argmax(moved))], moved.mean()))
    cn = meta["constraint_names"]
    worst = sorted(((c.strain(), cn[i]) for i, c in enumerate(solver.distance_constraints) if c.rest_length >= 0.003), reverse=True)[:4]
    print("strains:", [(nm, f"{x * 100:.0f}%") for x, nm in worst])
    np.savez(out_path, start=data["start"], end=final, names=data["names"], centers=data["centers"])


if __name__ == "__main__":
    main(sys.argv[1:])
