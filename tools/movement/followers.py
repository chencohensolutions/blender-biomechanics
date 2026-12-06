"""Leaders and followers: hold one group of bones on the target, let the solver settle the rest.

For every test the rig starts in the From pose, one group of bones (the leaders) is walked onto
its place in the To pose and held there, and everything else settles through discs, ligaments,
joint limits and the soft pelvis anchor, with no muscle pulling. The answer per free group:
how much of its own needed movement happened by itself.

    .venv/bin/python tools/movement/followers.py                 # Scan -> last pose, standard tests
    .venv/bin/python tools/movement/followers.py --to "L3 apex" --lead "Lumbar spine" --lead "Ribs left+Ribs right"

Writes biomechanics_cache/movement_followers.json (read by the Movement Report) and
movement_followers.npz (the settled poses, loaded in Blender with Movement > Load Solver Poses).
Both poses are compared with the pelvis in the same place. Passive tissue is at rest in the
Scan, so a From pose other than the Scan relaxes toward the Scan wherever nothing holds it.
"""

import argparse
import json
import os
import time

import numpy as np

import solve_common as sc

mm = sc.mm

TESTS = (
    ("Lumbar spine",),
    ("Thoracic spine",),
    ("Lumbar spine", "Thoracic spine", "Neck and head"),
    ("Ribs left", "Ribs right"),
    ("Ribs left", "Ribs right", "Sternum"),
)
TITLES = {
    ("Lumbar spine", "Thoracic spine", "Neck and head"): "Whole spine",
    ("Ribs left", "Ribs right"): "All ribs",
    ("Ribs left", "Ribs right", "Sternum"): "Rib cage",
}
MIN_NEEDED_MM = 0.3  # a group that hardly has to move has no meaningful share


def group_distance(points, names, pose_x, pose_y, units_mm):
    values = [sc.apart_mm(points[n], pose_x[n], pose_y[n], units_mm) for n in names if n in points and n in pose_x and n in pose_y]
    return float(np.mean(values)) if values else 0.0


def joint_turns(rig, pose_x, pose_y):
    """Degrees every joint still has to turn to get from pose_x to pose_y: {bone: degrees}."""
    return {row["bone"]: row["degrees"] for row in mm.decompose(rig, pose_x, pose_y)}


def run_test(session, rig, points, pose_a, pose_b, lead_groups, args, units_mm):
    leaders = [name for group in lead_groups for name in sc.GROUPS[group]]
    session.set_pose(pose_a)
    session.anchor(pose_a)
    session.solver.activations[:] = 0.0
    record = session.walk(pose_a, pose_b, leaders, stages=args.stages, max_solves=args.max_solves, settle_mm=args.settle_mm)
    settled = session.matrices()
    turn_needed, turn_left = joint_turns(rig, pose_a, pose_b), joint_turns(rig, settled, pose_b)
    groups = []
    for group, names in sc.GROUPS.items():
        if group in lead_groups:
            continue
        needed = group_distance(points, names, pose_a, pose_b, units_mm)
        left = group_distance(points, names, settled, pose_b, units_mm)
        if needed < MIN_NEEDED_MM:
            continue
        # The same question joint by joint: being carried along by the held bones does not count here.
        groups.append({"group": group, "arrived": 1.0 - left / needed, "needed_mm": needed, "left_mm": left,
                       "turn_needed_deg": float(sum(turn_needed.get(n, 0.0) for n in names)), "turn_left_deg": float(sum(turn_left.get(n, 0.0) for n in names))})
    hold_error = max((sc.apart_mm(points[n], settled[n], pose_b[n], units_mm) for n in leaders if n in points and n in settled and n in pose_b), default=0.0)
    title = TITLES.get(tuple(lead_groups), " + ".join(lead_groups))
    notes = []
    if hold_error > 1.0:
        notes.append(f"The held bones could not fully reach the target (up to {hold_error:.1f} mm off): joints or ligaments stop them there.")
    if not record["converged"]:
        notes.append(f"Not fully settled after {record['solves']} solves (still moving {record['last_move_mm']:.2f} mm per solve).")
    notes.append(f"Most stretched ligament string {record['strain'] * 100:.0f}%.")
    return {"title": title, "lead": list(lead_groups), "groups": groups, "note": " ".join(notes), "hold_error_mm": hold_error, "solver": record,
            "strained": [{"name": name, "strain": value} for name, value in sc.strains(session, 6)]}, settled


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sc.add_common_arguments(parser)
    parser.add_argument("--lead", action="append", default=None,
                        help=f"groups to hold, joined with + (repeatable). Groups: {', '.join(sc.GROUPS)}. Default: the standard five tests")
    parser.add_argument("--stages", type=int, default=8, help="steps in which the held bones are walked to the target")
    parser.add_argument("--out", default=None, help="output .json (default: <cache>/movement_followers.json)")
    args = parser.parse_args(argv)

    data, start, target, pose_a, pose_b = sc.load_poses(args)
    units_mm = float(data.get("mm", 1000.0))
    points = sc.sample_points(data)
    rig = mm.rig_from_export(data)
    tests = TESTS
    if args.lead:
        tests = []
        for text in args.lead:
            groups = tuple(part.strip() for part in text.split("+"))
            unknown = [g for g in groups if g not in sc.GROUPS]
            if unknown:
                raise SystemExit(f"unknown group {unknown[0]!r}; groups are: {', '.join(sc.GROUPS)}")
            tests.append(groups)
    session = sc.Session(args.cache, args.package, args.limits)
    print(f"{start} -> {target}, pelvis kept in place, {len(tests)} tests")

    out = {"from": start, "to": target, "made": time.strftime("%Y-%m-%d %H:%M"), "followers": []}
    poses = {}
    for lead_groups in tests:
        result, settled = run_test(session, rig, points, pose_a, pose_b, lead_groups, args, units_mm)
        out["followers"].append(result)
        poses[result["title"]] = settled
        solver = result["solver"]
        print(f"\nheld: {result['title']}  ({solver['solves']} solves, {solver['seconds']:.0f} s, {'settled' if solver['converged'] else 'NOT settled'}, hold error {result['hold_error_mm']:.2f} mm)")
        for g in result["groups"]:
            print(f"  {g['group']:34s} arrived {g['arrived'] * 100:5.0f}%   needed {g['needed_mm']:6.1f} mm   still off {g['left_mm']:6.1f} mm   joint turns {g['turn_needed_deg']:6.1f} -> {g['turn_left_deg']:6.1f} deg")
    path = args.out or sc.cache_path(args.cache, "movement_followers.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=1)
    names = session.names
    np.savez_compressed(os.path.splitext(path)[0] + ".npz", meta=np.array(json.dumps({"from": start, "to": target, "bones": names, "poses": list(poses)})),
                        **{f"pose_{k}": np.array([pose[n] for n in names]) for k, pose in enumerate(poses.values())})
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
