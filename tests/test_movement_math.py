"""Tests for biomechanics_addon/movement_math.py and the fit in tools/movement (NumPy only, no bpy).

Run: .venv/bin/python -m unittest tests.test_movement_math -v
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "tools" / "movement"))
from _addon_import import load_addon_module  # noqa: E402

mm = load_addon_module("movement_math")
report = load_addon_module("movement_report")

COLUMN = ["sacrum"] + mm.LUMBAR + mm.THORACIC + ["vertebrae_C7"]


def _blob(centre, half, count=60, seed=0):
    """A 3 x 3 x 3 lattice box (its centroid is exactly `centre`); seed and count are unused."""
    steps = np.array([-1.0, 0.0, 1.0])
    lattice = np.array([[x, y, z] for x in steps for y in steps for z in steps])
    return np.asarray(centre, dtype=np.float64) + lattice * np.asarray(half)


def stick_rig():
    """A straight column of boxes 30 mm apart (x left, y back, z up), two rib pairs and a sternum."""
    points = {}
    for i, name in enumerate(COLUMN):
        points[name] = _blob([0.0, 0.0, 0.03 * i], [0.02, 0.015, 0.01], seed=i)
    height = {n: 0.03 * i for i, n in enumerate(COLUMN)}
    for level in (5, 6):
        z = height[f"vertebrae_T{level}"]
        for side, sign in (("left", 1.0), ("right", -1.0)):
            t = np.linspace(0.0, 1.0, 60)[:, None]  # from the head at the spine, out to the side, round to the front
            arc = np.hstack([sign * (0.02 + 0.10 * np.sin(t * np.pi / 2)), -0.12 * (1 - np.cos(t * np.pi / 2)), z - 0.03 * t])
            points[f"rib_{side}_{level}"] = arc
    points["sternum"] = _blob([0.0, -0.13, height["vertebrae_T6"] - 0.03], [0.02, 0.005, 0.05], seed=99)
    neutral = {name: np.eye(4) for name in points}
    return mm.build_rig(neutral, points), neutral, points


def turn(rig, pose, bone, vector_deg):
    """Turn `bone` and everything on it about its joint centre; vector in the parent's body axes."""
    parent = rig.parent[bone]
    frame = mm.pure_rotation(pose[parent]) @ rig.frame[parent]
    rotation = mm.rotation_matrix(frame @ np.radians(vector_deg))
    centre = mm.apply(pose[bone], rig.centre[bone])
    step = mm.rigid(rotation, centre - rotation @ centre)
    out = dict(pose)
    stack = [bone]
    while stack:
        name = stack.pop()
        out[name] = step @ pose[name]
        stack.extend(rig.children(name))
    return out


class DecomposeTests(unittest.TestCase):
    def setUp(self):
        self.rig, self.neutral, self.points = stick_rig()
        self.rest = {n: np.eye(4) for n in self.rig.names}

    def test_tree(self):
        self.assertEqual(self.rig.names[0], "sacrum")
        self.assertEqual(self.rig.parent["vertebrae_L5"], "sacrum")
        self.assertEqual(self.rig.parent["vertebrae_T12"], "vertebrae_L1")
        self.assertEqual(self.rig.parent["rib_left_5"], "vertebrae_T5")

    def test_spine_turn_comes_back_with_its_sign(self):
        pose = turn(self.rig, self.rest, "vertebrae_L3", [10.0, -4.0, 2.0])
        rows = {row["bone"]: row for row in mm.decompose(self.rig, self.rest, pose)}
        parts = {part: (value, word) for part, value, word in rows["vertebrae_L3"]["parts"]}
        self.assertAlmostEqual(parts["bend"][0], 10.0, places=6)
        self.assertEqual(parts["bend"][1], "forward")
        self.assertAlmostEqual(parts["side"][0], -4.0, places=6)
        self.assertEqual(parts["side"][1], "right")
        self.assertAlmostEqual(parts["twist"][0], 2.0, places=6)
        self.assertEqual(parts["twist"][1], "left")
        self.assertAlmostEqual(rows["vertebrae_L3"]["slide_total_mm"], 0.0, places=6)
        for other in ("vertebrae_L2", "vertebrae_T8", "rib_left_5", "vertebrae_L4"):
            self.assertAlmostEqual(rows[other]["degrees"], 0.0, places=6)
        # 10 of the 7.5 degrees one-way bend range of L3
        self.assertAlmostEqual(rows["vertebrae_L3"]["share"][0], 10.0 / 7.5, places=6)

    def test_bend_forward_moves_the_head_forward(self):
        pose = turn(self.rig, self.rest, "vertebrae_L3", [10.0, 0.0, 0.0])
        top = mm.apply(pose["vertebrae_C7"], self.rig.centroid["vertebrae_C7"])
        self.assertLess(top[1], -0.01)  # y is back, so forward is negative y

    def test_rib_parts_are_mirrored(self):
        # the same vector about the vertebra's axes: front end up on both sides, out on one and in on the other
        for side, sign in (("left", 1.0), ("right", -1.0)):
            pose = turn(self.rig, self.rest, f"rib_{side}_5", [-5.0, -sign * 3.0, sign * 2.0])
            row = next(r for r in mm.decompose(self.rig, self.rest, pose) if r["bone"] == f"rib_{side}_5")
            parts = {part: (value, word) for part, value, word in row["parts"]}
            self.assertAlmostEqual(parts["pump"][0], 5.0, places=6)
            self.assertEqual(parts["pump"][1], "up")
            self.assertAlmostEqual(parts["bucket"][0], 3.0, places=6)
            self.assertAlmostEqual(parts["flare"][0], 2.0, places=6)
            self.assertEqual(parts["flare"][1], "out")

    def test_pump_handle_lifts_the_front_of_the_rib(self):
        pose = turn(self.rig, self.rest, "rib_left_5", [-8.0, 0.0, 0.0])
        front = self.points["rib_left_5"][-1]
        self.assertGreater(mm.apply(pose["rib_left_5"], front)[2], front[2] + 0.005)

    def test_slide(self):
        pose = dict(self.rest)
        shift = np.eye(4)
        shift[:3, 3] = [0.002, 0.0, 0.0]
        stack = ["vertebrae_L2"]
        while stack:
            name = stack.pop()
            pose[name] = shift @ pose[name]
            stack.extend(self.rig.children(name))
        row = next(r for r in mm.decompose(self.rig, self.rest, pose) if r["bone"] == "vertebrae_L2")
        self.assertAlmostEqual(row["slide_total_mm"], 2.0, places=6)
        self.assertAlmostEqual(row["degrees"], 0.0, places=6)
        self.assertEqual(row["slide_mm"][0][2], "left")


class MixAndKeyTests(unittest.TestCase):
    def setUp(self):
        self.rig, self.neutral, self.points = stick_rig()
        self.rest = {n: np.eye(4) for n in self.rig.names}
        pose = turn(self.rig, self.rest, "vertebrae_L3", [10.0, 0.0, 3.0])
        pose = turn(self.rig, pose, "vertebrae_T8", [0.0, 4.0, 0.0])
        self.target = turn(self.rig, pose, "rib_left_5", [-6.0, 0.0, 0.0])

    def test_mix_end_points(self):
        ones = mm.mix(self.rig, self.rest, self.target, mm.uniform_gains(1.0))
        zeros = mm.mix(self.rig, self.rest, self.target, mm.uniform_gains(0.0), root_gain=0.0)
        for name in self.rig.names:
            np.testing.assert_allclose(ones[name], self.target[name], atol=1e-10)
            np.testing.assert_allclose(zeros[name], self.rest[name], atol=1e-10)

    def test_mix_one_ingredient(self):
        only_bend = mm.mix(self.rig, self.rest, self.target, lambda bone: (1.0, 0.0, 0.0, 0.0))
        rows = {row["bone"]: row for row in mm.decompose(self.rig, self.rest, only_bend)}
        self.assertAlmostEqual(rows["vertebrae_L3"]["parts"][0][1], 10.0, places=5)
        self.assertAlmostEqual(rows["vertebrae_L3"]["parts"][2][1], 0.0, places=5)
        self.assertAlmostEqual(rows["vertebrae_T8"]["degrees"], 0.0, places=5)

    def test_key_joints_find_the_moved_joints_in_order(self):
        key = mm.key_joints(self.rig, self.rest, self.target)
        found = [row["bone"] for row in key["rows"]]
        self.assertEqual(found[0], "vertebrae_L3")
        self.assertEqual(set(found), {"vertebrae_L3", "vertebrae_T8", "rib_left_5"})
        self.assertAlmostEqual(key["rows"][-1]["explained"], 1.0, places=6)
        self.assertLess(key["rows"][-1]["left_mm"], 1e-6)
        explained = [row["explained"] for row in key["rows"]]
        self.assertEqual(explained, sorted(explained))

    def test_key_joints_that_cancel_come_as_one_last_step(self):
        # a zigzag low in the spine: each joint alone, and each pair, carries the bones above away from the target
        pose = turn(self.rig, self.rest, "vertebrae_L3", [6.0, 0.0, 0.0])
        pose = turn(self.rig, pose, "vertebrae_L2", [-12.0, 0.0, 0.0])
        zigzag = turn(self.rig, pose, "vertebrae_L1", [6.0, 0.0, 0.0])
        target = turn(self.rig, zigzag, "rib_left_5", [-25.0, 0.0, 0.0])
        key = mm.key_joints(self.rig, self.rest, target)
        self.assertEqual([row["bone"] for row in key["rows"][:-1]], ["rib_left_5"])
        last = key["rows"][-1]
        self.assertEqual(set(last["bones"]), {"vertebrae_L3", "vertebrae_L2", "vertebrae_L1"})
        self.assertEqual(len(last["members"]), 3)
        self.assertAlmostEqual(last["explained"], 1.0, places=6)
        self.assertEqual(mm.key_summary(key["rows"])[0], 1)
        self.assertIn("3 joints that only work together", report.key_section({"from": "a", "to": "b", "key": key}))


class PassTests(unittest.TestCase):
    def setUp(self):
        self.rig, self.neutral, self.points = stick_rig()
        self.rest = {n: np.eye(4) for n in self.rig.names}
        target = turn(self.rig, self.rest, "vertebrae_L3", [10.0, 0.0, 0.0])
        target = turn(self.rig, target, "vertebrae_T6", [0.0, 0.0, 8.0])
        self.target = turn(self.rig, target, "rib_left_6", [5.0, 0.0, 0.0])
        self.spine, self.pass_of = mm.pass_order(self.rig)

    def test_order(self):
        self.assertEqual(self.spine, COLUMN)
        self.assertEqual(self.pass_of["rib_left_6"], self.spine.index("vertebrae_T6"))
        self.assertEqual(self.pass_of["sternum"], self.spine.index(self.rig.parent["sternum"]))

    def test_turns(self):
        turns = dict(zip(self.spine, mm.pass_turns(self.rig, self.rest, self.target, self.spine)))
        self.assertAlmostEqual(turns["vertebrae_L3"], 10.0, places=5)
        self.assertAlmostEqual(turns["vertebrae_T6"], 8.0, places=5)
        self.assertAlmostEqual(turns["vertebrae_L1"], 0.0, places=5)

    def test_end_points(self):
        count = len(self.spine)
        for factors, expected in (([0.0] * count, self.rest), ([1.0] * count, self.target)):
            pose = mm.pass_pose(self.rig, self.rest, self.target, self.pass_of, factors)
            for name in self.rig.names:
                np.testing.assert_allclose(pose[name], expected[name], atol=1e-9)

    def test_one_joint_at_a_time(self):
        l3, t6 = self.spine.index("vertebrae_L3"), self.spine.index("vertebrae_T6")
        factors = [1.0 if i <= l3 else 0.0 for i in range(len(self.spine))]
        pose = mm.pass_pose(self.rig, self.rest, self.target, self.pass_of, factors)
        # up to L3 the bones are where they end; above, they ride on L3 with their scan joints
        for name in self.spine[: l3 + 1]:
            np.testing.assert_allclose(pose[name], self.target[name], atol=1e-9)
        turns = dict(zip(self.spine, mm.pass_turns(self.rig, self.rest, pose, self.spine)))
        self.assertAlmostEqual(turns["vertebrae_L3"], 10.0, places=5)
        self.assertAlmostEqual(turns["vertebrae_T6"], 0.0, places=5)
        np.testing.assert_allclose(mm.inverse(pose["vertebrae_T6"]) @ pose["rib_left_6"], np.eye(4), atol=1e-9)
        # half way through T6's pass its rib is half way too
        factors[t6] = 0.5
        for i in range(l3 + 1, t6):
            factors[i] = 1.0
        half = mm.pass_pose(self.rig, self.rest, self.target, self.pass_of, factors)
        turns = dict(zip(self.spine, mm.pass_turns(self.rig, self.rest, half, self.spine)))
        self.assertAlmostEqual(turns["vertebrae_T6"], 4.0, places=5)
        rib = mm.inverse(half["vertebrae_T6"]) @ half["rib_left_6"]
        self.assertAlmostEqual(np.degrees(np.linalg.norm(mm.rotation_vector(rib[:3, :3]))), 2.5, places=5)


class SpineShiftTests(unittest.TestCase):
    def setUp(self):
        self.rig, self.neutral, self.points = stick_rig()
        self.rest = {n: np.eye(4) for n in self.rig.names}

    def test_slide_and_body_shift(self):
        # L3 and everything on it 2 mm forward (-y) and 1 mm up; then the whole body moved in space
        step = mm.rigid(np.eye(3), np.array([0.0, -0.002, 0.001]))
        target = dict(self.rest)
        for name in COLUMN[COLUMN.index("vertebrae_L3"):]:
            target[name] = step @ self.rest[name]
        carry = mm.rigid(mm.rotation_matrix(np.radians([0.0, 0.0, 30.0])), np.array([0.1, 0.2, 0.3]))
        target = {n: carry @ m for n, m in target.items()}
        rows = {row["bone"]: row for row in mm.spine_shifts(self.rig, self.rest, target)}
        self.assertNotIn("sacrum", rows)
        self.assertAlmostEqual(rows["vertebrae_L3"]["slide_total_mm"], 5 ** 0.5, places=6)
        self.assertAlmostEqual(rows["vertebrae_L4"]["body_total_mm"], 0.0, places=6)
        for bone, slide in (("vertebrae_L3", 5 ** 0.5), ("vertebrae_T6", 0.0)):
            self.assertAlmostEqual(rows[bone]["slide_total_mm"], slide, places=6)
            values = {part: (value, word) for part, value, word in rows[bone]["body_mm"]}
            self.assertAlmostEqual(values["forward"][0], 2.0, places=6)
            self.assertEqual(values["forward"][1], "forward")
            self.assertAlmostEqual(values["apart"][0], 1.0, places=6)
            self.assertAlmostEqual(values["sideways"][0], 0.0, places=6)


class PostureTests(unittest.TestCase):
    def setUp(self):
        self.rig, self.neutral, self.points = stick_rig()
        self.rest = {n: np.eye(4) for n in self.rig.names}

    def test_straight_column(self):
        posture = mm.posture(self.rig, self.rest)
        self.assertEqual(posture["curves"], [])
        self.assertAlmostEqual(posture["kyphosis_T4_T12"], 0.0, places=6)
        self.assertAlmostEqual(posture["c7_left_mm"], 0.0, places=6)

    def test_side_curve_is_measured(self):
        # an S: 12 degrees to the left over three joints low down, back to the right higher up
        pose = self.rest
        for bone in ("vertebrae_L3", "vertebrae_L2", "vertebrae_L1"):
            pose = turn(self.rig, pose, bone, [0.0, 4.0, 0.0])
        for bone in ("vertebrae_T7", "vertebrae_T6", "vertebrae_T5"):
            pose = turn(self.rig, pose, bone, [0.0, -4.0, 0.0])
        posture = mm.posture(self.rig, pose)
        self.assertEqual(len(posture["curves"]), 2)
        for curve in posture["curves"]:
            self.assertAlmostEqual(curve["cobb"], 12.0, places=4)
        self.assertNotEqual(posture["curves"][0]["convex"], posture["curves"][1]["convex"])
        self.assertGreater(abs(posture["c7_left_mm"]), 5.0)

    def test_forward_bend_shows_in_the_side_view_only(self):
        pose = turn(self.rig, self.rest, "vertebrae_T8", [15.0, 0.0, 0.0])
        posture = mm.posture(self.rig, pose)
        self.assertAlmostEqual(abs(posture["kyphosis_T4_T12"]), 15.0, places=4)
        self.assertAlmostEqual(posture["lordosis_L1_L5"], 0.0, places=4)
        self.assertEqual(posture["curves"], [])
        self.assertGreater(posture["c7_forward_mm"], 5.0)


class AgreementAndStringTests(unittest.TestCase):
    def setUp(self):
        self.rig, self.neutral, self.points = stick_rig()
        self.rest = {n: np.eye(4) for n in self.rig.names}

    def test_verdicts(self):
        one = turn(self.rig, turn(self.rig, self.rest, "vertebrae_L3", [8.0, 0.0, 0.0]), "vertebrae_T8", [0.0, 5.0, 0.0])
        two = turn(self.rig, turn(self.rig, self.rest, "vertebrae_L3", [9.0, 0.0, 0.0]), "vertebrae_T8", [0.0, -5.0, 0.0])
        rows = {(row["bone"], row["part"]): row for row in mm.agreement(self.rig, self.rest, {"one": one, "two": two})}
        self.assertEqual(rows[("vertebrae_L3", "bend")]["verdict"], "all")
        self.assertAlmostEqual(rows[("vertebrae_L3", "bend")]["mean"], 8.5, places=5)
        self.assertEqual(rows[("vertebrae_T8", "side")]["verdict"], "depends")
        self.assertEqual(rows[("vertebrae_L1", "twist")]["verdict"], "small")

    def test_string_behind_the_joint_gets_longer_on_a_forward_bend(self):
        z4 = self.rig.centroid["vertebrae_L4"][2]
        z3 = self.rig.centroid["vertebrae_L3"][2]
        strings = [{"name": "back_left", "kind": "muscle", "muscle": "back_left", "points": [("vertebrae_L4", np.array([0.01, 0.04, z4])), ("vertebrae_L3", np.array([0.01, 0.04, z3]))]},
                   {"name": "front_right", "kind": "muscle", "muscle": "front_right", "points": [("vertebrae_L4", np.array([-0.01, -0.04, z4])), ("vertebrae_L3", np.array([-0.01, -0.04, z3]))]}]
        pose = turn(self.rig, self.rest, "vertebrae_L3", [10.0, 0.0, 0.0])
        rows = {row["name"]: row for row in mm.string_changes(strings, self.neutral, self.rest, pose)}
        self.assertGreater(rows["back_left"]["change_mm"], 1.0)
        self.assertLess(rows["front_right"]["change_mm"], -1.0)
        self.assertEqual(rows["back_left"]["side"], "left")
        table = mm.muscle_table(list(rows.values()))
        self.assertEqual({entry["muscle"] for entry in table}, {"back", "front"})


class _PlaneField:
    """Signed distance to the plane z = 0 of the neighbour (positive above it)."""

    origin = np.array([-0.1, -0.1, -0.1])
    extent_max = np.array([0.1, 0.1, 0.1])

    def sample(self, points):
        return np.asarray(points)[:, 2]


class GapTests(unittest.TestCase):
    def test_gap_opens_by_the_lift(self):
        points = np.array([[0.0, 0.0, 0.002], [0.01, 0.0, 0.003], [0.0, 0.0, 0.05]])
        lifted = np.eye(4)
        lifted[2, 3] = 0.001
        change, gap_a, which = mm.gap_change(points, np.eye(4), lifted, [(_PlaneField(), np.eye(4), np.eye(4))], reach=0.01)
        np.testing.assert_allclose(change[:2], 0.001, atol=1e-12)
        np.testing.assert_allclose(gap_a[:2], [0.002, 0.003], atol=1e-12)
        self.assertTrue(np.isnan(change[2]))  # further than the reach: not a joint surface
        self.assertEqual(list(which), [0, 0, -1])

    def test_neighbour_moving_along_changes_nothing(self):
        points = np.array([[0.0, 0.0, 0.002]])
        moved = mm.rigid(mm.rotation_matrix(np.radians([5.0, 3.0, 0.0])), np.array([0.01, 0.0, 0.02]))
        change, _gap, _which = mm.gap_change(points, np.eye(4), moved, [(_PlaneField(), np.eye(4), moved)], reach=0.01)
        np.testing.assert_allclose(change, 0.0, atol=1e-12)


class ExportAndReportTests(unittest.TestCase):
    def test_round_trip_and_page(self):
        rig, neutral, points = stick_rig()
        rest = {n: np.eye(4) for n in rig.names}
        target = turn(rig, turn(rig, rest, "vertebrae_L3", [10.0, -3.0, 2.0]), "rib_left_5", [-6.0, 2.0, 0.0])
        other = turn(rig, rest, "vertebrae_L3", [7.0, 0.0, 0.0])
        data = {"mm": 1000.0, "neutral": neutral, "points": points, "poses": {"Scan": rest, "Target": target, "Other": other}, "strings": [
            {"name": "s_left", "kind": "muscle", "muscle": "s_left", "points": [("vertebrae_L4", np.array([0.01, 0.04, 0.06])), ("vertebrae_L3", np.array([0.01, 0.04, 0.09]))]}]}
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "export.npz")
            mm.save_export(path, data)
            loaded = mm.load_export(path)
        self.assertEqual(list(loaded["poses"]), ["Scan", "Target", "Other"])
        np.testing.assert_allclose(loaded["poses"]["Target"]["vertebrae_L3"], target["vertebrae_L3"])
        result = mm.plain(mm.analyse(mm.rig_from_export(loaded), loaded, "Scan", "Target"))
        self.assertEqual(result["from"], "Scan")
        row = next(r for r in result["breakdown"] if r["bone"] == "vertebrae_L3")
        self.assertAlmostEqual(row["parts"][0][1], 10.0, places=5)
        result["followers"] = [{"title": "Lumbar spine", "groups": [{"group": "Ribs left", "arrived": 0.4, "needed_mm": 10.0, "left_mm": 6.0, "turn_needed_deg": 6.0, "turn_left_deg": 5.0}], "note": ""}]
        result["fit"] = {"lead": "lead", "muscles": [{"muscle": "erector_spinae_left", "level": 0.5}], "left": [{"bone": "rib_left_5", "needed_mm": 5.0, "left_mm": 2.0}], "note": ""}
        page = report.build_html(result)
        for text in ("Scan", "Target", "L3 on L4", "Leaders and followers", "erector spinae left", "</html>"):
            self.assertIn(text, page)
        self.assertNotIn("<html", report.build_html(result, standalone=False))


class FitGradientTests(unittest.TestCase):
    def test_gradient_matches_finite_differences(self):
        import fit_muscles

        rng = np.random.default_rng(3)
        groups, bodies, hidden = 7, 4, 9
        predictor = fit_muscles.pose_predictor.PosePredictor(
            [rng.normal(0, 0.5, (groups, hidden)), rng.normal(0, 0.5, (hidden, hidden)), rng.normal(0, 0.5, (hidden, bodies * 6))],
            [rng.normal(0, 0.1, hidden), rng.normal(0, 0.1, hidden), rng.normal(0, 0.1, bodies * 6)],
            np.ones(groups), rng.normal(0, 1, bodies * 6), rng.uniform(0.5, 2, bodies * 6), np.arange(bodies), np.zeros((bodies, 3)),
            np.tile([1.0, 0, 0, 0], (bodies, 1)), 0.001, linear=rng.normal(0, 0.3, (groups, bodies * 6)))
        rows = [1, 3]
        fit = fit_muscles.Fit(predictor, rows, rng.uniform(0.5, 2.0, (len(rows), 6)), np.ones(groups, dtype=bool))
        target = rng.normal(0, 1, (len(rows), 6))
        a = rng.uniform(0.1, 0.9, groups)
        _value, grad = fit.loss(a, target, 0.2)
        for i in range(groups):
            step = np.zeros(groups)
            step[i] = 1e-6
            numeric = (fit.loss(a + step, target, 0.2)[0] - fit.loss(a - step, target, 0.2)[0]) / 2e-6
            self.assertAlmostEqual(grad[i], numeric, places=5)
        np.testing.assert_allclose(fit.forward(a)[0], predictor.targets(a), atol=1e-12)

    def test_fit_recovers_a_reachable_pose(self):
        import fit_muscles

        rng = np.random.default_rng(5)
        groups, bodies = 6, 5
        predictor = fit_muscles.pose_predictor.PosePredictor(
            [np.zeros((groups, 4)), np.zeros((4, bodies * 6))], [np.zeros(4), np.zeros(bodies * 6)], np.ones(groups), np.zeros(bodies * 6), np.ones(bodies * 6),
            np.arange(bodies), np.zeros((bodies, 3)), np.tile([1.0, 0, 0, 0], (bodies, 1)), 0.001, linear=rng.normal(0, 3.0, (groups, bodies * 6)))
        truth = np.array([0.8, 0.0, 0.0, 0.4, 0.0, 0.0])
        rows = list(range(bodies))
        fit = fit_muscles.Fit(predictor, rows, np.ones((bodies, 6)), np.ones(groups, dtype=bool))
        found = fit.recipe(predictor.targets(truth), 0.001, most=4)
        np.testing.assert_allclose(found, truth, atol=0.03)


class AxisViewTests(unittest.TestCase):
    def test_view_basis_sides(self):
        left, back, up = np.eye(3)
        # columns: screen right, screen up, toward the viewer
        front = mm.view_basis(left, back, up, "FRONT")
        np.testing.assert_allclose(front, np.column_stack([left, up, -back]), atol=1e-12)
        side = mm.view_basis(left, back, up, "LEFT")
        np.testing.assert_allclose(side[:, 0], back, atol=1e-12)  # seen from the left, the back is on the right
        bottom = mm.view_basis(left, back, up, "BOTTOM")
        np.testing.assert_allclose(bottom[:, 0], left, atol=1e-12)  # radiology: the body's left on the screen's right
        np.testing.assert_allclose(bottom[:, 1], -back, atol=1e-12)
        for name in mm.VIEW_SIDES:
            m = mm.view_basis(left, back, up, name)
            np.testing.assert_allclose(m.T @ m, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(m), 1.0)

    def test_view_basis_follows_a_turned_bone(self):
        r = mm.rotation_matrix([0.1, -0.3, 0.7])
        left, back, up = r.T
        np.testing.assert_allclose(mm.view_basis(left, back, up, "TOP"), r @ mm.view_basis(*np.eye(3), "TOP"), atol=1e-12)

    def test_joint_screw_finds_the_axis_off_the_disc(self):
        axis_point, u = np.array([0.0, 0.05, -0.02]), mm._unit(np.array([1.0, 0.2, 0.0]))
        turn = mm.rotation_matrix(u * np.radians(6.0))
        move = mm.rigid(turn, axis_point - turn @ axis_point + 0.002 * u)
        child_a = mm.rigid(mm.rotation_matrix([0.0, 0.0, 0.3]), [0.0, 0.0, 0.1])
        parent_a = mm.rigid(mm.rotation_matrix([0.2, 0.0, 0.0]), [0.01, 0.0, 0.0])
        parent_b = mm.rigid(mm.rotation_matrix([0.1, 0.1, 0.0]), [0.0, 0.03, 0.0])
        carried = parent_b @ mm.inverse(parent_a) @ child_a
        point, direction, degrees, slide = mm.joint_screw(child_a, move @ carried, parent_a, parent_b)
        np.testing.assert_allclose(direction, u, atol=1e-9)
        self.assertAlmostEqual(degrees, 6.0, places=6)
        self.assertAlmostEqual(slide, 0.002, places=9)
        off = point - axis_point
        np.testing.assert_allclose(off - (off @ u) * u, 0.0, atol=1e-9)  # on the same line
        self.assertIsNone(mm.joint_screw(child_a, child_a))


if __name__ == "__main__":
    unittest.main()
