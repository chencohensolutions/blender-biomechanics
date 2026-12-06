"""Tests for biomechanics_addon/ct_topology.py (pure NumPy, no bpy).

Run: .venv/bin/python -m unittest tests.test_ct_topology -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from _addon_import import load_addon_module  # noqa: E402

topo = load_addon_module("ct_topology")

CT_BONES = (
    tuple(f"vertebrae_{level}" for level in ("C6", "C7"))
    + topo.THORACIC
    + topo.LUMBAR
    + ("sacrum", "hip_left", "hip_right", "femur_left", "femur_right", "sternum")
    + topo.RIBS
    + ("clavicula_left", "clavicula_right", "scapula_left", "scapula_right", "humerus_left", "humerus_right")
)


class PlanTest(unittest.TestCase):
    def test_current_scene_with_pelvis_base_matches_today(self):
        plan = topo.plan(CT_BONES, base="pelvis")
        self.assertEqual(plan["fixed"], ["sacrum", "hip_left", "hip_right", "femur_left", "femur_right"])
        self.assertEqual(plan["bodies"][:5], plan["fixed"])
        self.assertIn("vertebrae_L5", plan["bodies"])
        self.assertLess(plan["bodies"].index("vertebrae_L5"), plan["bodies"].index("vertebrae_C6"))
        # Hips and SI are not joints while the pelvis is fixed in this plan? They still exist as
        # joints between fixed bodies; the export drops both-fixed pairs, so just check presence.
        names = {joint["name"] for joint in plan["joints"]}
        self.assertIn("shoulder_left", names)
        self.assertNotIn("atlanto_occipital", names)  # no skull in the scene
        self.assertIn("skull", plan["missing"])

    def test_feet_base_needs_feet(self):
        with self.assertRaises(ValueError):
            topo.plan(CT_BONES, base="feet")
        full = CT_BONES + topo.ESTIMATED_CANDIDATES
        plan = topo.plan(full, base="feet")
        self.assertEqual(plan["fixed"], ["foot_left", "foot_right"])
        bodies = plan["bodies"]
        self.assertEqual(bodies[:2], plan["fixed"])
        # Ground up: tibia before femur before hip before L5 before C1 before skull.
        for earlier, later in (("tibia_left", "femur_left"), ("femur_left", "hip_left"), ("hip_left", "vertebrae_L5"), ("vertebrae_L5", "vertebrae_C1"), ("vertebrae_C1", "skull")):
            self.assertLess(bodies.index(earlier), bodies.index(later), msg=f"{earlier} should precede {later}")
        self.assertEqual(plan["missing"], [])
        names = {joint["name"] for joint in plan["joints"]}
        self.assertTrue({"hip_left", "si_left", "pubic", "atlanto_occipital", "shoulder_right"} <= names)
        self.assertIn(("femur_left", "tibia_left"), plan["ligament_joints"])
        pairs = topo.expected_pairs(plan)
        self.assertIn(("vertebrae_C1", "vertebrae_C2"), pairs)
        self.assertIn(("rib_left_5", "vertebrae_T5"), pairs)

    def test_extensions_follow_their_bone_and_carry_the_distal_joints(self):
        names = CT_BONES + topo.ESTIMATED_CANDIDATES + (
            "femur_left_extension", "femur_right_extension", "humerus_left_extension", "humerus_right_extension", "vertebrae_C6_extension",
        )
        plan = topo.plan(names, base="none")
        bodies = plan["bodies"]
        self.assertEqual(bodies.index("femur_left_extension"), bodies.index("femur_left") + 1)
        self.assertEqual(bodies.index("vertebrae_C6_extension"), bodies.index("vertebrae_C6") + 1)
        self.assertIn(("femur_left_extension", "tibia_left"), plan["ligament_joints"])
        self.assertIn(("humerus_right_extension", "ulna_right"), plan["ligament_joints"])
        self.assertNotIn(("femur_left", "tibia_left"), plan["ligament_joints"])
        self.assertIn(("femur_left", "femur_left_extension"), plan["welds"])
        pairs = topo.expected_pairs(plan)
        self.assertIn(("vertebrae_C5", "vertebrae_C6_extension"), pairs)
        self.assertIn(("vertebrae_C6_extension", "vertebrae_C7"), pairs)
        self.assertNotIn(("vertebrae_C6", "vertebrae_C6_extension"), pairs)
        self.assertNotIn(("femur_left", "femur_left_extension"), pairs)
        # Hips still fit on the real femoral head; limb joints sit on the extensions.
        by_name = {j["name"]: j for j in plan["joints"]}
        self.assertIn("hip_left", by_name)
        self.assertEqual((by_name["knee_left"]["a"], by_name["knee_left"]["b"]), ("femur_left_extension", "tibia_left"))
        self.assertEqual((by_name["elbow_right"]["a"], by_name["elbow_right"]["b"]), ("humerus_right_extension", "ulna_right"))
        self.assertEqual(by_name["wrist_left"]["method"], "contact_mid")

    def test_no_base_frees_everything_and_anchors_the_sacrum(self):
        plan = topo.plan(CT_BONES + topo.ESTIMATED_CANDIDATES, base="none")
        self.assertEqual(plan["fixed"], [])
        self.assertEqual(plan["anchor"], "sacrum")
        self.assertEqual(plan["bodies"][0], "sacrum")
        self.assertIn("foot_left", plan["bodies"])
        self.assertEqual(len(plan["bodies"]), len(set(plan["bodies"])))
        self.assertIn("hip_left", {j["name"] for j in plan["joints"]})


class JointCenterTest(unittest.TestCase):
    def test_sphere_fit_recovers_a_femoral_head(self):
        rng = np.random.default_rng(1)
        center = np.array([0.1, -0.05, 0.9])
        radius = 0.022
        directions = rng.normal(size=(400, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        head = center + radius * directions
        shaft = center + np.array([0.0, 0.0, -1.0]) * rng.uniform(0.05, 0.4, size=(600, 1)) + rng.normal(scale=0.01, size=(600, 3))
        femur = np.concatenate([head, shaft])
        # The acetabulum: points just outside the head.
        hip = center + (radius + 0.002) * directions[:200]
        joint = {"name": "hip_left", "a": "hip_left", "b": "femur_left", "method": "sphere_fit", "fit": "femur_left", "near_mm": 6.0}
        found, info = topo.joint_center(joint, {"femur_left": femur, "hip_left": hip})
        self.assertEqual(info["method"], "sphere_fit")
        self.assertLess(np.linalg.norm(found - center), 0.0005)
        self.assertAlmostEqual(info["radius"], radius, delta=0.0005)

    def test_contact_mid_and_ligament_fallback(self):
        a = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.01]])
        b = np.array([[0.0, 0.0, 0.014], [0.0, 0.0, 0.03]])
        joint = {"name": "si_left", "a": "sacrum", "b": "hip_left", "method": "ligament", "ligament": "Interosseous sacroiliac ligament", "side": "L"}
        center, info = topo.joint_center(joint, {"sacrum": a, "hip_left": b}, ligament_centers={})
        self.assertEqual(info["method"], "contact_mid")
        self.assertTrue(np.allclose(center, [0.0, 0.0, 0.012]))
        center, info = topo.joint_center(joint, {"sacrum": a, "hip_left": b}, ligament_centers={("Interosseous sacroiliac ligament", "L"): [1.0, 2.0, 3.0]})
        self.assertEqual(info["method"], "ligament")
        self.assertTrue(np.allclose(center, [1.0, 2.0, 3.0]))


if __name__ == "__main__":
    unittest.main()
