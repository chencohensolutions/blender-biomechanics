"""Tests for the bpy-free parts of the CT rig: name map, geometry, shared memory, unit scale.

Run: python -m unittest tests.test_ct_rig -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from _addon_import import load_addon_module  # noqa: E402

names = load_addon_module("ct_names")
geometry = load_addon_module("ct_geometry")
ipc = load_addon_module("solver_ipc")
cs = load_addon_module("chain_solver")
df = load_addon_module("distance_field")
muscles = load_addon_module("ct_muscles")

IDENTITY = np.eye(4)


def box_field(center, half, voxel=0.001):
    """A box's distance field in world coordinates (identity matrix) centered at `center`."""
    center = np.asarray(center, dtype=np.float64)
    half = np.asarray(half, dtype=np.float64)
    origin, voxel, shape = df.grid_spec(center - half, center + half, voxel, 0.008)
    points = df.grid_points(origin, voxel, shape)
    exact = df.box_sdf(points - center, half).reshape(shape)
    return df.DistanceField(origin, voxel, df.sign_distances(np.abs(exact), exact, voxel))


def box_surface(center, half, count=3000, seed=0):
    rng = np.random.default_rng(seed)
    points = rng.uniform(-1, 1, (count, 3)) * half
    axis = rng.integers(0, 3, count)
    sign = rng.choice([-1.0, 1.0], count)
    points[np.arange(count), axis] = sign * np.asarray(half)[axis]
    return points + center


def bone(center, half):
    return {"points": box_surface(center, half), "field": box_field(center, half), "matrix": IDENTITY, "matrix_inverse": IDENTITY}


class NameMapTest(unittest.TestCase):
    def test_round_trip(self):
        for atlas, ct in (
            ("L3", "vertebrae_L3"),
            ("T05", "vertebrae_T5"),
            ("C7", "vertebrae_C7"),
            ("ilium L", "hip_left"),
            ("femur R", "femur_right"),
            ("T05 rib L", "rib_left_5"),
            ("T12 rib R", "rib_right_12"),
            ("sacrum", "sacrum"),
            ("clavicle L", "clavicula_left"),
            ("T01 cartilage R", "costal_cartilage_right_1"),
        ):
            self.assertEqual(names.to_ct(atlas), ct)
            self.assertEqual(names.to_ct(names.to_atlas(ct)), ct)
        self.assertEqual(names.to_ct("strenum"), "sternum")
        self.assertEqual(names.to_atlas("sternum"), "strenum")
        self.assertEqual(names.to_ct("skull"), "skull")  # estimated bone
        self.assertIsNone(names.to_ct("coccyx"))

    def test_discs_sides_and_ribs(self):
        self.assertEqual(names.disc_neighbors("disc_L4_L5"), ("vertebrae_L4", "vertebrae_L5"))
        self.assertEqual(names.disc_neighbors("disc_L5_S1"), ("vertebrae_L5", "sacrum"))
        self.assertEqual(names.disc_neighbors("disc_C7_T1"), ("vertebrae_C7", "vertebrae_T1"))
        self.assertEqual(names.muscle_side("erector_spinae_left"), ("erector_spinae", "left"))
        self.assertEqual(names.rib_vertebra("rib_right_7"), "vertebrae_T7")
        self.assertEqual(len(names.FREE_BODIES), 19 + 1 + 24)

    def test_muscle_config_fills_side(self):
        config = muscles.config_for("iliopsoas", "left")
        self.assertEqual(config["insertion"], ["femur_left", "femur_left_extension"])
        self.assertIn("iliacus", config["atlas_names"])
        self.assertEqual(config["fallback"], ("femur L", "lesser_trochanter"))


class ClusterTest(unittest.TestCase):
    def test_two_blobs(self):
        rng = np.random.default_rng(1)
        a = rng.normal(0, 0.001, (200, 3))
        b = rng.normal(0, 0.001, (80, 3)) + [0.05, 0, 0]
        labels = geometry.cluster_points(np.vstack((a, b)), 0.004)
        self.assertEqual(labels.max(), 1)
        self.assertTrue(np.all(labels[:200] == 0))
        self.assertTrue(np.all(labels[200:] == 1))


class ContactGraphTest(unittest.TestCase):
    def test_close_boxes_pair_far_boxes_do_not(self):
        bones = {
            "a": bone([0, 0, 0], [0.01, 0.01, 0.01]),
            "b": bone([0, 0, 0.023], [0.01, 0.01, 0.01]),  # 3 mm above a
            "c": bone([0.1, 0, 0], [0.01, 0.01, 0.01]),
        }
        pairs = geometry.contact_graph(bones, 0.005)
        self.assertEqual([(a, b) for a, b, _gap in pairs], [("a", "b")])
        self.assertAlmostEqual(pairs[0][2], 0.003, delta=0.0006)
        self.assertEqual(geometry.contact_graph(bones, 0.005, exclude=lambda a, b: True), [])


class MuscleTest(unittest.TestCase):
    def test_contacts_and_segmental_strings(self):
        bones = {f"v{i}": bone([0, 0, 0.03 * i], [0.01, 0.01, 0.01]) for i in range(4)}
        # A muscle slab lying against the +x face of all four boxes.
        rng = np.random.default_rng(2)
        slab = np.column_stack((rng.uniform(0.0105, 0.02, 8000), rng.uniform(-0.008, 0.008, 8000), rng.uniform(-0.01, 0.1, 8000)))
        contacts = geometry.muscle_contacts(slab, bones, 0.002, 0.006, 10)
        self.assertEqual(sorted(c["bone"] for c in contacts), ["v0", "v1", "v2", "v3"])
        for contact in contacts:
            self.assertAlmostEqual(contact["point"][0], 0.01, delta=0.0008)  # snapped onto the face
        plans = geometry.muscle_string_plan(contacts, slab, "segmental", fan=2)
        joined = sorted((p["origin"]["bone"], p["insertion"]["bone"]) for p in plans)
        self.assertEqual(joined, [("v0", "v1"), ("v0", "v2"), ("v1", "v2"), ("v1", "v3"), ("v2", "v3")])
        long_plan = next(p for p in plans if (p["origin"]["bone"], p["insertion"]["bone"]) == ("v0", "v2"))
        self.assertEqual(len(long_plan["via"]), 1)  # 60 mm or less: one via point
        self.assertGreater(long_plan["via"][0][0], 0.0105)  # inside the muscle, off the bone

    def test_converge_uses_fallback_when_insertion_has_no_patch(self):
        bones = {"origin": bone([0, 0, 0], [0.01, 0.01, 0.01])}
        rng = np.random.default_rng(3)
        slab = np.column_stack((rng.uniform(0.0105, 0.02, 4000), rng.uniform(-0.008, 0.008, 4000), rng.uniform(-0.01, 0.08, 4000)))
        contacts = geometry.muscle_contacts(slab, bones, 0.002, 0.006, 10)
        plans = geometry.muscle_string_plan(contacts, slab, "converge", ["femur"], fallbacks={"femur": [0.015, 0, 0.09]})
        self.assertEqual(len(plans), 1)
        self.assertEqual(plans[0]["insertion"]["bone"], "femur")
        self.assertTrue(plans[0]["needs_review"])


class DiscTest(unittest.TestCase):
    def setUp(self):
        self.upper = bone([0, 0, 0.026], [0.02, 0.015, 0.01])
        self.lower = bone([0, 0, -0.006], [0.02, 0.015, 0.01])
        rng = np.random.default_rng(4)
        # Disc: the 12 mm gap between the boxes (z from 0.004 to 0.016).
        self.disc = np.column_stack((rng.uniform(-0.018, 0.018, 6000), rng.uniform(-0.013, 0.013, 6000), rng.uniform(0.0045, 0.0155, 6000)))

    def test_pattern_sits_on_endplates(self):
        pattern = geometry.disc_pattern(self.disc, self.upper, self.lower, [1.0, 0, 0], 0.002)
        self.assertAlmostEqual(pattern["upper_center"][2], 0.016, delta=0.0008)
        self.assertAlmostEqual(pattern["lower_center"][2], 0.004, delta=0.0008)
        self.assertTrue(np.allclose(pattern["axis"], [0, 0, 1], atol=0.12))
        self.assertEqual(pattern["upper_rim"].shape, (6, 3))
        self.assertGreater(pattern["upper_rim"][0][0], 0.015)  # rim 0 is anterior (+x)
        self.assertAlmostEqual(pattern["height"], 0.012, delta=0.0015)

    def test_deformer_identity_and_squeeze(self):
        deformer = geometry.DiscDeformer(self.disc, [0, 0, 0.004], [0, 0, 0.016])
        self.assertTrue(np.allclose(deformer.deform(IDENTITY, IDENTITY), self.disc))
        down = np.eye(4)
        down[2, 3] = -0.003  # upper vertebra moves 3 mm down: the disc is squeezed
        squeezed = deformer.deform(IDENTITY, down)
        middle = np.abs(self.disc[:, 2] - 0.01) < 0.001
        radial_before = np.linalg.norm(self.disc[middle][:, :2], axis=1).mean()
        radial_after = np.linalg.norm(squeezed[middle][:, :2], axis=1).mean()
        self.assertGreater(radial_after, radial_before * 1.1)  # bulges outward
        top = self.disc[:, 2] > 0.0154
        self.assertTrue(np.allclose(squeezed[top][:, 2], self.disc[top][:, 2] - 0.003, atol=2e-4))


class SharedMemoryTest(unittest.TestCase):
    def test_round_trip(self):
        owner = ipc.SharedState(body_count=3, group_count=2, create=True)
        try:
            worker = ipc.SharedState(name=owner.name)
            self.assertEqual((worker.body_count, worker.group_count), (3, 2))
            owner.set_activations([0.25, 1.0])
            self.assertTrue(np.allclose(worker.activations, [0.25, 1.0]))
            poses = np.arange(21, dtype=np.float64).reshape(3, 7)
            worker.write_poses(poses, [5.0])
            seq, read = owner.read_poses()
            self.assertTrue(np.allclose(read, poses))
            self.assertEqual(owner.read_poses(seq)[1], None)  # unchanged since seq
            self.assertEqual(owner.stats[ipc.S_SOLVE_MS], 5.0)
            worker.close()
        finally:
            owner.close()


class LengthScaleTest(unittest.TestCase):
    def _drop(self, scale):
        fixed = cs.Body("fixed", [0, 0, 0], [1, 0, 0, 0], fixed=True)
        free = cs.Body("free", [0.1 * scale, 0, 0], [1, 0, 0, 0], radius=0.01 * scale)
        constraint = cs.DistanceConstraint(fixed, [0, 0, 0], free, [0, 0, 0], 0.02 * scale)
        solver = cs.ChainSolver([fixed, free], [constraint], [], iterations=1, length_scale=scale)
        solver.solve()
        return free.position[0] / scale

    def test_step_cap_scales_with_units(self):
        # The 4 mm step cap holds the same physical distance in meters and in millimeter units.
        self.assertAlmostEqual(self._drop(1.0), self._drop(1000.0), places=9)
        self.assertAlmostEqual(self._drop(1.0), 0.1 - 0.004, places=9)


if __name__ == "__main__":
    unittest.main()
