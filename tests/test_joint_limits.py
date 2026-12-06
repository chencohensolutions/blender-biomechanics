"""Tests for biomechanics_addon/joint_limits.py (pure NumPy, no bpy).

Run: .venv/bin/python -m unittest tests.test_joint_limits -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from _addon_import import load_addon_module  # noqa: E402

jl = load_addon_module("joint_limits")
df = load_addon_module("distance_field")


def _box_field(half):
    origin, voxel, shape = df.grid_spec(-np.array(half), np.array(half), 0.001, 0.008)
    points = df.grid_points(origin, voxel, shape)
    exact = df.box_sdf(points, half).reshape(shape)
    return df.DistanceField(origin, voxel, df.sign_distances(np.abs(exact), exact, voxel))


def _box_samples(half, count=600, seed=1):
    rng = np.random.default_rng(seed)
    half = np.asarray(half)
    points = rng.uniform(-1.0, 1.0, size=(count, 3)) * half
    face = rng.integers(0, 3, size=count)
    sign = rng.choice([-1.0, 1.0], size=count)
    points[np.arange(count), face] = sign * half[face]
    return points


def _random_rotation(rng):
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


class FeatureTest(unittest.TestCase):
    def test_relative_pose_single_and_batched_agree(self):
        rng = np.random.default_rng(0)
        pa, pb = rng.normal(size=3), rng.normal(size=3)
        ra, rb = jl.quat_to_matrix(_random_rotation(rng)), jl.quat_to_matrix(_random_rotation(rng))
        t1, r1 = jl.relative_pose(pa, ra, pb, rb)
        t2, r2 = jl.relative_pose(pa[None], ra[None], pb[None], rb[None])
        self.assertTrue(np.allclose(t1, t2[0]))
        self.assertTrue(np.allclose(r1, r2[0]))
        # B's centre expressed in A's frame maps back to the world position of B.
        self.assertTrue(np.allclose(pa + ra @ t1, pb))

    def test_rotation_vectors_match_quaternion_matrices(self):
        axis = np.array([0.0, 0.0, 1.0])
        angle = 0.3
        q = np.array([np.cos(angle / 2), *(np.sin(angle / 2) * axis)])
        self.assertTrue(np.allclose(jl.rotation_vectors_to_matrices([angle * axis])[0], jl.quat_to_matrix(q)))


class NetworkTest(unittest.TestCase):
    def test_gradient_matches_finite_differences(self):
        net = jl.random_network(hidden=(16, 16), seed=3)
        net.in_mean[:] = np.linspace(-1, 1, 9)
        net.in_std[:] = np.linspace(0.5, 2.0, 9)
        net.out_mean, net.out_std = 1.5, 3.0
        rng = np.random.default_rng(4)
        features = rng.normal(size=(5, 9))
        clearance, grad = net.gradient(features)
        self.assertTrue(np.allclose(clearance, net.clearance(features)))
        eps = 1e-6
        for k in range(9):
            plus = features.copy()
            plus[:, k] += eps
            minus = features.copy()
            minus[:, k] -= eps
            numeric = (net.clearance(plus) - net.clearance(minus)) / (2 * eps)
            self.assertTrue(np.allclose(grad[:, k], numeric, atol=1e-6), msg=f"feature {k}")

    def test_round_trip_through_dict(self):
        net = jl.random_network(seed=5)
        net.meta = {"pair": ["L3", "L4"]}
        back = jl.LimitNetwork.from_dict(net.to_dict())
        features = np.random.default_rng(6).normal(size=(3, 9))
        self.assertTrue(np.allclose(net.clearance(features), back.clearance(features)))
        self.assertEqual(back.meta["pair"], ["L3", "L4"])


class ClearanceTest(unittest.TestCase):
    def test_pair_clearance_of_two_boxes(self):
        half = (0.01, 0.01, 0.01)
        field = _box_field(half)
        samples = _box_samples(half)
        # Boxes side by side along x with a 4 mm gap: clearance 4 mm.
        t_rel = np.array([[0.024, 0.0, 0.0], [0.016, 0.0, 0.0]])
        r_rel = np.repeat(np.eye(3)[None], 2, axis=0)
        clearance = jl.pair_clearance(field, samples, field, samples, t_rel, r_rel)
        self.assertAlmostEqual(clearance[0], 0.004, delta=0.0007)
        self.assertLess(clearance[1], 0.0)  # overlapping by 4 mm


class JointLimitTest(unittest.TestCase):
    def _generalized_numeric(self, limit, positions, quaternions):
        """Finite differences of clearance (solver units) w.r.t. the generalized coordinates."""
        eps = 1e-6
        a, b = limit.index_a, limit.index_b

        def value(p, q):
            return limit.clearance_mm(p, q) * limit.units_per_mm

        grads = {}
        for index in (a, b):
            g_p = np.zeros(3)
            for k in range(3):
                plus, minus = positions.copy(), positions.copy()
                plus[index, k] += eps
                minus[index, k] -= eps
                g_p[k] = (value(plus, quaternions) - value(minus, quaternions)) / (2 * eps)
            g_t = np.zeros(3)
            for k in range(3):
                axis = np.zeros(3)
                axis[k] = eps
                plus, minus = quaternions.copy(), quaternions.copy()
                plus[index] = _rotate_quat(quaternions[index], axis)
                minus[index] = _rotate_quat(quaternions[index], -axis)
                g_t[k] = (value(positions, plus) - value(positions, minus)) / (2 * eps)
            grads[index] = (g_p, g_t)
        return grads

    def test_generalized_gradient_matches_finite_differences(self):
        net = jl.random_network(hidden=(16, 16), seed=7)
        limit = jl.JointLimit(0, 1, net, units_per_mm=0.001)
        rng = np.random.default_rng(8)
        positions = rng.normal(scale=0.02, size=(2, 3))
        quaternions = np.array([_random_rotation(rng), _random_rotation(rng)])
        _c, g_pa, g_ta, g_pb, g_tb = limit.generalized_gradient(positions, quaternions)
        numeric = self._generalized_numeric(limit, positions, quaternions)
        self.assertTrue(np.allclose(g_pa, numeric[0][0], rtol=1e-4, atol=1e-7), msg=f"{g_pa} vs {numeric[0][0]}")
        self.assertTrue(np.allclose(g_pb, numeric[1][0], rtol=1e-4, atol=1e-7), msg=f"{g_pb} vs {numeric[1][0]}")
        self.assertTrue(np.allclose(g_ta, numeric[0][1], rtol=1e-4, atol=1e-7), msg=f"{g_ta} vs {numeric[0][1]}")
        self.assertTrue(np.allclose(g_tb, numeric[1][1], rtol=1e-4, atol=1e-7), msg=f"{g_tb} vs {numeric[1][1]}")

    def test_projection_restores_margin_and_only_pushes_apart(self):
        # A "network" whose clearance is simply the x distance minus 20 mm (two 10 mm half-boxes).
        net = jl.LimitNetwork(
            [np.zeros((9, 2))], [np.zeros(2)], np.zeros(9), np.ones(9), 0.0, 1.0
        )
        net.weights[0][0, 0] = 1.0  # clearance = t_x (mm)
        net.biases[0][0] = -20.0
        limit = jl.JointLimit(0, 1, net, units_per_mm=0.001, margin_mm=1.0)
        positions = np.array([[0.0, 0.0, 0.0], [0.0195, 0.0, 0.0]])  # clearance -0.5 mm
        quaternions = np.array([[1.0, 0, 0, 0], [1.0, 0, 0, 0]])
        inverse_mass = np.array([0.0, 1.0])
        inverse_inertia = np.array([0.0, 100.0])
        for _ in range(5):
            limit.project(positions, quaternions, inverse_mass, inverse_inertia)
        self.assertAlmostEqual(positions[1, 0], 0.021, places=6)  # clearance == margin
        self.assertGreater(limit.lagrange, 0.0)
        # A new solve starts with no multiplier; already clear: nothing moves, never negative.
        limit.reset()
        positions[1, 0] = 0.030
        limit.project(positions, quaternions, inverse_mass, inverse_inertia)
        self.assertAlmostEqual(positions[1, 0], 0.030)
        self.assertGreaterEqual(limit.lagrange, 0.0)


def _rotate_quat(q, rotation_vector):
    """Apply a small world-frame rotation vector to quaternion q (w, x, y, z)."""
    angle = np.linalg.norm(rotation_vector)
    if angle < 1e-15:
        return q.copy()
    axis = rotation_vector / angle
    dq = np.array([np.cos(angle / 2), *(np.sin(angle / 2) * axis)])
    w1, x1, y1, z1 = dq
    w2, x2, y2, z2 = q
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


if __name__ == "__main__":
    unittest.main()
