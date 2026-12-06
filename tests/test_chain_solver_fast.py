"""The compiled solver must reproduce the NumPy solver (needs numba in the .venv).

Run: .venv/bin/python -m unittest tests.test_chain_solver_fast -v

The package test uses the exported chain package in the Google Drive cache when it
exists (set BIOMECHANICS_CHAIN_PACKAGE to point elsewhere) and is skipped otherwise.
"""

import glob
import os
import sys
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from _addon_import import load_addon_module  # noqa: E402

cs = load_addon_module("chain_solver")
df = load_addon_module("distance_field")
jl = load_addon_module("joint_limits")
try:
    fast = load_addon_module("chain_solver_fast")
except ImportError:  # pragma: no cover
    fast = None

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
_SPINE = os.environ.get("SPINE_DRIVE") or next(
    iter(sorted(glob.glob(os.path.expanduser("~/Library/CloudStorage/GoogleDrive-*/My Drive/spine")))), ""
)
DEFAULT_PACKAGE = os.path.join(_SPINE, "biomechanics_cache", "chain_package")


def _box_field(half):
    origin, voxel, shape = df.grid_spec(-np.array(half), np.array(half), 0.001, 0.008)
    points = df.grid_points(origin, voxel, shape)
    exact = df.box_sdf(points, half).reshape(shape)
    return df.DistanceField(origin, voxel, df.sign_distances(np.abs(exact), exact, voxel))


def _box_samples(half, count=400, seed=1):
    rng = np.random.default_rng(seed)
    half = np.asarray(half)
    points = rng.uniform(-1.0, 1.0, size=(count, 3)) * half
    face = rng.integers(0, 3, size=count)
    sign = rng.choice([-1.0, 1.0], size=count)
    points[np.arange(count), face] = sign * half[face]
    return points


def _stack(with_limit=False):
    """Three box bodies on a fixed base: ligaments, a strut, a muscle, a pose pull, contacts."""
    half = (0.01, 0.01, 0.008)
    field = _box_field(half)
    samples = _box_samples(half)
    base = cs.Body("base", [0, 0, 0], IDENTITY, fixed=True)
    mid = cs.Body("mid", [0.0, 0.0, 0.02], IDENTITY, mass=1.0, radius=0.012)
    top = cs.Body("top", [0.0, 0.0, 0.04], IDENTITY, mass=1.0, radius=0.012)
    bodies = [base, mid, top]
    constraints = []
    for a, b in ((base, mid), (mid, top)):
        for dx, dy in ((0.008, 0.0), (-0.008, 0.0), (0.0, 0.008), (0.0, -0.008)):
            constraints.append(cs.DistanceConstraint(a, [dx, dy, 0.008], b, [dx, dy, -0.008], 0.004, compliance=0.02, unilateral=True, slack=0.05))
        constraints.append(cs.DistanceConstraint(a, [0, 0, 0.008], b, [0, 0, -0.008], 0.004, mode="compression"))
        constraints.append(cs.DistanceConstraint(a, [0, 0, 0.008], b, [0, 0, -0.008], 0.004, compliance=0.5, mode="both"))
    pairs = [cs.CollisionPair(a, samples, field, b, samples, field, margin=0.0005) for a, b in ((base, mid), (mid, top))]
    muscles = [
        cs.MuscleElement(base, [0.012, 0, 0], top, [0.012, 0, 0], group=0, strength=0.0002),
        cs.MuscleElement(base, [-0.012, 0, 0], top, [-0.012, 0, 0], group=1, strength=0.0002),
    ]
    pull = cs.PoseConstraint(top, [0.006, 0.002, 0.041], IDENTITY, position_compliance=1e-3, rotation_compliance=1e-3)
    solver = cs.ChainSolver(bodies, constraints, pairs, [pull], iterations=4, substeps=2, muscles=muscles, group_count=2, gravity=(0, 0, -0.0002))
    solver.activations[0] = 0.7
    limits = []
    if with_limit:
        net = jl.random_network(hidden=(16, 16), seed=11)
        net.in_mean[:3] = [0.0, 0.0, 20.0]
        net.in_std[:] = 5.0
        net.out_mean, net.out_std = 1.0, 2.0
        limits = [jl.JointLimit(0, 1, net, units_per_mm=0.001, margin_mm=0.5), jl.JointLimit(1, 2, net, units_per_mm=0.001, margin_mm=0.5)]
    return solver, limits


def _positions(solver):
    return np.array([b.position for b in solver.bodies]), np.array([b.quaternion for b in solver.bodies])


@unittest.skipIf(fast is None, "numba not installed")
class SyntheticStackTest(unittest.TestCase):
    def test_matches_numpy_solver_over_several_solves(self):
        reference, _ = _stack()
        compiled_host, _ = _stack()
        compiled = fast.FastSolver(compiled_host)
        for _ in range(6):
            reference.solve()
            compiled.solve()
            p1, q1 = _positions(reference)
            p2, q2 = _positions(compiled_host)
            self.assertTrue(np.allclose(p1, p2, atol=1e-9), msg=f"positions differ by {np.abs(p1 - p2).max()}")
            self.assertTrue(np.allclose(q1, q2, atol=1e-9))
        self.assertTrue(np.allclose(reference.c_lagrange, compiled_host.c_lagrange, atol=1e-9))
        self.assertAlmostEqual(reference.max_penetration(), compiled_host.max_penetration(), places=9)
        # Something actually happened: the muscle and the pull moved the stack.
        self.assertGreater(np.abs(_positions(reference)[0][2] - [0.0, 0.0, 0.04]).max(), 1e-4)

    def test_learned_limits_match_python_projection(self):
        reference, ref_limits = _stack(with_limit=True)
        jl.attach_limits(reference, ref_limits, replace_contacts=False)
        compiled_host, limits = _stack(with_limit=True)
        compiled = fast.FastSolver(compiled_host, limits=limits, replace_contacts=False)
        for _ in range(4):
            reference.solve()
            compiled.solve()
            p1, _q1 = _positions(reference)
            p2, _q2 = _positions(compiled_host)
            self.assertTrue(np.allclose(p1, p2, atol=1e-9), msg=f"positions differ by {np.abs(p1 - p2).max()}")
        for a, b in zip(ref_limits, limits):
            self.assertAlmostEqual(a.last_clearance_mm, b.last_clearance_mm, places=7)
            self.assertAlmostEqual(a.lagrange, b.lagrange, places=9)


@unittest.skipIf(fast is None, "numba not installed")
class OutOfRangeFallbackTest(unittest.TestCase):
    def test_limit_outside_its_trained_range_hands_the_pair_to_contacts(self):
        # A tiny trained range around a pose the stack never visits: both limits are out of range from
        # the first solve, so with replace_contacts the sampled contacts must take over.
        reference, ref_limits = _stack(with_limit=True)
        compiled_host, limits = _stack(with_limit=True)
        for group in (ref_limits, limits):
            for limit in group:
                limit.trained_range = (np.array([0.0, 0.0, 0.2]), np.eye(3), np.array([0.5, 0.5, 0.5]), np.array([1.0, 1.0, 1.0]))
                limit.pair_index = limit.index_a  # pairs are (base,mid)=0 and (mid,top)=1 in _stack
        jl.attach_limits(reference, ref_limits, replace_contacts=True)
        compiled = fast.FastSolver(compiled_host, limits=limits, replace_contacts=True)
        for _ in range(4):
            reference.solve()
            compiled.solve()
            p1, _ = _positions(reference)
            p2, _ = _positions(compiled_host)
            self.assertTrue(np.allclose(p1, p2, atol=1e-9), msg=f"positions differ by {np.abs(p1 - p2).max()}")
        self.assertEqual(compiled.limits_out_of_range, 2)
        self.assertEqual(reference.limits_out_of_range, 2)
        # Contacts did their job: the boxes did not sink into each other.
        self.assertLess(compiled_host.max_penetration(), 0.0015)
        self.assertTrue(all(np.isnan(l.last_clearance_mm) for l in limits))


@unittest.skipIf(fast is None, "numba not installed")
class PackageTest(unittest.TestCase):
    def setUp(self):
        self.package = os.environ.get("BIOMECHANICS_CHAIN_PACKAGE", DEFAULT_PACKAGE)
        chain = os.path.join(self.package, "chain.json")
        if not os.path.exists(chain):
            self.skipTest("chain package not available")
        try:  # an online-only Google Drive file can be listed but time out when read
            with open(chain, "rb") as handle:
                handle.read(1)
        except OSError as error:
            self.skipTest(f"chain package not readable: {error}")
        self.chain_package = load_addon_module("chain_package")

    def test_matches_numpy_solver_on_the_exported_chain(self):
        meta, arrays = self.chain_package.load_package(self.package)
        reference = self.chain_package.build_solver(meta, arrays, gravity=(0, 0, 0))
        host = self.chain_package.build_solver(meta, arrays, gravity=(0, 0, 0))
        labels = meta.get("muscle_group_labels") or []
        chosen = [i for i, label in enumerate(labels) if "erector" in str(label).lower()]
        reference.activations[chosen] = 0.6
        host.activations[chosen] = 0.6
        compiled = fast.FastSolver(host)
        compiled.solve()  # compile
        reference.solve()
        for _ in range(3):
            t = time.perf_counter()
            reference.solve()
            reference_ms = (time.perf_counter() - t) * 1000
            t = time.perf_counter()
            compiled.solve()
            compiled_ms = (time.perf_counter() - t) * 1000
            p1, _ = _positions(reference)
            p2, _ = _positions(host)
            self.assertTrue(np.allclose(p1, p2, atol=1e-7), msg=f"positions differ by {np.abs(p1 - p2).max() * 1000:.4f} mm")
        print(f"\n[chain package] numpy {reference_ms:.0f} ms/solve, compiled {compiled_ms:.1f} ms/solve")


if __name__ == "__main__":
    unittest.main()
