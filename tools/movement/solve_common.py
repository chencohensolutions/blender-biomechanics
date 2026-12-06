"""Shared pieces of the movement solver tools (followers.py, fit_muscles.py).

Run with the repo's .venv (NumPy + Numba), not inside Blender. The tools read
`biomechanics_cache/movement_export.npz`, which Blender writes with Play > Poses > Movement >
Movement Report (or `ct_movement.export_data`), and work on the same chain package, joint
limits and pose predictor as the live rig.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
from _addon_import import load_addon_module  # noqa: E402

mm = load_addon_module("movement_math")
chain_package = load_addon_module("chain_package")
chain_solver = load_addon_module("chain_solver")

REPO = TOOLS.parent
CACHE = REPO / "biomechanics_cache"
PACKAGE = "ct_chain_package_fullbody_8"
LIMITS = "ct_joint_limits_fullbody_8"
PREDICTOR = os.path.join("ct_pose_predictor_fullbody_6", "pose_predictor.npz")
EXPORT = "movement_export.npz"

SETTLE_MM = 0.01  # the worker's settle threshold
MOMENTUM = 0.95  # heavy-ball factor, as in tools/ct_solver_worker.py
HOLD_COMPLIANCE = 1e-4  # a bone that is put somewhere (the worker's grabbed-bone hold)

GROUPS = {
    "Lumbar spine": [f"vertebrae_L{i}" for i in range(5, 0, -1)],
    "Thoracic spine": [f"vertebrae_T{i}" for i in range(12, 0, -1)],
    "Neck and head": [f"vertebrae_C{i}" for i in range(7, 0, -1)] + ["skull"],
    "Ribs left": [f"rib_left_{i}" for i in range(1, 13)],
    "Ribs right": [f"rib_right_{i}" for i in range(1, 13)],
    "Sternum": ["sternum"],
    "Shoulder blades and collar bones": ["clavicula_left", "clavicula_right", "scapula_left", "scapula_right"],
}
TRUNK = [name for group in ("Lumbar spine", "Thoracic spine", "Neck and head", "Ribs left", "Ribs right", "Sternum") for name in GROUPS[group]]


def cache_path(cache, name):
    return os.path.join(str(cache), name)


def add_common_arguments(parser):
    parser.add_argument("--cache", default=str(CACHE), help="the biomechanics_cache folder")
    parser.add_argument("--export", default=None, help="movement export .npz (default: <cache>/movement_export.npz)")
    parser.add_argument("--package", default=None, help="chain package folder (default: <cache>/ct_chain_package_fullbody_8)")
    parser.add_argument("--limits", default=None, help="joint-limit bundle (default: <cache>/ct_joint_limits_fullbody_8; 'none' = sampled contact)")
    parser.add_argument("--from", dest="start", default=None, help="pose to start from (default: Scan, else the first pose)")
    parser.add_argument("--to", dest="target", default=None, help="target pose (default: the last pose that is not the start)")
    parser.add_argument("--max-solves", type=int, default=4000, help="most solves for one settle")
    parser.add_argument("--settle-mm", type=float, default=SETTLE_MM)


def load_poses(args):
    """(export data, start name, target name, start pose, target pose aligned at the pelvis)."""
    path = args.export or cache_path(args.cache, EXPORT)
    if not os.path.exists(path):
        raise SystemExit(f"{path} is missing. In Blender: Play > Poses > Movement > Movement Report writes it.")
    data = mm.load_export(path)
    names = list(data["poses"])
    start = args.start or ("Scan" if "Scan" in names else names[0])
    target = args.target or next((n for n in reversed(names) if n != start), None)
    for name in (start, target):
        if name not in data["poses"]:
            raise SystemExit(f"no pose named {name!r}; the export has: {', '.join(names)}")
    pose_a = data["poses"][start]
    pose_b = on_pelvis(pose_a, data["poses"][target])
    return data, start, target, pose_a, pose_b


def on_pelvis(pose_a, pose_b, root="sacrum"):
    """pose_b moved as a whole so that its pelvis sits where pose_a's pelvis is."""
    if root not in pose_a or root not in pose_b:
        return dict(pose_b)
    shift = np.asarray(pose_a[root]) @ mm.inverse(np.asarray(pose_b[root]))
    return {name: shift @ np.asarray(matrix) for name, matrix in pose_b.items()}


def sample_points(data, per_bone=300, seed=0):
    """A few hundred surface points per bone (bone coordinates), for distances between poses."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, points in data["points"].items():
        if len(points) == 0:
            continue
        out[name] = points if len(points) <= per_bone else points[rng.choice(len(points), per_bone, replace=False)]
    return out


def apart_mm(points, matrix_a, matrix_b, units_mm):
    """Root-mean-square distance (mm) between a bone's points in two poses."""
    d = mm.apply(np.asarray(matrix_a), points) - mm.apply(np.asarray(matrix_b), points)
    return float(np.sqrt((d * d).sum(axis=1).mean())) * units_mm


class Session:
    """The rig's solver, loaded from the chain package, with poses given as bone matrices."""

    def __init__(self, cache=CACHE, package=None, limits=None, log=print):
        self.log = log
        package = package or cache_path(cache, PACKAGE)
        self.meta, self.arrays = chain_package.load_package(package)
        # Field paths are written absolute; follow the cache folder when the repo has moved.
        for key, path in list(self.meta["field_paths"].items()):
            if not os.path.exists(path):
                self.meta["field_paths"][key] = cache_path(cache, os.path.basename(path))
        self.solver = chain_package.build_solver(self.meta, self.arrays)
        self.names = [body.name for body in self.solver.bodies]
        self.index = {name: i for i, name in enumerate(self.names)}
        self.centers = np.asarray(self.arrays["body_center"], dtype=np.float64)
        self.units_per_mm = float(self.meta.get("units_per_mm", 0.001))
        self.base_holds = list(self.solver.pose_constraints)
        self.step = self.solver.solve
        self.compiled = False
        self.engine = None
        limits = cache_path(cache, LIMITS) if limits is None else limits
        try:
            fast = load_addon_module("chain_solver_fast")
            limit_list = []
            if limits and str(limits).lower() != "none" and os.path.isdir(limits):
                joint_limits = load_addon_module("joint_limits")
                _manifest, networks = joint_limits.load_bundle(limits)
                limit_list = joint_limits.limits_for_solver(self.solver, networks)
            self.engine = fast.FastSolver(self.solver, limits=limit_list, replace_contacts=True) if limit_list else fast.FastSolver(self.solver)
            self.step = self.engine.solve
            self.compiled = True
            log(f"solver: compiled, {len(limit_list)} learned joint limits")
        except ImportError as error:
            log(f"solver: NumPy fallback, slow ({error})")
        self.neutral = self.matrices()

    # -- poses as matrices ----------------------------------------------------

    def body_pose(self, name, matrix):
        matrix = np.asarray(matrix, dtype=np.float64)
        i = self.index[name]
        return matrix[:3, :3] @ self.centers[i] + matrix[:3, 3], chain_solver.matrix_to_quat(mm.pure_rotation(matrix))

    def matrices(self):
        out = {}
        for i, body in enumerate(self.solver.bodies):
            rotation = chain_solver.quat_to_matrix(body.quaternion)
            out[body.name] = mm.rigid(rotation, body.position - rotation @ self.centers[i])
        return out

    def set_pose(self, pose):
        """Put every body where `pose` has it (bodies the pose lacks go to the package pose)."""
        for i, body in enumerate(self.solver.bodies):
            if body.name in pose:
                position, quaternion = self.body_pose(body.name, pose[body.name])
            else:
                position, quaternion = self.arrays["body_position"][i], self.arrays["body_quaternion"][i]
            body.position[:] = position
            body.quaternion[:] = quaternion
        self.solver.c_lagrange[:] = 0.0
        self.solver.reset_warm_start()
        if self.compiled and hasattr(self.engine, "l_lagrange"):
            self.engine.l_lagrange[:] = 0.0

    def raw(self):
        return np.array([[*body.position, *body.quaternion] for body in self.solver.bodies])

    # -- holds ------------------------------------------------------------------

    def anchor(self, pose):
        """The package's own holds (soft pelvis anchor, loose limbs) aim at `pose`."""
        for hold in self.base_holds:
            if hold.body.name in pose:
                position, quaternion = self.body_pose(hold.body.name, pose[hold.body.name])
                hold.target_position[:] = position
                hold.target_quaternion[:] = quaternion
            hold.position_lagrange[:] = 0.0
            hold.rotation_lagrange[:] = 0.0

    def hold(self, pose, names, compliance=HOLD_COMPLIANCE):
        """Stiff holds that keep the bones `names` where `pose` has them; replaces earlier ones."""
        names = [n for n in names if n in self.index and n in pose]
        held = set(names)
        holds = []
        step = chain_solver.PoseConstraint.DEFAULT_POSITION_STEP * float(getattr(self.solver, "length_scale", 1.0))
        for name in names:
            position, quaternion = self.body_pose(name, pose[name])
            holds.append(chain_solver.PoseConstraint(self.solver.bodies[self.index[name]], position, quaternion, position_compliance=compliance,
                                                     rotation_compliance=compliance, max_position_step=step))
        self.solver.pose_constraints = [h for h in self.base_holds if h.body.name not in held] + holds
        return holds

    def release(self):
        self.solver.pose_constraints = list(self.base_holds)

    # -- settling ---------------------------------------------------------------

    def settle(self, max_solves=4000, settle_mm=SETTLE_MM, momentum=MOMENTUM):
        """Solve until the largest body movement per solve is under settle_mm (heavy-ball loop)."""
        solver = self.solver
        last = None
        move = float("inf")
        solves = 0
        converged = False
        for solves in range(1, max_solves + 1):
            before = self.raw()
            self.step()
            solved = self.raw()
            if not np.isfinite(solved).all():
                raise FloatingPointError("the solver diverged")
            if momentum > 0.0:
                previous = before if last is None else last
                if last is not None and np.sum((solved[:, :3] - previous[:, :3]) * (solved[:, :3] - before[:, :3])) < 0.0:
                    last = None  # overshoot: drop the momentum instead of ringing
                else:
                    pushed = solved + momentum * (solved - previous)
                    pushed[:, 3:] /= np.linalg.norm(pushed[:, 3:], axis=1)[:, None]
                    for body, row in zip(solver.bodies, pushed):
                        if not body.fixed:
                            body.position[:] = row[:3]
                            body.quaternion[:] = row[3:]
                    last = solved
            move = np.linalg.norm(self.raw()[:, :3] - before[:, :3], axis=1).max() / self.units_per_mm
            if move < settle_mm:
                converged = True
                break
        return {"solves": solves, "converged": converged, "last_move_mm": float(move), "strain": float(solver.max_strain()),
                "penetration_mm": float(solver.max_penetration()) / self.units_per_mm}

    def walk(self, pose_from, pose_to, names, stages=8, max_solves=4000, settle_mm=SETTLE_MM):
        """Carry the bones `names` from pose_from to pose_to in `stages` steps, the rest settling along."""
        record = None
        started = time.time()
        for stage in range(1, stages + 1):
            factor = stage / stages
            step_pose = {n: mm.blend_rigid(np.asarray(pose_from[n]), np.asarray(pose_to[n]), factor, self.centers[self.index[n]])
                         for n in names if n in self.index and n in pose_from and n in pose_to}
            self.hold(step_pose, list(step_pose))
            final = stage == stages
            record = self.settle(max_solves if final else max(200, max_solves // 8), settle_mm if final else settle_mm * 10.0)
        record["seconds"] = time.time() - started
        return record


def strains(session, count=8):
    """The most stretched ligament strings right now: [(name, strain)]."""
    solver = session.solver
    names = session.meta["constraint_names"]
    rows = sorted(((c.strain(), names[i]) for i, c in enumerate(solver.distance_constraints) if c.rest_length >= 0.003 * getattr(solver, "length_scale", 1.0)), reverse=True)
    return [(name, float(value)) for value, name in rows[:count]]
