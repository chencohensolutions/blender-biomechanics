"""Learned joint limits: one small network per bone pair that predicts clearance (bpy-free).

A joint limit network takes the pose of bone B expressed in bone A's body frame and
returns the signed clearance between the two bone surfaces in millimetres (negative
means overlap) plus a validity logit. Inside the chain solver it acts as a smooth,
unilateral constraint that starts pushing the bones apart just before they touch,
where the sampled distance-field contact only acts after they overlap.

Pose features (9 values, continuous across every rotation):

    t_rel (3)  position of B's centre in A's frame, in millimetres
    r1, r2 (6) first two columns of R_rel = R_a^T R_b

Networks are trained outside Blender (`tools/train_joint_limits.py`, PyTorch) and
stored as plain NumPy weight files, so inference and its gradient run here in
NumPy with no dependency beyond what Blender ships.

Everything in this module works on the solver's arrays (positions (N,3),
quaternions (N,4) in w,x,y,z) so `project_limit` can be called from inside a
ChainSolver sweep like any other constraint batch.
"""

import json
import os

import numpy as np

FEATURE_COUNT = 9
DEFAULT_MARGIN_MM = 1.0
DEFAULT_HIDDEN = (64, 64)


# ---------------------------------------------------------------------------
# Pose features


def quat_to_matrix(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def quats_to_matrices(quaternions):
    q = np.asarray(quaternions, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    out = np.empty((len(q), 3, 3))
    out[:, 0, 0] = 1 - 2 * (y * y + z * z)
    out[:, 0, 1] = 2 * (x * y - z * w)
    out[:, 0, 2] = 2 * (x * z + y * w)
    out[:, 1, 0] = 2 * (x * y + z * w)
    out[:, 1, 1] = 1 - 2 * (x * x + z * z)
    out[:, 1, 2] = 2 * (y * z - x * w)
    out[:, 2, 0] = 2 * (x * z - y * w)
    out[:, 2, 1] = 2 * (y * z + x * w)
    out[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return out


def rotation_vectors_to_matrices(vectors):
    """Rodrigues: (N, 3) rotation vectors in radians to (N, 3, 3) matrices."""
    v = np.asarray(vectors, dtype=np.float64).reshape(-1, 3)
    angle = np.linalg.norm(v, axis=1)
    small = angle < 1e-12
    axis = np.where(small[:, None], 0.0, v / np.where(small, 1.0, angle)[:, None])
    k = np.zeros((len(v), 3, 3))
    k[:, 0, 1], k[:, 0, 2] = -axis[:, 2], axis[:, 1]
    k[:, 1, 0], k[:, 1, 2] = axis[:, 2], -axis[:, 0]
    k[:, 2, 0], k[:, 2, 1] = -axis[:, 1], axis[:, 0]
    s = np.sin(angle)[:, None, None]
    c = (1.0 - np.cos(angle))[:, None, None]
    return np.eye(3)[None] + s * k + c * (k @ k)


def relative_pose(position_a, rotation_a, position_b, rotation_b):
    """Pose of B in A's frame: (t_rel (…,3), R_rel (…,3,3)). Accepts single or batched inputs."""
    position_a = np.asarray(position_a, dtype=np.float64)
    position_b = np.asarray(position_b, dtype=np.float64)
    rotation_a = np.asarray(rotation_a, dtype=np.float64)
    rotation_b = np.asarray(rotation_b, dtype=np.float64)
    delta = position_b - position_a
    if rotation_a.ndim == 2:
        return rotation_a.T @ delta, rotation_a.T @ rotation_b
    t_rel = np.einsum("nji,nj->ni", rotation_a, delta)
    r_rel = np.einsum("nji,njk->nik", rotation_a, rotation_b)
    return t_rel, r_rel


def pose_features(t_rel_mm, r_rel):
    """(…,3) translation in mm and (…,3,3) rotation to (…,9) features."""
    t = np.asarray(t_rel_mm, dtype=np.float64)
    r = np.asarray(r_rel, dtype=np.float64)
    if r.ndim == 2:
        return np.concatenate([t, r[:, 0], r[:, 1]])
    return np.concatenate([t, r[:, :, 0], r[:, :, 1]], axis=-1)


# ---------------------------------------------------------------------------
# Network


class LimitNetwork:
    """Tanh MLP: 9 features -> hidden layers -> (clearance mm, validity logit).

    Weights are stored as W_i (in, out) and b_i (out,). Inputs are standardised with
    the stored mean and std; the clearance output is de-standardised with
    `out_mean`/`out_std`. `gradient` returns d clearance / d features (mm per
    feature unit) for the solver's push direction.
    """

    def __init__(self, weights, biases, in_mean, in_std, out_mean, out_std, meta=None):
        self.weights = [np.asarray(w, dtype=np.float64) for w in weights]
        self.biases = [np.asarray(b, dtype=np.float64) for b in biases]
        self.in_mean = np.asarray(in_mean, dtype=np.float64)
        self.in_std = np.asarray(in_std, dtype=np.float64)
        self.out_mean = float(out_mean)
        self.out_std = float(out_std)
        self.meta = dict(meta or {})

    @property
    def hidden_sizes(self):
        return tuple(w.shape[1] for w in self.weights[:-1])

    def _forward(self, features):
        x = (np.asarray(features, dtype=np.float64).reshape(-1, FEATURE_COUNT) - self.in_mean) / self.in_std
        activations = [x]
        pre = []
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            z = x @ w + b
            pre.append(z)
            x = np.tanh(z)
            activations.append(x)
        out = x @ self.weights[-1] + self.biases[-1]
        return activations, pre, out

    def predict(self, features):
        """(clearance_mm (N,), validity_probability (N,))."""
        _activations, _pre, out = self._forward(features)
        clearance = out[:, 0] * self.out_std + self.out_mean
        validity = 1.0 / (1.0 + np.exp(-out[:, 1]))
        return clearance, validity

    def clearance(self, features):
        return self.predict(features)[0]

    def gradient(self, features):
        """(clearance_mm (N,), d clearance / d features (N, 9))."""
        activations, pre, out = self._forward(features)
        clearance = out[:, 0] * self.out_std + self.out_mean
        # Back-propagate the clearance head only.
        grad = np.broadcast_to(self.weights[-1][:, 0] * self.out_std, (len(clearance), self.weights[-1].shape[0])).copy()
        for w, z in zip(reversed(self.weights[:-1]), reversed(pre)):
            grad = grad * (1.0 - np.tanh(z) ** 2)
            grad = grad @ w.T
        return clearance, grad / self.in_std

    def to_dict(self):
        data = {"in_mean": self.in_mean, "in_std": self.in_std, "out_mean": np.array(self.out_mean), "out_std": np.array(self.out_std)}
        for index, (w, b) in enumerate(zip(self.weights, self.biases)):
            data[f"W{index}"] = w
            data[f"b{index}"] = b
        data["meta"] = np.array(json.dumps(self.meta))
        return data

    @classmethod
    def from_dict(cls, data):
        weights, biases = [], []
        index = 0
        while f"W{index}" in data:
            weights.append(data[f"W{index}"])
            biases.append(data[f"b{index}"])
            index += 1
        meta = json.loads(str(data["meta"])) if "meta" in data else {}
        return cls(weights, biases, data["in_mean"], data["in_std"], float(data["out_mean"]), float(data["out_std"]), meta)

    def save(self, path):
        np.savez(path, **self.to_dict())

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls.from_dict({key: data[key] for key in data.files})


def random_network(hidden=DEFAULT_HIDDEN, seed=0):
    """An untrained network with the right shapes (tests and smoke runs)."""
    rng = np.random.default_rng(seed)
    sizes = (FEATURE_COUNT, *hidden, 2)
    weights = [rng.normal(0.0, 1.0 / np.sqrt(a), size=(a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
    biases = [np.zeros(b) for b in sizes[1:]]
    return LimitNetwork(weights, biases, np.zeros(FEATURE_COUNT), np.ones(FEATURE_COUNT), 0.0, 1.0)


# ---------------------------------------------------------------------------
# Ground-truth clearance from distance fields


def pair_clearance(field_a, samples_a, field_b, samples_b, t_rel, r_rel, chunk=256):
    """Signed clearance (solver units) between A and B for each relative pose.

    `field_a`/`field_b` answer `.sample(points)` in the body-centred frame of their
    bone; `samples_*` are (S, 3) surface points in that same frame; `t_rel` (P, 3)
    and `r_rel` (P, 3, 3) give B in A's frame. The clearance is the smaller of the
    two one-sided minima (B's samples in A's field, A's samples in B's field).
    """
    t_rel = np.asarray(t_rel, dtype=np.float64).reshape(-1, 3)
    r_rel = np.asarray(r_rel, dtype=np.float64).reshape(-1, 3, 3)
    count = len(t_rel)
    out = np.empty(count)
    for start in range(0, count, chunk):
        stop = min(start + chunk, count)
        t = t_rel[start:stop]
        r = r_rel[start:stop]
        # B's samples into A's frame: x = R s + t
        in_a = np.einsum("pij,sj->psi", r, samples_b) + t[:, None, :]
        min_a = field_a.sample(in_a.reshape(-1, 3)).reshape(stop - start, -1).min(axis=1)
        # A's samples into B's frame: x = R^T (s - t)
        in_b = np.einsum("pji,psj->psi", r, samples_a[None, :, :] - t[:, None, :])
        min_b = field_b.sample(in_b.reshape(-1, 3)).reshape(stop - start, -1).min(axis=1)
        out[start:stop] = np.minimum(min_a, min_b)
    return out


# ---------------------------------------------------------------------------
# Solver-side constraint


def _skew_cross(a, b):
    return np.cross(a, b)


class JointLimit:
    """A learned limit between two solver bodies, projected like an XPBD constraint.

    `units_per_mm` converts the network's millimetres to solver length units.
    `margin_mm` is the clearance the constraint maintains; the push begins when the
    predicted clearance drops below it. The multiplier is clamped at or above zero
    so the limit only ever pushes the bones apart.
    """

    def __init__(self, index_a, index_b, network, units_per_mm=0.001, margin_mm=DEFAULT_MARGIN_MM, compliance=0.0, name="", trained_range=None):
        self.index_a = int(index_a)
        self.index_b = int(index_b)
        self.network = network
        self.units_per_mm = float(units_per_mm)
        self.margin_mm = float(margin_mm)
        self.compliance = float(compliance)
        self.name = name
        self.lagrange = 0.0
        self.last_clearance_mm = float("nan")
        # Trained range: (neutral_t (3, solver units), neutral_r (3,3), range_mm (3), range_deg (3)).
        # Outside it the network extrapolates, so the solver falls back to sampled contact for
        # this pair (see `in_range`). None = no range known, always trusted.
        self.trained_range = None
        if trained_range is not None:
            neutral_t, neutral_r, range_mm, range_deg = trained_range
            self.trained_range = (
                np.asarray(neutral_t, dtype=np.float64).reshape(3),
                np.asarray(neutral_r, dtype=np.float64).reshape(3, 3),
                np.asarray(range_mm, dtype=np.float64).reshape(3),
                np.asarray(range_deg, dtype=np.float64).reshape(3),
            )

    RANGE_SLACK = 1.05  # a little beyond the sampled edge still counts as inside

    def in_range(self, positions, quaternions):
        """True when B's pose relative to A lies within the range the network was trained on."""
        if self.trained_range is None:
            return True
        neutral_t, neutral_r, range_mm, range_deg = self.trained_range
        rotation_a = quat_to_matrix(quaternions[self.index_a])
        rotation_b = quat_to_matrix(quaternions[self.index_b])
        t_rel, r_rel = relative_pose(positions[self.index_a], rotation_a, positions[self.index_b], rotation_b)
        t_off_mm = (t_rel - neutral_t) / self.units_per_mm
        if np.any(np.abs(t_off_mm) > range_mm * self.RANGE_SLACK):
            return False
        r_delta = r_rel @ neutral_r.T
        angle = np.arccos(np.clip((np.trace(r_delta) - 1.0) / 2.0, -1.0, 1.0))
        axis = np.array([r_delta[2, 1] - r_delta[1, 2], r_delta[0, 2] - r_delta[2, 0], r_delta[1, 0] - r_delta[0, 1]])
        norm = np.linalg.norm(axis)
        vector_deg = np.degrees(angle) * (axis / norm if norm > 1e-12 else np.zeros(3))
        return not np.any(np.abs(vector_deg) > range_deg * self.RANGE_SLACK)

    def reset(self):
        """Forget the accumulated multiplier (call at the start of each solve, as for contacts)."""
        self.lagrange = 0.0

    def features(self, positions, quaternions):
        rotation_a = quat_to_matrix(quaternions[self.index_a])
        rotation_b = quat_to_matrix(quaternions[self.index_b])
        t_rel, r_rel = relative_pose(positions[self.index_a], rotation_a, positions[self.index_b], rotation_b)
        return pose_features(t_rel / self.units_per_mm, r_rel), rotation_a, rotation_b

    def clearance_mm(self, positions, quaternions):
        features, _ra, _rb = self.features(positions, quaternions)
        return float(self.network.clearance(features)[0])

    def generalized_gradient(self, positions, quaternions):
        """Return (clearance_mm, grad_pa, grad_ta, grad_pb, grad_tb) in solver units per unit.

        The gradient of the clearance (in solver length units) with respect to the
        world position of A and B and to a small world-frame rotation of each.
        """
        features, rotation_a, rotation_b = self.features(positions, quaternions)
        clearance, grad = self.network.gradient(features)
        clearance = float(clearance[0])
        grad = grad[0]
        # mm per mm -> units per unit for translation; mm per unit column for rotation.
        g_t = grad[:3]  # d c_mm / d t_mm == d c_units / d t_units
        g_r1 = grad[3:6] * self.units_per_mm  # d c_units / d r1
        g_r2 = grad[6:9] * self.units_per_mm
        world_t = rotation_a @ g_t
        world_r1 = rotation_a @ g_r1
        world_r2 = rotation_a @ g_r2
        b1 = rotation_b[:, 0]
        b2 = rotation_b[:, 1]
        delta = positions[self.index_b] - positions[self.index_a]
        rot_terms = _skew_cross(b1, world_r1) + _skew_cross(b2, world_r2)
        grad_pb = world_t
        grad_pa = -world_t
        grad_tb = rot_terms
        grad_ta = -_skew_cross(delta, world_t) - rot_terms
        return clearance, grad_pa, grad_ta, grad_pb, grad_tb

    def project(self, positions, quaternions, inverse_mass, inverse_inertia, max_linear_step=None, max_angular_step=None):
        """One XPBD step; mutates positions/quaternions, returns the clearance (mm) seen."""
        clearance, g_pa, g_ta, g_pb, g_tb = self.generalized_gradient(positions, quaternions)
        self.last_clearance_mm = clearance
        violation = (clearance - self.margin_mm) * self.units_per_mm  # C >= 0 wanted
        a, b = self.index_a, self.index_b
        w = (
            inverse_mass[a] * g_pa @ g_pa
            + inverse_inertia[a] * g_ta @ g_ta
            + inverse_mass[b] * g_pb @ g_pb
            + inverse_inertia[b] * g_tb @ g_tb
        )
        total = w + self.compliance
        if total <= 0.0:
            return clearance
        delta = (-violation - self.compliance * self.lagrange) / total
        delta = max(self.lagrange + delta, 0.0) - self.lagrange  # unilateral: only push apart
        if delta == 0.0:
            return clearance
        self.lagrange += delta
        for index, g_p, g_t in ((a, g_pa, g_ta), (b, g_pb, g_tb)):
            if inverse_mass[index] <= 0.0:
                continue
            step = inverse_mass[index] * delta * g_p
            if max_linear_step is not None:
                size = np.linalg.norm(step)
                if size > max_linear_step:
                    step *= max_linear_step / size
            positions[index] += step
            spin = inverse_inertia[index] * delta * g_t
            if max_angular_step is not None:
                size = np.linalg.norm(spin)
                if size > max_angular_step:
                    spin *= max_angular_step / size
            q = quaternions[index]
            w0, x, y, z = q
            ax, ay, az = spin
            q[0] += 0.5 * (-ax * x - ay * y - az * z)
            q[1] += 0.5 * (ax * w0 + ay * z - az * y)
            q[2] += 0.5 * (ay * w0 + az * x - ax * z)
            q[3] += 0.5 * (az * w0 + ax * y - ay * x)
            q /= np.linalg.norm(q)
        return clearance


# ---------------------------------------------------------------------------
# Attaching limits to a ChainSolver without changing its code


def limits_for_solver(solver, networks, margin_mm=None):
    """Build a JointLimit for every collision pair of `solver` that has a trained network.

    `networks` maps (name_a, name_b) -> LimitNetwork (either order is accepted).
    `margin_mm` overrides the per-pair `suggested_margin_mm` from training.
    """
    units_per_mm = getattr(solver, "length_scale", 1.0) / 1000.0
    limits = []
    for pair in solver.collision_pairs:
        key = (pair.body_a.name, pair.body_b.name)
        swapped = (pair.body_b.name, pair.body_a.name)
        if key in networks:
            network, a, b = networks[key], pair.body_a, pair.body_b
        elif swapped in networks:
            network, a, b = networks[swapped], pair.body_b, pair.body_a
        else:
            continue
        if margin_mm is not None:
            margin = margin_mm
        else:
            # Never demand more clearance than the sampled contact pair allows (a pair with a
            # negative margin tolerates that much overlap, for example rib heads in their facets).
            margin = float(network.meta.get("suggested_margin_mm", DEFAULT_MARGIN_MM))
            margin = min(margin, float(pair.margin) / units_per_mm)
        meta = network.meta
        trained_range = None
        if all(meta.get(key) is not None for key in ("neutral_t", "neutral_r", "range_mm", "range_deg")):
            trained_range = (meta["neutral_t"], meta["neutral_r"], meta["range_mm"], meta["range_deg"])
        limit = JointLimit(a.index, b.index, network, units_per_mm=units_per_mm, margin_mm=margin, name=f"{a.name}-{b.name}", trained_range=trained_range)
        limit.pair_index = solver.collision_pairs.index(pair)
        limits.append(limit)
    return limits


def attach_limits(solver, limits, replace_contacts=False):
    """Project `limits` in every sweep of `solver`, before (or instead of) its sampled contacts.

    Wraps `solver._project_contacts`; returns a function that restores the original.
    With `replace_contacts` the sampled contacts are skipped entirely, which is the
    configuration the interactive loop wants once the networks are trusted.
    """
    original = solver._project_contacts
    original_solve = solver.solve
    max_linear = getattr(solver, "max_linear_step", None)
    max_angular = getattr(solver, "MAX_ANGULAR_STEP", None)

    def project_contacts(positions, quaternions):
        ordered = limits if solver._sweep % 2 == 0 else limits[::-1]
        fallback = []
        for limit in ordered:
            if limit.in_range(positions, quaternions):
                limit.project(positions, quaternions, solver.inverse_mass, solver.inverse_inertia, max_linear, max_angular)
            else:
                limit.last_clearance_mm = float("nan")
                pair_index = getattr(limit, "pair_index", None)
                if pair_index is not None:
                    fallback.append(solver.collision_pairs[pair_index])
        solver.limits_out_of_range = len(fallback)
        if not replace_contacts:
            original(positions, quaternions)
        elif fallback:
            # Outside a network's trained range its pair gets exact sampled contact instead.
            all_pairs = solver.collision_pairs
            solver.collision_pairs = [pair for pair in all_pairs if pair in fallback]
            try:
                original(positions, quaternions)
            finally:
                solver.collision_pairs = all_pairs

    def solve():
        for limit in limits:
            limit.reset()
        return original_solve()

    solver._project_contacts = project_contacts
    solver.solve = solve
    solver.joint_limits = limits

    def detach():
        solver._project_contacts = original
        solver.solve = original_solve
        solver.joint_limits = []

    return detach


# ---------------------------------------------------------------------------
# Bundles: one network per pair, found by body names


MANIFEST_NAME = "joint_limits.json"


def save_bundle(directory, networks, units_per_mm, source_package=None):
    """Write `<a>__<b>.npz` per pair plus a manifest. `networks` maps (name_a, name_b) -> LimitNetwork."""
    os.makedirs(directory, exist_ok=True)
    manifest = {"units_per_mm": units_per_mm, "source_package": source_package, "pairs": []}
    for (name_a, name_b), network in networks.items():
        filename = f"{_safe(name_a)}__{_safe(name_b)}.npz"
        network.save(os.path.join(directory, filename))
        manifest["pairs"].append({"a": name_a, "b": name_b, "file": filename, "meta": network.meta})
    with open(os.path.join(directory, MANIFEST_NAME), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return manifest


def load_bundle(directory):
    """Return (manifest, {(name_a, name_b): LimitNetwork})."""
    with open(os.path.join(directory, MANIFEST_NAME), "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    networks = {}
    for entry in manifest["pairs"]:
        networks[(entry["a"], entry["b"])] = LimitNetwork.load(os.path.join(directory, entry["file"]))
    return manifest, networks


def _safe(name):
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)
