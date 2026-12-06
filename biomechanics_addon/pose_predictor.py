"""Pose predictor: muscle activations -> equilibrium pose of every chain body (bpy-free).

With gravity off and the base fixed, the pose the chain settles into is a static
function of the activation vector. A small network learns that function from
headless solver runs (`tools/train_pose_predictor.py`) so the interactive loop can
show the bones at display rate while the exact solver converges behind it, started
from the predicted pose.

Outputs are expressed relative to the neutral (package) pose: for each free body a
translation in millimetres and a rotation vector in degrees, both in world axes.
Inference is NumPy only, so Blender can run it without extra packages.
"""

import json

import numpy as np

from .joint_limits import quats_to_matrices, rotation_vectors_to_matrices


def matrices_to_quaternions(matrices):
    """(N, 3, 3) rotation matrices to (N, 4) unit quaternions (w, x, y, z), w >= 0."""
    m = np.asarray(matrices, dtype=np.float64)
    n = len(m)
    q = np.empty((n, 4))
    trace = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    for i in range(n):
        t = trace[i]
        r = m[i]
        if t > 0.0:
            s = np.sqrt(t + 1.0) * 2.0
            q[i] = [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
            q[i] = [(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s]
        elif r[1, 1] > r[2, 2]:
            s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
            q[i] = [(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s]
        else:
            s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
            q[i] = [(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s]
        if q[i, 0] < 0.0:
            q[i] = -q[i]
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def pose_targets(positions, quaternions, neutral_positions, neutral_quaternions, units_per_mm):
    """Encode poses as (N, 6): translation mm and world rotation vector deg relative to neutral."""
    delta_mm = (np.asarray(positions) - np.asarray(neutral_positions)) / units_per_mm
    r = quats_to_matrices(quaternions)
    r0 = quats_to_matrices(neutral_quaternions)
    rel = np.einsum("nij,nkj->nik", r, r0)  # R R0^T: world-frame rotation from neutral
    angle = np.arccos(np.clip((rel[:, 0, 0] + rel[:, 1, 1] + rel[:, 2, 2] - 1.0) / 2.0, -1.0, 1.0))
    axis = np.stack([rel[:, 2, 1] - rel[:, 1, 2], rel[:, 0, 2] - rel[:, 2, 0], rel[:, 1, 0] - rel[:, 0, 1]], axis=1)
    norm = np.linalg.norm(axis, axis=1)
    small = norm < 1e-12
    axis = np.where(small[:, None], 0.0, axis / np.where(small, 1.0, norm)[:, None])
    rotation_deg = np.degrees(angle)[:, None] * axis
    return np.concatenate([delta_mm, rotation_deg], axis=1)


def targets_to_pose(targets, neutral_positions, neutral_quaternions, units_per_mm):
    """Inverse of pose_targets: (N, 6) -> (positions, quaternions)."""
    targets = np.asarray(targets, dtype=np.float64).reshape(-1, 6)
    positions = np.asarray(neutral_positions) + targets[:, :3] * units_per_mm
    rel = rotation_vectors_to_matrices(np.radians(targets[:, 3:]))
    r0 = quats_to_matrices(neutral_quaternions)
    r = np.einsum("nij,njk->nik", rel, r0)
    return positions, matrices_to_quaternions(r)


class PosePredictor:
    """Tanh MLP from activations to the stacked (free bodies x 6) pose targets."""

    def __init__(self, weights, biases, in_scale, out_mean, out_std, free_indices, neutral_positions, neutral_quaternions, units_per_mm, meta=None, linear=None):
        self.weights = [np.asarray(w, dtype=np.float64) for w in weights]
        self.biases = [np.asarray(b, dtype=np.float64) for b in biases]
        # Physics-shaped: a settled pose is a torque balance per joint, linear for small
        # motion, so targets = activations @ linear (superposition of single-muscle effects)
        # plus a learned residual for where ligaments go taut and bones touch.
        self.linear = None if linear is None else np.asarray(linear, dtype=np.float64)
        self.in_scale = np.asarray(in_scale, dtype=np.float64)
        self.out_mean = np.asarray(out_mean, dtype=np.float64)
        self.out_std = np.asarray(out_std, dtype=np.float64)
        self.free_indices = np.asarray(free_indices, dtype=np.int64)
        self.neutral_positions = np.asarray(neutral_positions, dtype=np.float64)
        self.neutral_quaternions = np.asarray(neutral_quaternions, dtype=np.float64)
        self.units_per_mm = float(units_per_mm)
        self.meta = dict(meta or {})

    def targets(self, activations):
        activations = np.asarray(activations, dtype=np.float64).reshape(1, -1)
        x = activations / self.in_scale
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            x = np.tanh(x @ w + b)
        out = (x @ self.weights[-1] + self.biases[-1])[0] * self.out_std + self.out_mean
        if self.linear is not None:
            out = out + (activations @ self.linear)[0]
        return out.reshape(len(self.free_indices), 6)

    def predict(self, activations):
        """Return (positions, quaternions) for every body; fixed bodies keep the neutral pose."""
        positions = self.neutral_positions.copy()
        quaternions = self.neutral_quaternions.copy()
        free = self.free_indices
        p, q = targets_to_pose(self.targets(activations), self.neutral_positions[free], self.neutral_quaternions[free], self.units_per_mm)
        positions[free] = p
        quaternions[free] = q
        return positions, quaternions

    def apply(self, solver, activations):
        """Write the predicted pose into a ChainSolver's bodies (a warm start for its solve)."""
        positions, quaternions = self.predict(activations)
        for body, p, q in zip(solver.bodies, positions, quaternions):
            if body.fixed:
                continue
            body.position[:] = p
            body.quaternion[:] = q

    def to_dict(self):
        data = {
            "in_scale": self.in_scale,
            "out_mean": self.out_mean,
            "out_std": self.out_std,
            "free_indices": self.free_indices,
            "neutral_positions": self.neutral_positions,
            "neutral_quaternions": self.neutral_quaternions,
            "units_per_mm": np.array(self.units_per_mm),
            "meta": np.array(json.dumps(self.meta)),
        }
        if self.linear is not None:
            data["linear"] = self.linear
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            data[f"W{i}"] = w
            data[f"b{i}"] = b
        return data

    @classmethod
    def from_dict(cls, data):
        weights, biases, i = [], [], 0
        while f"W{i}" in data:
            weights.append(data[f"W{i}"])
            biases.append(data[f"b{i}"])
            i += 1
        meta = json.loads(str(data["meta"])) if "meta" in data else {}
        return cls(
            weights, biases, data["in_scale"], data["out_mean"], data["out_std"], data["free_indices"],
            data["neutral_positions"], data["neutral_quaternions"], float(data["units_per_mm"]), meta,
            linear=data["linear"] if "linear" in data else None,
        )

    def save(self, path):
        np.savez(path, **self.to_dict())

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls.from_dict({key: data[key] for key in data.files})
