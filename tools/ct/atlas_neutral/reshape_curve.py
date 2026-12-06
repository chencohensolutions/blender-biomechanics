"""Redistribute the sagittal curve of a spine target set: kyphosis apex at T7-T8, lordosis apex at L4.

    .venv/bin/python tools/ct/atlas_neutral/reshape_curve.py BASE.npz OUT.npz [--kyph-apex 7.5] [--kyph-sigma 2.5]
                                                              [--lord-apex 4.0] [--lord-sigma 1.6] [--kyph-total DEG] [--lord-total DEG]

BASE.npz is a solve_targets/cage_transfer target set (per held body a 4x4 world delta on the scan
pose, pre-P). The per-level sagittal angle (rotation about the pelvis lateral axis x between
consecutive vertebrae) is measured on the target chain, the thoracic (T1-T12) and lumbar
(L1-S1) totals are kept (or set with --kyph-total/--lord-total), and the angles are
redistributed as bell curves centred on the apices. Each correction is applied by rotating
everything above that joint about x through the joint midpoint, so the chain stays connected.
Cervical levels and the legs are unchanged; the skull rides with C1.
"""

import os
import sys

import numpy as np

sys.path.insert(0, "tools")
from _addon_import import load_addon_module  # noqa: E402

cp = load_addon_module("chain_package")
cs = load_addon_module("chain_solver")

LEVELS = [f"vertebrae_T{i}" for i in range(1, 13)] + [f"vertebrae_L{i}" for i in range(1, 6)]
CHAIN = ["sacrum"] + LEVELS[::-1]  # bottom-up: sacrum, L5 ... L1, T12 ... T1
ABOVE = {}  # level -> bodies above it (inclusive)


def rot_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def sagittal_angle(R):
    """Rotation about x contained in R (swing-twist, radians)."""
    return float(np.arctan2(R[2, 1] - R[1, 2], R[1, 1] + R[2, 2]))


def main(argv):
    base_path, out_path = argv[0], argv[1]
    opt = lambda key, default: float(argv[argv.index(key) + 1]) if key in argv else default  # noqa: E731
    kyph_apex, kyph_sigma = opt("--kyph-apex", 7.5), opt("--kyph-sigma", 2.5)
    lord_apex, lord_sigma = opt("--lord-apex", 4.0), opt("--lord-sigma", 1.6)
    meta, arr = cp.load_package(os.environ.get("CT_PACKAGE", "biomechanics_cache/ct_chain_package_fullbody_6"))
    names = meta["bodies"]
    scan = {}
    for i, n in enumerate(names):
        m = np.eye(4)
        m[:3, :3] = cs.quat_to_matrix(arr["body_quaternion"][i])
        m[:3, 3] = arr["body_position"][i]
        scan[n] = m
    T = dict(np.load(base_path))
    targets = {k: v for k, v in T.items() if k != "P"}
    world = {n: targets[n] @ scan[n] if n in targets else scan[n] for n in CHAIN + ["skull"] + [f"vertebrae_C{i}" for i in range(1, 8)]}
    # current per-joint sagittal angles, bottom-up (joint j = between CHAIN[j-1] and CHAIN[j])
    joints = list(zip(CHAIN[:-1], CHAIN[1:]))
    angles = np.array([sagittal_angle(np.linalg.inv(world[a])[:3, :3] @ world[b][:3, :3]) for a, b in joints])
    labels = [b.replace("vertebrae_", "") for _a, b in joints]
    lumbar = [i for i, (_a, b) in enumerate(joints) if "L" in b]  # L5/S1 ... L1/L2
    thoracic = [i for i, (_a, b) in enumerate(joints) if "T" in b]  # T12/L1 ... T1/T2
    lord_total = opt("--lord-total", np.degrees(angles[lumbar].sum()))
    kyph_total = opt("--kyph-total", np.degrees(angles[thoracic].sum()))
    print("current per-joint sagittal angles (deg, + = extension/lordosis):")
    print("  " + "  ".join(f"{l}:{np.degrees(a):+.1f}" for l, a in zip(labels, angles)))
    print(f"  lumbar total {np.degrees(angles[lumbar].sum()):+.1f}, thoracic total {np.degrees(angles[thoracic].sum()):+.1f}")
    # target distribution: bell curves over joint index positions (lumbar joints: L5/S1 = 5.5 ... L1/L2 = 1.5; thoracic: T12/L1 = 12.5 ... T1/T2 = 1.5)
    new = angles.copy()
    lumbar_pos = np.array([5.5, 4.5, 3.5, 2.5, 1.5])[: len(lumbar)]
    w = np.exp(-0.5 * ((lumbar_pos - lord_apex) / lord_sigma) ** 2)
    new[lumbar] = np.radians(lord_total) * w / w.sum()
    thoracic_pos = np.array([12.5, 11.5, 10.5, 9.5, 8.5, 7.5, 6.5, 5.5, 4.5, 3.5, 2.5, 1.5])[: len(thoracic)]
    w = np.exp(-0.5 * ((thoracic_pos - kyph_apex) / kyph_sigma) ** 2)
    new[thoracic] = np.radians(kyph_total) * w / w.sum()
    # --kyph-shift DEG moves kyphosis down the thorax without changing the total: the upper four
    # joints (T1/T2 .. T4/T5) each lose a quarter of it, the four around the apex (T7/T8 .. T10/T11) gain it.
    shift = np.radians(opt("--kyph-shift", 0.0))
    if shift:
        for i, pos in zip(thoracic, thoracic_pos):
            if pos <= 4.5:
                new[i] -= shift / 4.0
            elif 7.5 <= pos <= 10.5:
                new[i] += shift / 4.0
    print("new per-joint sagittal angles:")
    print("  " + "  ".join(f"{l}:{np.degrees(a):+.1f}" for l, a in zip(labels, new)))
    # apply corrections bottom-up: rotate everything above joint j about x through the joint midpoint
    moved = {n: world[n].copy() for n in world}
    for j, (a, b) in enumerate(joints):
        delta = new[j] - angles[j]
        if abs(delta) < 1e-9:
            continue
        pivot = 0.5 * (moved[a][:3, 3] + moved[b][:3, 3])
        R = np.eye(4)
        R[:3, :3] = rot_x(delta)
        R[:3, 3] = pivot - R[:3, :3] @ pivot
        above = CHAIN[j + 1 :] + [f"vertebrae_C{i}" for i in range(1, 8)] + ["skull"]
        for n in above:
            if n in moved:
                moved[n] = R @ moved[n]
    out = dict(T)
    for n in moved:
        if n in targets or n in LEVELS:
            out[n] = moved[n] @ np.linalg.inv(scan[n])
    check = np.array([sagittal_angle(np.linalg.inv(moved[a])[:3, :3] @ moved[b][:3, :3]) for a, b in joints])
    print(f"check: lumbar {np.degrees(check[lumbar].sum()):+.1f}, thoracic {np.degrees(check[thoracic].sum()):+.1f}, apex joints: "
          f"kyphosis {labels[thoracic[int(np.argmax(check[thoracic]))]]} lordosis {labels[lumbar[int(np.argmin(check[lumbar]))]]}")
    np.savez(out_path, **out)
    print("wrote", out_path)


if __name__ == "__main__":
    main(sys.argv[1:])
