"""Put the lumbar lordosis apex on a chosen vertebra, geometrically.

    CT_PACKAGE=... .venv/bin/python tools/ct/atlas_neutral/apex_curve.py BASE.npz OUT.npz [--apex L3 | --apex T7] [--max-deg 5] [--margin-mm 2]

With a thoracic apex (T1..T12) the twelve thoracic joints (L1/T12 ... T2/T1) are adjusted instead and
the measure is the posterior offset of the thoracic vertebra centres from the T1 -> T12 line.

BASE.npz is a target set (per held body a 4x4 world delta on the scan pose, pre-P), e.g. the output
of reshape_curve.py. The five lumbar joint angles (L5/S1 ... L1/L2) are adjusted, with their sum kept
(same total lordosis), so that the anterior offsets of the lumbar vertebra centres from the T12 -> S1
line peak at the chosen vertebra: the offsets of its two neighbours are made equal, and the next pair
too, so the curve is symmetric about the apex. Everything above a joint rotates about the joint
midpoint, as in reshape_curve.py. Prints the offsets before and after.
"""

import os
import sys

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, "tools")
from _addon_import import load_addon_module  # noqa: E402

cp = load_addon_module("chain_package")
cs = load_addon_module("chain_solver")

LUMBAR = ["vertebrae_L5", "vertebrae_L4", "vertebrae_L3", "vertebrae_L2", "vertebrae_L1"]
THORACIC = [f"vertebrae_T{i}" for i in range(12, 0, -1)]
CHAIN = ["sacrum"] + LUMBAR + THORACIC
ABOVE_EXTRA = [f"vertebrae_C{i}" for i in range(1, 8)] + ["skull"]


def rot_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def main(argv):
    base_path, out_path = argv[0], argv[1]
    apex = argv[argv.index("--apex") + 1] if "--apex" in argv else "L3"
    max_deg = float(argv[argv.index("--max-deg") + 1]) if "--max-deg" in argv else 5.0
    margin = float(argv[argv.index("--margin-mm") + 1]) if "--margin-mm" in argv else 2.0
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
    world0 = {n: targets[n] @ scan[n] if n in targets else scan[n] for n in CHAIN + ABOVE_EXTRA + ["sternum"] if n in scan}
    thoracic = apex.startswith("T")
    if thoracic:
        joints = list(zip(CHAIN[5:17], CHAIN[6:18]))  # (L1,T12) ... (T2,T1)
        first = 6
    else:
        joints = list(zip(CHAIN[:5], CHAIN[1:6]))  # the five lumbar joints: (sacrum,L5) ... (L2,L1)
        first = 1

    def apply(deltas):
        moved = {n: world0[n].copy() for n in world0}
        for j, (a, b) in enumerate(joints):
            if abs(deltas[j]) < 1e-12:
                continue
            pivot = 0.5 * (moved[a][:3, 3] + moved[b][:3, 3])
            R = np.eye(4)
            R[:3, :3] = rot_x(deltas[j])
            R[:3, 3] = pivot - R[:3, :3] @ pivot
            for n in CHAIN[first + j :] + ABOVE_EXTRA + ["sternum"]:
                if n in moved:
                    moved[n] = R @ moved[n]
        return moved

    def offsets(moved):
        C = {n: moved[n][:3, 3] for n in moved}
        fwd = C["sternum"] - C["sacrum"]
        fwd[2] = 0.0
        fwd /= np.linalg.norm(fwd)
        if thoracic:
            a, b, levels, sign = C["vertebrae_T1"], C["vertebrae_T12"], THORACIC, -1.0  # posterior offset
        else:
            s1 = C["sacrum"] + moved["sacrum"][:3, 2] * 0.030  # S1 top: 30 mm up the sacrum's own axis
            a, b, levels, sign = C["vertebrae_T12"], s1, LUMBAR, 1.0  # anterior offset
        axis = b - a
        axis /= np.linalg.norm(axis)
        out = {}
        for n in levels:
            d = C[n] - a
            perp = d - (d @ axis) * axis
            out[n.replace("vertebrae_", "")] = sign * float(perp @ fwd) * 1000.0
        return out

    order = [f"T{i}" for i in range(1, 13)] if thoracic else ["L1", "L2", "L3", "L4", "L5"]
    k = order.index(apex)
    nj = len(joints)

    def residuals(x):
        deltas = np.append(x, -x.sum())  # sum of the deltas is zero: the curve's total is kept
        off = offsets(apply(deltas))
        res = []
        # the apex stands `margin` mm above both neighbours (equal on both sides)
        for nb in (k - 1, k + 1):
            if 0 <= nb < len(order):
                res.append((off[apex] - off[order[nb]] - margin) / 0.5)
        res.extend(np.degrees(deltas) / 10.0)  # small changes preferred
        if thoracic:  # keep the profile smooth: second differences of the deltas
            res.extend(np.degrees(deltas[:-2] - 2 * deltas[1:-1] + deltas[2:]) / 4.0)
        return np.array(res)

    before = offsets(world0)
    bound = np.radians(max_deg)
    fit = least_squares(residuals, np.zeros(nj - 1), bounds=(-bound, bound))
    deltas = np.append(fit.x, -fit.x.sum())
    moved = apply(deltas)
    after = offsets(moved)
    print("joint changes (deg, bottom joint first):", " ".join(f"{np.degrees(d):+.1f}" for d in deltas), "sum", f"{np.degrees(deltas.sum()):+.2f}")
    print("posterior offset from the T1-T12 line, mm:" if thoracic else "anterior offset from the T12-S1 line, mm:")
    print("  before:", " ".join(f"{n}:{before[n]:5.1f}" for n in order), "-> apex", max(before, key=before.get))
    print("  after: ", " ".join(f"{n}:{after[n]:5.1f}" for n in order), "-> apex", max(after, key=after.get))
    out = dict(T)
    for n in moved:
        if n in targets or n in CHAIN or n in ABOVE_EXTRA:
            out[n] = moved[n] @ np.linalg.inv(scan[n])
    np.savez(out_path, **out)
    print("wrote", out_path)


if __name__ == "__main__":
    main(sys.argv[1:])
