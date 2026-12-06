"""Balance measures for a solved pose, and the pelvic tilt that balances it.

    .venv/bin/python tools/ct/atlas_neutral/balance_pose.py S POSE.npz [--tilt-deg X] [--out TILTED.npz]

POSE.npz is a solve result (start, end, names, centers; end in world, mm scale = package units).
Prints:
  - SVA: horizontal (anterior) offset of the C7 body centre from the posterior-superior corner of
    S1 (approximated by the sacrum centre), in mm; normal standing 0 to +40 mm.
  - head over hips: skull centre vs the hip joint axis midpoint, anterior offset in mm.
  - whole-body centre of mass vs the hip axis and vs the ankles, using de Leva segment masses
    placed at the bones (trunk mass spread over the vertebrae and ribs by level; organs sit in
    front of the spine, so the trunk gets a 60 mm anterior offset).
With --tilt-deg the whole body above the hips is rotated about the hip axis by that angle
(positive = backward lean) and the measures are printed again; --out writes the tilted pose.
"""

import sys

import numpy as np

sys.path.insert(0, "tools")
from _addon_import import load_addon_module  # noqa: E402

cs = load_addon_module("chain_solver")

# de Leva (1996) segment masses, fraction of body mass, assigned to bones
SEGMENTS = {
    "head": (0.0694, ("skull",)),
    "trunk": (0.4346, ()),  # spread below
    "upper_arm": (0.0271, ("humerus_left", "humerus_right")),
    "forearm": (0.0162, ("radius_left", "radius_right", "ulna_left", "ulna_right")),
    "hand": (0.0061, ("hand_left", "hand_right")),
    "thigh": (0.1416, ("femur_left", "femur_right")),
    "shank": (0.0433, ("tibia_left", "tibia_right", "fibula_left", "fibula_right")),
    "foot": (0.0137, ("foot_left", "foot_right")),
}
TRUNK_ANTERIOR_OFFSET_MM = 60.0


def pose_matrix(row):
    m = np.eye(4)
    m[:3, :3] = cs.quat_to_matrix(row[3:])
    m[:3, 3] = row[:3]
    return m


def measures(names, end, mmu, anterior):
    pos = {n: row[:3] for n, row in zip(names, end)}
    hip = 0.5 * (pos["hip_left"] + pos["hip_right"])
    c7 = pos["vertebrae_C7"]
    s1 = pos["sacrum"]
    sva = float((c7 - s1) @ anterior) * mmu
    head = float((pos["skull"] - hip) @ anterior) * mmu if "skull" in pos else float("nan")
    # centre of mass
    total = 0.0
    com = np.zeros(3)
    trunk_bones = [n for n in names if n.startswith("vertebrae_") or n.startswith("rib_") or n in ("sternum", "sacrum", "hip_left", "hip_right")]
    for key, (fraction, bones) in SEGMENTS.items():
        if key == "trunk":
            share = fraction / len(trunk_bones)
            for n in trunk_bones:
                com += share * (pos[n] + anterior * TRUNK_ANTERIOR_OFFSET_MM / mmu)
                total += share
            continue
        present = [n for n in bones if n in pos]
        if not present:
            continue
        for n in present:
            com += fraction / len(present) * pos[n]
            total += fraction / len(present)
    com /= total
    ankle = 0.5 * (pos.get("foot_left", hip) + pos.get("foot_right", hip))
    return {
        "sva_mm": sva,
        "head_vs_hips_mm": head,
        "com_vs_hips_mm": float((com - hip) @ anterior) * mmu,
        "com_vs_ankles_mm": float((com - ankle) @ anterior) * mmu,
        "hip": hip,
        "com": com,
    }


def main(argv):
    S, pose_path = argv[0], argv[1]
    tilt = float(argv[argv.index("--tilt-deg") + 1]) if "--tilt-deg" in argv else None
    out = argv[argv.index("--out") + 1] if "--out" in argv else None
    data = np.load(pose_path)
    names = [str(n) for n in data["names"]]
    end = data["end"].copy()
    mmu = 1000.0  # package units are metres
    pos = {n: row[:3] for n, row in zip(names, end)}
    # anterior = from the sacrum toward the sternum, horizontal
    anterior = pos["sternum"] - pos["sacrum"]
    anterior[2] = 0.0
    anterior /= np.linalg.norm(anterior)
    m = measures(names, end, mmu, anterior)
    print(f"SVA {m['sva_mm']:+.0f} mm (normal 0..+40) | head vs hip axis {m['head_vs_hips_mm']:+.0f} mm | COM vs hips {m['com_vs_hips_mm']:+.0f} mm | COM vs ankles {m['com_vs_ankles_mm']:+.0f} mm")
    if tilt is None:
        return
    # rotate everything above the hips about the hip axis (left-right line through the hip joints)
    axis = pos["hip_right"] - pos["hip_left"]
    axis /= np.linalg.norm(axis)
    angle = np.radians(tilt)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
    centre = m["hip"]
    legs = {"femur_left", "femur_right", "tibia_left", "tibia_right", "fibula_left", "fibula_right", "patella_left", "patella_right", "foot_left", "foot_right"}
    for i, n in enumerate(names):
        if n in legs:
            continue
        p = end[i, :3]
        end[i, :3] = R @ (p - centre) + centre
        end[i, 3:] = cs.matrix_to_quat(R @ cs.quat_to_matrix(end[i, 3:]))
    m2 = measures(names, end, mmu, anterior)
    print(f"after {tilt:+.1f} deg about the hip axis: SVA {m2['sva_mm']:+.0f} mm | head vs hips {m2['head_vs_hips_mm']:+.0f} mm | COM vs hips {m2['com_vs_hips_mm']:+.0f} mm | COM vs ankles {m2['com_vs_ankles_mm']:+.0f} mm")
    if out:
        np.savez(out, start=data["start"], end=end, names=data["names"], centers=data["centers"])
        print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1:])
