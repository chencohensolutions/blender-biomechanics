"""Chair back support: one continuous backrest surface that brings the spine to a target pose while sitting.

    .venv/bin/python tools/ct/supine_supports/chair.py RIG_EXPORT.npz CT_TRUNK.npz "POSE" OUT_DIR
        [--recline 25] [--seat-tilt 8] [--weight 75] [--max-kpa 10] [--scales 1]

Same mechanics as the lying mould (mould.py), re-posed for sitting:
  - The trunk leans back by --recline degrees from upright, so in the body's own axes gravity points
    down the spine and a little into the backrest: g = G (0, sin a, -cos a)   (y = posterior, z = up the spine).
  - The legs are bent to sit: thighs level, shanks hanging straight down, feet flat on the floor
    (hip flexed 90 - recline, knee 90). The bent hips pull the pelvis backwards (about 10 N m per
    hip at this angle, Riener & Edrich 1999), which is what flattens the low back in a plain chair;
    it is part of the load the backrest has to answer.
  - Contacts: the back skin from the seat up to the shoulders, neck and back of the head (the printed
    backrest, pushing straight forward out of its board), the sitting bones and the underside of the
    thighs (the seat, tilted back by --seat-tilt, with friction up to 0.5), the soles (floor).
  - The scan stays the zero point for the joints: each joint's turn from the scan to the target,
    times its passive stiffness, is the moment the supports must make together with the weight.
Output: OUT_DIR/mould.npz in mould.py's format (so continuous_surface.py turns the backrest into one
smooth surface + STL), OUT_DIR/chair.json (loads, check results, geometry) and the settled pose.
"""

import json
import os
import sys

import numpy as np
from scipy.optimize import lsq_linear

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import body_model  # noqa: E402
from body_model import G, Body  # noqa: E402
from forward_check import Forward  # noqa: E402
from mould import CELL, ring, skin_points  # noqa: E402
from solve_supports import UP, Problem, Spot, apply  # noqa: E402

MU = 0.5
SEAT_MODULUS, SEAT_THICK = 100e3, 0.04  # an ordinary firm seat cushion


def rot_x(deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def about(point, R):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = point - R @ point
    return T


def main(argv):
    rig_path, ct_path, pose, out_dir = argv[:4]
    opt = lambda k, d: type(d)(argv[argv.index(k) + 1]) if k in argv else d
    recline, tilt, weight = opt("--recline", 25.0), opt("--seat-tilt", 8.0), opt("--weight", 75.0)
    lattice, max_squash, base = 0.015, 0.006, 0.005
    cap_back = opt("--max-kpa", 10.0) * 1000
    scales = [float(v) for v in opt("--scales", "1").split(",")]
    os.makedirs(out_dir, exist_ok=True)
    # bent legs: passive moments saturate, so use the secant stiffness at the sitting angles
    body_model.STIFF["hip"] = (0.15, 0.15, 0.30, 0.20)  # ~10 N m at 65 deg of flexion
    body_model.STIFF["knee"] = (0.03, 0.03, 1.5, 0.30)  # ~3 N m at 90 deg
    rig, ct = np.load(rig_path), np.load(ct_path)
    body = Body(rig, ct, weight)
    prob = Problem(body, ct, pose, lateral=False, reg=opt("--reg", 0.02))
    a = np.radians(recline)
    up = np.array([0.0, -np.sin(a), np.cos(a)])  # world up, in the body's axes
    back = np.array([0.0, np.cos(a), np.sin(a)])  # world backwards (towards the backrest)
    prob.gvec = -G * up
    # --- sit: thighs level, shanks down -------------------------------------------------------
    for side in ("left", "right"):
        i_th, i_sh, i_ft = (body.seg_index[f"{k}_{side}"] for k in ("thigh", "shank", "foot"))
        hip = prob.p_target[i_th]
        T1 = about(hip, rot_x(-(90.0 - recline)))
        knee = apply(T1, prob.p_target[i_sh][None])[0]
        T2 = about(knee, rot_x(90.0)) @ T1
        for seg, T in ((i_th, T1), (i_sh, T2), (i_ft, T2)):
            for bone in body.tree[seg][3]:
                prob.target[bone] = T @ prob.target[bone]
    prob.update_joints()
    # --- contacts -----------------------------------------------------------------------------
    hip_z = min(body.joint[body.seg_index["thigh_left"]][2], body.joint[body.seg_index["thigh_right"]][2])
    cand = []  # bone, point (scan frame), area, piece, normal, cap (Pa)
    for bone, p, area, piece in skin_points(body, prob):
        if piece in ("back_upper", "back_lower", "pelvis", "head"):
            if piece == "pelvis" and p[2] < hip_z + 0.02:
                continue  # below the hip joints the skin belongs to the seat, not the backrest
            cand.append((bone, p, area, "strip", UP, cap_back))
        elif piece.startswith("thigh"):
            cand.append((bone, p, area, "seat", None, 20e3))
    # sitting bones and soles: the lowest bone points in the sitting pose, plus soft tissue
    for bones, tissue, piece, cap, reach in (("hip_left", 0.03, "seat", 60e3, 0.012), ("hip_right", 0.03, "seat", 60e3, 0.012),
                                             ("foot_left", 0.01, "floor", 200e3, 0.01), ("foot_right", 0.01, "floor", 200e3, 0.01)):
        v = body.world[bones]
        w = apply(prob.target[bones], v)
        hgt = w @ up
        low = np.nonzero(hgt < hgt.min() + reach)[0]
        low = low[:: max(1, len(low) // 12)]
        Rinv = np.linalg.inv(prob.target[bones])[:3, :3]
        for k in low:
            p = v[k] - Rinv @ up * tissue
            cand.append((bones, p, 0.012 / len(low) if piece == "seat" else 0.008 / len(low), piece, None, cap))
    seat_n = np.cos(np.radians(tilt)) * up + np.sin(np.radians(tilt)) * back
    spots, pieces, caps, kinds = [], [], [], []
    for bone, p, area, piece, nrm, cap in cand:
        n = UP if piece == "strip" else seat_n if piece == "seat" else up
        spots.append(Spot(piece, bone, p, n, area, "mould")); pieces.append(piece); caps.append(cap * area); kinds.append("normal")
        if piece != "strip":  # friction that stops the body sliding forward off the seat / floor
            spots.append(Spot(piece, bone, p, back, area, "mould")); pieces.append(piece); caps.append(MU * cap * area); kinds.append("friction")
    prob.spots = spots
    pieces, caps, kinds = np.array(pieces), np.array(caps), np.array(kinds)
    A, y, w, tags = prob.system()
    reg = np.sqrt(prob.reg) / (weight * G) * np.eye(len(spots))
    f = lsq_linear(np.vstack([A * w[:, None], reg]), np.concatenate([y * w, np.zeros(len(spots))]), bounds=(0.0, caps), method="bvls", max_iter=5000).x
    res = (A @ f - y) * w
    mx, rms = prob.angle_error_deg(res, tags)
    on_back = pieces == "strip"
    normal = kinds == "normal"
    load = {p: float(f[(pieces == p) & normal].sum()) for p in ("strip", "seat", "floor")}
    fric = float(f[~normal].sum())
    print(f"{pose}, recline {recline:.0f} deg, seat tilt {tilt:.0f} deg: {on_back.sum()} backrest points")
    print("inverse: pose error max %.2f deg rms %.2f deg | backrest %.0f N, seat %.0f N, floor %.0f N, friction %.0f N (%.2f of seat+floor), body %.0f N" % (
        mx, rms, load["strip"], load["seat"], load["floor"], fric, fric / max(load["seat"] + load["floor"], 1), body.load_mass * G))
    # --- backrest geometry (board behind the back, heights towards the body) ---------------------
    areas = np.array([s.area for s in spots])
    tgt = np.array([apply(prob.target[s.bone], s.point) for s in spots])
    pressure = f / areas
    E = max(pressure[on_back].max(), 1.0) * lattice / max_squash
    squash = np.where(on_back, pressure * lattice / E, pressure * SEAT_THICK / SEAT_MODULUS)
    board_y = float((tgt[on_back, 1] - squash[on_back]).max() + base + lattice)
    height = board_y - tgt[:, 1] + squash  # only meaningful for the backrest points
    k_point = np.where(on_back, E * areas / lattice, SEAT_MODULUS * areas / SEAT_THICK)
    k_point = np.where(normal, k_point, 3.0 * SEAT_MODULUS * areas / SEAT_THICK)  # friction: stiff stick
    squash = np.where(normal, squash, f / k_point)
    # --- forward check ------------------------------------------------------------------------------
    fw = Forward(body, prob, {"lift_mm": 0.0, "supports": []})
    # fw keeps its head cradle: the headrest has raised sides that just touch the head (without
    # them the soft upper neck lets the head roll or tip sideways)
    fw.bed_k = np.zeros(len(fw.bed_k))  # there is no bed
    for nrm_key in ("back", "seat", "floor", "fric"):
        sel = {"back": on_back, "seat": (pieces == "seat") & normal, "floor": (pieces == "floor") & normal, "fric": ~normal}[nrm_key]
        if not sel.any():
            continue
        idx = np.nonzero(sel)[0]
        segs = np.array([fw.bone_seg[spots[i].bone] for i in idx])
        locs = np.array([apply(np.linalg.inv(fw.seg_t[fw.bone_seg[spots[i].bone]]) @ fw.bone_t[spots[i].bone], spots[i].point[None])[0] for i in idx])
        fw.supports.append((segs, locs, spots[idx[0]].normal, k_point[idx], squash[idx], tgt[idx], nrm_key))
    # Sitting up, the relaxed trunk is top-heavy sideways (the weight now runs down the spine), so
    # without grip it folds to one side. The loaded backrest grips the skin: a sideways stick spring
    # at every loaded backrest point (half its normal stiffness), which the cupped shape adds to.
    idx = np.nonzero(on_back & (f > 1e-3))[0]
    segs = np.array([fw.bone_seg[spots[i].bone] for i in idx])
    locs = np.array([apply(np.linalg.inv(fw.seg_t[fw.bone_seg[spots[i].bone]]) @ fw.bone_t[spots[i].bone], spots[i].point[None])[0] for i in idx])
    for sx in (1.0, -1.0):
        fw.supports.append((segs, locs, np.array([sx, 0.0, 0.0]), 0.5 * k_point[idx], np.zeros(len(idx)), tgt[idx], "grip" + ("+" if sx > 0 else "-")))
    # Sitting upright the head is balanced by neck muscle tone even at rest; a purely passive neck
    # (as soft as the published values) cannot carry it. So the neck is held at the target here and
    # the headrest is only a rest; the check is about the trunk, T1 down to the pelvis.
    held = {body.seg_index[s] for s in ("C7", "C6", "C5", "C4", "C3", "C2", "C1", "head")}
    fw.free = [(i, a) for i, a in fw.free if i == "root" or i not in held]
    checks, mats = {}, {}
    for scale in scales:
        fw.scale = scale
        r = fw.settle()
        rep, T = fw.report(r.x)
        checks[str(scale)] = rep
        m = fw.bone_matrices(T)
        mats[str(scale)] = np.array([m.get(n, np.full((4, 4), np.nan)) for n in body.names])
        print(f"check x{scale}: vertebra err mean {rep['vertebra_err_mean_mm']} max {rep['vertebra_err_max_mm']} mm, joint err max {rep['joint_err_max_deg']} "
              f"rms {rep['joint_err_rms_deg']} deg, worst {rep['spine_worst'][:3]}, contacts {rep['cushion_forces_N']}")
    keep = normal
    np.savez(os.path.join(out_dir, "mould.npz"), names=np.array(body.names), points=tgt[keep], force=f[keep], height=height[keep],
             pieces=pieces[keep], target=np.array([prob.target[n] for n in body.names]), **{f"mats_{k}": v for k, v in mats.items()})
    info = {"pose": pose, "recline_deg": recline, "seat_tilt_deg": tilt, "weight_kg": weight, "board_y_m": board_y,
            "lattice_mm": lattice * 1000, "lattice_modulus_kPa": round(E / 1000, 1), "pose_error_max_deg": round(mx, 2),
            "pose_error_rms_deg": round(rms, 2), "load_N": {k: round(v, 1) for k, v in load.items()}, "friction_N": round(fric, 1),
            "backrest_height_mm": [round(float(height[on_back].min() * 1000), 1), round(float(height[on_back].max() * 1000), 1)],
            "up": up.tolist(), "seat_normal": seat_n.tolist(), "check": checks,
            "seat_point": tgt[(pieces == "seat") & normal].mean(axis=0).tolist(), "floor_point": tgt[(pieces == "floor") & normal].mean(axis=0).tolist()}
    json.dump(info, open(os.path.join(out_dir, "chair.json"), "w"), indent=1, default=float)
    print("backrest height over its board %.0f-%.0f mm, lattice %.1f kPa" % (*info["backrest_height_mm"], E / 1000))


if __name__ == "__main__":
    main(sys.argv[1:])
