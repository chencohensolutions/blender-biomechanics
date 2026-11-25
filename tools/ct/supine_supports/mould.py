"""Shaped (3D-printed) supports: a mould of the back in the target pose, with the load spread over it.

    .venv/bin/python tools/ct/supine_supports/mould.py RIG_EXPORT.npz CT_TRUNK.npz "POSE" OUT_DIR
        [--weight 75] [--lattice-mm 15] [--max-squash-mm 6] [--scales 0.5,1,2] [--base-mm 5]

Instead of a few flat blocks, every bit of back skin is a candidate contact (CT back skin on a
10 mm grid, the back of the head, the neck, thighs, calves and heels modelled from the bones).
The same joint-moment equations as solve_supports.py are solved for the force each bit of skin
must get; the regularisation spreads the load (smallest total squared force), which is what a
surface fitted to the body does.

The support is a rigid printed shell whose top follows the skin of the target pose, covered with
a soft printed layer (lattice, `--lattice-mm` thick, one stiffness everywhere). Where the body must
press harder, the shell stands proud by the extra squash. The lattice stiffness is chosen so the
most loaded spot squashes `--max-squash-mm`.

Writes OUT_DIR/mould.json (pieces, loads, stiffness, check results), OUT_DIR/mould.npz (points,
forces, heights; settled matrices for Blender) and OUT_DIR/stl/<piece>.stl (millimetres, scene
axes: x = left, y = up from the bed, z = towards the head; each piece's bottom is the bed).
"""

import json
import os
import sys

import numpy as np
from scipy.interpolate import griddata
from scipy.spatial import cKDTree

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from body_model import ARMS, G, Body  # noqa: E402
from forward_check import Forward  # noqa: E402
from solve_supports import BED_Y, OCCIPUT_MM, UP, Problem, Spot, apply  # noqa: E402

CELL = 0.010  # m, contact grid
TRUNK_HALF_WIDTH = 0.15


def ring(p, dxs, radius):
    """Points across a round limb: the posterior line p, and either side dropping off a circle."""
    out = []
    for dx in dxs:
        q = p.copy()
        q[0] += dx
        q[1] -= radius - np.sqrt(max(radius * radius - dx * dx, 0.0))
        out.append(q)
    return out


def skin_points(body, prob):
    """(bone, point, area, piece) for every contact candidate, in the scan frame."""
    pts = []
    # trunk: CT back skin, thinned to the contact grid
    skin, owner = prob.skin, prob.skin_owner
    key = np.round(skin[:, [0, 2]] / CELL).astype(int)
    _, first = np.unique(key, axis=0, return_index=True)
    for i in first:
        if owner[i] in ARMS or abs(skin[i, 0]) > TRUNK_HALF_WIDTH:
            continue  # beyond 15 cm the CT's field of view cuts the flanks: that edge is not skin
        z = skin[i, 2]
        piece = "back_upper" if z > 0.12 else "back_lower" if z > -0.15 else "pelvis"
        pts.append((owner[i], skin[i], CELL * CELL, piece))
    # head: back of the skull within 30 mm of its rearmost point
    v = body.world["skull"]
    back = v[v[:, 1] > v[:, 1].max() - 0.03].copy()
    back[:, 1] += OCCIPUT_MM / 1000
    key = np.round(back[:, [0, 2]] / CELL).astype(int)
    _, first = np.unique(key, axis=0, return_index=True)
    for i in first:
        pts.append(("skull", back[i], CELL * CELL, "head"))
    # neck: behind C2..C6, round
    for lv in ("C2", "C3", "C4", "C5", "C6"):
        v = body.world["vertebrae_" + lv]
        p = v[np.argmax(v[:, 1])].copy()
        p[1] += 0.028
        for q in ring(p, np.arange(-0.04, 0.041, CELL), 0.06):
            pts.append(("vertebrae_" + lv, q, CELL * CELL * 2, "head"))
    # legs: posterior line of femur / tibia + soft tissue, round across
    trunk_low = skin[:, 2].min()
    for side in ("left", "right"):
        # thigh: the scanned femur shaft has too few vertices to trace, so follow the hip-knee axis;
        # axis to back skin is ~50 mm behind the knee and ~90 mm at the top (measured on the CT edge)
        hip = body.joint[body.seg_index[f"thigh_{side}"]]
        knee = body.joint[body.seg_index[f"shank_{side}"]]
        for z in np.arange(knee[2] + 0.01, min(hip[2], trunk_low - 0.005), CELL):
            t = (z - knee[2]) / (hip[2] - knee[2])
            p = knee + t * (hip - knee)
            p[1] += 0.050 + 0.040 * t
            for q in ring(p, np.arange(-0.06, 0.061, CELL), 0.08):
                pts.append((f"femur_{side}", q, CELL * CELL, f"thigh_{side}"))
        bone, piece, r, thick0, thick1 = f"tibia_{side}", f"calf_{side}", 0.05, 0.025, 0.065
        v = body.world[bone]
        lo, hi = v[:, 2].min(), v[:, 2].max()
        for z in np.arange(lo + 0.01, hi - 0.01, CELL):
            sel = np.abs(v[:, 2] - z) < 0.008
            if sel.sum() < 3:
                continue
            p = v[sel][np.argmax(v[sel, 1])].copy()
            p[1] += thick0 + (thick1 - thick0) * (z - lo) / (hi - lo)
            for q in ring(p, np.arange(-0.04, 0.041, CELL), r):
                pts.append((bone, q, CELL * CELL, piece))
        v = body.world[f"foot_{side}"]
        heel = v[v[:, 1] > v[:, 1].max() - 0.012].copy()
        heel[:, 1] += 0.012
        key = np.round(heel[:, [0, 2]] / CELL).astype(int)
        _, first = np.unique(key, axis=0, return_index=True)
        for i in first:
            pts.append((f"foot_{side}", heel[i], CELL * CELL, f"calf_{side}"))
    return pts


def heightfield_mesh(xz, h, cell):
    """Closed mesh: top at height h over the grid cells in xz (metres, cell centres), bottom at 0.
    Returns vertices (mm, x, up, z) and faces."""
    import trimesh

    ij = np.round(xz / cell).astype(int)
    i0, j0 = ij.min(axis=0)
    ni, nj = ij.max(axis=0) - (i0, j0) + 1
    C = np.full((ni, nj), np.nan)
    acc = np.zeros((ni, nj))
    cnt = np.zeros((ni, nj))
    for (a, b), hv in zip(ij - (i0, j0), h):
        acc[a, b] += hv
        cnt[a, b] += 1
    occ = cnt > 0
    C[occ] = acc[occ] / cnt[occ]
    # fill cells that only touch diagonally (a pinched edge is not printable / not watertight)
    changed = True
    while changed:
        changed = False
        for a in range(ni - 1):
            for b in range(nj - 1):
                q = occ[a:a + 2, b:b + 2]
                if (q[0, 0] and q[1, 1] and not q[0, 1] and not q[1, 0]) or (q[0, 1] and q[1, 0] and not q[0, 0] and not q[1, 1]):
                    ea, eb = (a, b + 1) if not q[0, 1] else (a, b)
                    occ[ea, eb] = True
                    C[ea, eb] = np.nanmean(C[max(ea - 1, 0):ea + 2, max(eb - 1, 0):eb + 2])
                    changed = True
    H = np.zeros((ni + 1, nj + 1))
    n = np.zeros((ni + 1, nj + 1))
    for a, b in zip(*np.nonzero(occ)):
        H[a:a + 2, b:b + 2] += C[a, b]
        n[a:a + 2, b:b + 2] += 1
    H = H / np.maximum(n, 1)
    verts, faces = [], []
    vid = {}

    def v(a, b, top):
        key = (a, b, top)
        if key not in vid:
            vid[key] = len(verts)
            x = (a + i0 - 0.5) * cell
            z = (b + j0 - 0.5) * cell
            verts.append((x * 1000, H[a, b] * 1000 if top else 0.0, z * 1000))
        return vid[key]

    for a in range(ni):
        for b in range(nj):
            if not occ[a, b]:
                continue
            t = [v(a, b, 1), v(a + 1, b, 1), v(a + 1, b + 1, 1), v(a, b + 1, 1)]
            d = [v(a, b, 0), v(a + 1, b, 0), v(a + 1, b + 1, 0), v(a, b + 1, 0)]
            faces += [(t[0], t[2], t[1]), (t[0], t[3], t[2]), (d[0], d[1], d[2]), (d[0], d[2], d[3])]
            for (na, nb), (p, q) in (((a - 1, b), (3, 0)), ((a + 1, b), (1, 2)), ((a, b - 1), (0, 1)), ((a, b + 1), (2, 3))):
                if 0 <= na < ni and 0 <= nb < nj and occ[na, nb]:
                    continue
                faces += [(t[p], t[q], d[q]), (t[p], d[q], d[p])]
    mesh = trimesh.Trimesh(np.array(verts), np.array(faces), process=True)
    trimesh.repair.fix_normals(mesh)
    return mesh


def main(argv):
    rig_path, ct_path, pose, out_dir = argv[:4]
    opt = lambda k, d: type(d)(argv[argv.index(k) + 1]) if k in argv else d
    weight = opt("--weight", 75.0)
    lattice = opt("--lattice-mm", 15.0) / 1000
    max_squash = opt("--max-squash-mm", 6.0) / 1000
    base = opt("--base-mm", 5.0) / 1000
    scales = [float(s) for s in opt("--scales", "0.5,1,2").split(",")]
    os.makedirs(os.path.join(out_dir, "stl"), exist_ok=True)
    rig, ct = np.load(rig_path), np.load(ct_path)
    body = Body(rig, ct, weight)
    prob = Problem(body, ct, pose, lateral=False, reg=opt("--reg", 0.02))
    cand = skin_points(body, prob)
    strip_w = opt("--strip-mm", 0.0) / 1000
    if strip_w > 0:
        # one strip under the spine, following its line seen from above (sacrum .. head); the legs
        # lie on the bed itself (their points stay as contacts, but against the bed, not the print)
        line = sorted((body.centroid[n][2], body.centroid[n][0]) for n in body.names if n.startswith("vertebrae_") or n in ("sacrum", "skull"))
        lz, lx = np.array([v[0] for v in line]), np.array([v[1] for v in line])
        kept = []
        for bone, p, area, piece in cand:
            if piece.startswith(("thigh", "calf")):
                kept.append((bone, p, area, "bed_leg"))
            elif abs(p[0] - np.interp(p[2], lz, lx)) <= strip_w / 2:
                kept.append((bone, p, area, "strip"))
        cand = kept
    prob.spots = [Spot(f"{piece} {i}", bone, p, UP, area, "mould") for i, (bone, p, area, piece) in enumerate(cand)]
    pieces = [c[3] for c in cand]
    on_print = np.array([p != "bed_leg" for p in pieces])
    print(f"{pose}: {len(cand)} contact points")
    # spread the load with a pressure cap (comfort): bounded least squares instead of plain NNLS
    from scipy.optimize import lsq_linear

    A, y, w, tags = prob.system()
    areas = np.array([sp.area for sp in prob.spots])
    reg = np.sqrt(prob.reg) / (body.weight * G) * np.eye(len(prob.spots))
    M = np.vstack([A * w[:, None], reg])
    rhs = np.concatenate([y * w, np.zeros(len(prob.spots))])
    cap = opt("--max-kpa", 10.0) * 1000.0
    f = lsq_linear(M, rhs, bounds=(0.0, cap * areas), method="bvls", max_iter=5000).x
    res = (A @ f - y) * w
    mx, rms = prob.angle_error_deg(res, tags)
    print("load spread over the mould: pose error max %.2f deg rms %.2f deg, carried %.0f N of %.0f N" % (mx, rms, f.sum(), body.load_mass * G))
    # target skin positions on the bed; lift so the thinnest spot keeps the base thickness
    tgt = np.array([apply(prob.target[s.bone], s.point) for s in prob.spots])
    pressure = f / np.array([s.area for s in prob.spots])  # Pa
    E = max(pressure[on_print].max(), 1.0) * lattice / max_squash  # lattice modulus for max squash
    squash = pressure * lattice / E
    lift = (tgt[on_print, 1] - squash[on_print]).max() - (BED_Y - base - lattice)
    top_loaded = tgt[:, 1] - lift  # skin (= lattice top under load) in the target
    height_free = BED_Y - top_loaded + squash  # bed to the unloaded lattice top
    shell = height_free - lattice  # rigid printed part under the lattice
    if "--surface" in argv:
        # check a smoothed continuous surface (continuous_surface.py) instead of the raw heights
        g = np.load(argv[argv.index("--surface") + 1])
        ii = np.clip(np.round((tgt[:, 0] - g["gx"][0]) / (g["gx"][1] - g["gx"][0])).astype(int), 0, len(g["gx"]) - 1)
        jj = np.clip(np.round((tgt[:, 2] - g["gz"][0]) / (g["gz"][1] - g["gz"][0])).astype(int), 0, len(g["gz"]) - 1)
        hs = g["height"][ii, jj]
        hs = np.where(np.isfinite(hs), hs, height_free)
        squash = hs - (BED_Y - top_loaded)  # negative = a gap under that bit of skin in the target
        height_free = hs
    k_point = E * np.array([s.area for s in prob.spots]) / lattice
    # forward check with every point a one-sided spring on its own surface
    sol = {"lift_mm": lift * 1000, "supports": []}
    fw = Forward(body, prob, sol)
    segs, locs = [], []
    for s in prob.spots:
        sg = fw.bone_seg[s.bone]
        segs.append(sg)
        locs.append(apply(np.linalg.inv(fw.seg_t[sg]) @ fw.bone_t[s.bone], s.point[None])[0])
    tw = tgt.copy()
    tw[:, 1] -= lift
    segs, locs = np.array(segs), np.array(locs)
    fw.supports.append((segs[on_print], locs[on_print], UP, k_point[on_print], squash[on_print], tw[on_print], "mould"))
    if (~on_print).any():
        from forward_check import PAD_MODULUS, PAD_THICK

        areas_all = np.array([s.area for s in prob.spots])
        fw.bed_seg = np.concatenate([fw.bed_seg, segs[~on_print]])
        fw.bed_pts = np.concatenate([fw.bed_pts, locs[~on_print]])
        fw.bed_k = np.concatenate([fw.bed_k, PAD_MODULUS * areas_all[~on_print] / PAD_THICK])
    checks = {}
    mats = {}
    for scale in scales:
        fw.scale = scale
        r = fw.settle()
        rep, T = fw.report(r.x)
        rep.pop("cushion_forces_N", None)
        checks[str(scale)] = rep
        m = fw.bone_matrices(T)
        mats[str(scale)] = np.array([m.get(n, np.full((4, 4), np.nan)) for n in body.names])
        print(f"stiffness x{scale}: joint err max {rep['joint_err_max_deg']} rms {rep['joint_err_rms_deg']} deg, "
              f"vertebra err mean {rep['vertebra_err_mean_mm']} max {rep['vertebra_err_max_mm']} mm, worst {rep['worst'][:3]}")
    if "--surface" in argv:
        json.dump(checks, open(os.path.join(out_dir, "continuous_check.json"), "w"), indent=1)
        np.savez(os.path.join(out_dir, "continuous_check.npz"), names=np.array(body.names),
                 target=np.array([fw.bone_t.get(n, np.full((4, 4), np.nan)) for n in body.names]), **{f"mats_{k}": v for k, v in mats.items()})
        return
    # pieces -> STL (heightfield over x, z; y up from the bed)
    out_pieces = []
    for piece in sorted(set(pieces)):
        idx = np.array([i for i, p in enumerate(pieces) if p == piece])
        if piece == "bed_leg":
            continue
        if f[idx].sum() < 0.5 * G:
            print(f"  {piece}: carries under 0.5 kg, left out")
            continue
        xz = tw[idx][:, [0, 2]]
        h = height_free[idx]
        mesh = heightfield_mesh(xz, h, CELL)
        path = os.path.join(out_dir, "stl", f"{piece}.stl")
        mesh.export(path)
        load = float(f[idx].sum())
        out_pieces.append({"piece": piece, "stl": path, "points": int(len(idx)), "load_N": round(load, 1), "load_kg": round(load / G, 2),
                           "height_min_mm": round(float(h.min() * 1000), 1), "height_max_mm": round(float(h.max() * 1000), 1),
                           "size_mm": [round(float(np.ptp(xz[:, 0]) * 1000)), round(float(np.ptp(xz[:, 1]) * 1000))],
                           "max_pressure_kPa": round(float(pressure[idx].max() / 1000), 2), "watertight": bool(mesh.is_watertight)})
        print("  %-12s %5.1f kg  height %5.1f-%5.1f mm  %s mm  peak %.1f kPa" % (piece, load / G, h.min() * 1000, h.max() * 1000, out_pieces[-1]["size_mm"], pressure[idx].max() / 1000))
    out = {"pose": pose, "weight_kg": weight, "lattice_mm": lattice * 1000, "lattice_modulus_kPa": round(E / 1000, 1),
           "max_squash_mm": max_squash * 1000, "lift_mm": round(lift * 1000, 1), "pose_error_max_deg": round(mx, 2),
           "pose_error_rms_deg": round(rms, 2), "pieces": out_pieces, "check": checks}
    with open(os.path.join(out_dir, "mould.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    np.savez(os.path.join(out_dir, "mould.npz"), names=np.array(body.names), points=tw, force=f, height=height_free,
             pieces=np.array(pieces), target=np.array([fw.bone_t.get(n, np.full((4, 4), np.nan)) for n in body.names]),
             **{f"mats_{k}": v for k, v in mats.items()})
    print("lattice modulus %.1f kPa (%.0f mm thick), lift %.1f mm" % (E / 1000, lattice * 1000, lift * 1000))


if __name__ == "__main__":
    main(sys.argv[1:])
