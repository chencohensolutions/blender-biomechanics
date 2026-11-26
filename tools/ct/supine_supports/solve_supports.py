"""Where to put cushions so that lying on your back, gravity brings the body into a target pose.

    .venv/bin/python tools/ct/supine_supports/solve_supports.py RIG_EXPORT.npz CT_TRUNK.npz "POSE" OUT.json
        [--weight 75] [--max-supports 10] [--bed-gap 10] [--no-lateral]

Method (see README.md):
  1. The Scan pose is how the body rests on a flat table, muscles relaxed, so every joint is
     taken to carry no passive moment there (each part was held up straight below itself).
  2. The target pose is laid on the bed with the least overall motion (mass-weighted rigid fit
     to the scan). Each joint's rotation from scan to target, times its passive stiffness,
     is the moment the joint pushes back with.
  3. Candidate support spots are on the back skin (from the CT), under the head, neck, thighs,
     knees, calves and heels, plus side bolsters. Each pushes straight up (or sideways for a
     bolster), never pulls. For every joint, the supports below it in the tree must make the
     moment its stiffness and the weight of that part need; the whole body must balance.
     That is a linear system in the support forces, solved with non-negative least squares
     (each joint equation weighted by 1/stiffness, so the residual is a pose error in degrees),
     then pruned to the fewest supports that keep the pose error small.
  4. Height of a cushion = gap between bed and skin in the target pose + how much it squashes
     under its load. Foam firmness is picked so it squashes about a quarter of its height.
Writes OUT.json with the supports (position, force, height, footprint, firmness) and the
lift-off margins, and OUT.npz with the arrays the forward check needs.
"""

import json
import sys

import numpy as np
from scipy.optimize import nnls
from scipy.spatial.transform import Rotation

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from body_model import ARMS, G, Body  # noqa: E402

BED_Y = 0.300  # CT table top (m, scene y; posterior is +y)
UP = np.array([0.0, -1.0, 0.0])  # a cushion pushes the body away from the bed

# soft-tissue thickness from bone to the back skin, where the CT does not show the skin
OCCIPUT_MM = 6.0
NECK_MM = 28.0
HEEL_MM = 12.0


def kabsch(src, dst, w):
    w = w / w.sum()
    cs, cd = (w[:, None] * src).sum(0), (w[:, None] * dst).sum(0)
    H = ((src - cs) * w[:, None]).T @ (dst - cd)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    Rm = Vt.T @ np.diag([1, 1, d]) @ U.T
    T = np.eye(4)
    T[:3, :3] = Rm
    T[:3, 3] = cd - Rm @ cs
    return T


def apply(T, p):
    return p @ T[:3, :3].T + T[:3, 3]


class Spot:
    def __init__(self, label, bone, point, normal, area, kind):
        self.label, self.bone, self.point, self.normal, self.area, self.kind = label, bone, np.asarray(point, float), np.asarray(normal, float), area, kind


def back_spots(body, ct):
    """Vertical candidates on the CT back skin every 30 mm along the trunk: cross-wise blocks
    (30 cm wide, 8 cm long) centred on the spine. Narrow pads off to one side were tried first;
    the forward check showed the trunk then rolls off them (the cage twists easily), so every
    back cushion spans both sides."""
    from scipy.spatial import cKDTree

    pts, own = [], []
    for n in body.names:
        if n in ARMS or n.startswith("femur"):
            continue
        pts.append(body.world[n])
        own += [n] * len(body.world[n])
    tree = cKDTree(np.concatenate(pts))
    xs, zs, sy = ct["skin_x"], ct["skin_z"], ct["skin_y"]
    spots, skin = [], []
    for i, z in enumerate(zs):
        for j, x in enumerate(xs):
            y = sy[i, j]
            if np.isfinite(y):
                skin.append((x, y, z))
    skin = np.array(skin)
    _, near = tree.query(skin)
    skin_owner = [own[k] for k in near]
    for z in np.arange(zs.min() + 0.015, zs.max() - 0.01, 0.03):
        for x in (0.0,):
            sel = (np.abs(skin[:, 2] - z) < 0.008) & (np.abs(skin[:, 0] - x) < 0.008)
            if not sel.any():
                continue
            k = np.nonzero(sel)[0][np.argmax(skin[sel, 1])]
            bone = skin_owner[k]
            spots.append(Spot(f"back z{z * 1000:+.0f}", bone, skin[k], UP, 0.024, "back"))
    return spots, skin, skin_owner


def bone_back_points(body, bone, step=0.03, offset=0.0, xs=(0.0,), zmin=None, zmax=None):
    """Most posterior vertices of a bone in z slabs, pushed back by `offset` (soft tissue)."""
    v = body.world[bone]
    out = []
    lo = v[:, 2].min() if zmin is None else zmin
    hi = v[:, 2].max() if zmax is None else zmax
    cx = v[:, 0].mean()
    for z in np.arange(lo + step / 2, hi, step):
        for dx in xs:
            sel = (np.abs(v[:, 2] - z) < step / 2) & (np.abs(v[:, 0] - (cx + dx)) < 0.015)
            if sel.sum() < 3:
                continue
            p = v[sel][np.argmax(v[sel, 1])].copy()
            p[1] += offset(z) if callable(offset) else offset
            out.append(p)
    return out


def limb_spots(body):
    spots = []
    back_of_head = body.world["skull"][:, 1].max()
    for p in bone_back_points(body, "skull", 0.02, OCCIPUT_MM / 1000):
        if p[1] < back_of_head + OCCIPUT_MM / 1000 - 0.025:
            continue  # the skull base sits over the neck, not on a pillow
        spots.append(Spot(f"pillow z{p[2] * 1000:+.0f}", "skull", p, UP, 0.012, "head"))
    for lv in ("C2", "C3", "C4", "C5", "C6"):
        for p in bone_back_points(body, "vertebrae_" + lv, 0.02, NECK_MM / 1000):
            spots.append(Spot(f"neck {lv}", "vertebrae_" + lv, p, UP, 0.006, "neck"))
    for side in ("left", "right"):
        f = body.world[f"femur_{side}"]
        lo, hi = f[:, 2].min(), f[:, 2].max()
        thick = lambda z, lo=lo, hi=hi: 0.020 + 0.050 * np.clip((z - lo) / (hi - lo), 0, 1)  # 20 mm at the knee .. 70 mm top
        for p in bone_back_points(body, f"femur_{side}", 0.05, thick, zmax=hi - 0.08):
            spots.append(Spot(f"thigh {side} z{p[2] * 1000:+.0f}", f"femur_{side}", p, UP, 0.012, "leg"))
        t = body.world[f"tibia_{side}"]
        lo, hi = t[:, 2].min(), t[:, 2].max()
        thick = lambda z, lo=lo, hi=hi: 0.025 + 0.040 * np.clip((z - lo) / (hi - lo), 0, 1)
        for p in bone_back_points(body, f"tibia_{side}", 0.05, thick):
            spots.append(Spot(f"calf {side} z{p[2] * 1000:+.0f}", f"tibia_{side}", p, UP, 0.012, "leg"))
        v = body.world[f"foot_{side}"]
        p = v[np.argmax(v[:, 1])].copy()
        p[1] += HEEL_MM / 1000
        spots.append(Spot(f"heel {side}", f"foot_{side}", p, UP, 0.005, "leg"))
    return spots


def lateral_spots(body, skin):
    """Side bolsters: push sideways at mid-depth of the body. Only y and z of the contact
    matter for the moments of a sideways push, so the CT's cropped sides do not matter."""
    spots = []
    for z in np.arange(-0.33, 0.33, 0.06):
        sel = np.abs(skin[:, 2] - z) < 0.01
        if not sel.any():
            continue
        y = 0.5 * (skin[sel, 1].max() + 0.06)  # between the back skin and the front at ~60 mm
        from scipy.spatial import cKDTree

        for sx, nx in ((0.17, -1.0), (-0.17, 1.0)):
            pt = np.array([sx, y, z])
            bone = nearest_bone(body, pt, exclude=ARMS)
            spots.append(Spot(f"side {'left' if sx > 0 else 'right'} z{z * 1000:+.0f}", bone, pt, (nx, 0, 0), 0.010, "side"))
    head = body.world["skull"]
    c = head.mean(0)
    for sx, nx, side in ((head[:, 0].max() + 0.01, -1.0, "left"), (head[:, 0].min() - 0.01, 1.0, "right")):
        spots.append(Spot(f"side head {side}", "skull", (sx, c[1], c[2]), (nx, 0, 0), 0.008, "side"))
    for side, sgn in (("left", 1), ("right", -1)):
        f = body.world[f"femur_{side}"]
        for frac in (0.3, 0.8):
            z = f[:, 2].min() + frac * np.ptp(f[:, 2])
            sl = f[np.argsort(np.abs(f[:, 2] - z))[:60]]
            outer = sl[:, 0].max() + 0.05 if sgn > 0 else sl[:, 0].min() - 0.05
            spots.append(Spot(f"side thigh {side} {'knee' if frac < 0.5 else 'hip'}", f"femur_{side}", (outer, sl[:, 1].mean(), z), (-sgn, 0, 0), 0.010, "side"))
    return spots


def nearest_bone(body, p, exclude=()):
    best, name = 1e9, None
    for n in body.names:
        if n in exclude:
            continue
        d = np.min(np.linalg.norm(body.world[n] - p, axis=1))
        if d < best:
            best, name = d, n
    return name


class Problem:
    def __init__(self, body, ct, pose, lateral=True, reg=0.02):
        self.body, self.pose, self.reg = body, pose, reg
        b = body
        # rigid placement of the target on the bed: mass-weighted fit of the loads' bones
        tgt = {n: b.bone_matrix(pose, n) for n in b.names}
        self.load_bones = []
        src, dst, w = [], [], []
        for c, m, shares, bone in b.loads:
            src.append(apply(tgt[bone], c))
            dst.append(c)
            w.append(m)
        self.place = kabsch(np.array(src), np.array(dst), np.array(w))
        self.target = {n: self.place @ tgt[n] for n in b.names}
        self.gvec = np.array([0.0, G, 0.0])  # lying on the back: gravity points posterior
        self.update_joints()
        spots, skin, skin_owner = back_spots(b, ct)
        spots += limb_spots(b)
        if lateral:
            spots += lateral_spots(b, skin)
        self.spots = spots
        self.skin = skin
        self.skin_owner = skin_owner

    def update_joints(self):
        """Joint centres and rotations of self.target (call again after changing the target)."""
        b = self.body
        self.seg_target = np.array([self.target[bones[0]] for _, _, _, bones in b.tree])
        self.p_target = np.zeros_like(b.joint)
        self.theta = np.zeros_like(b.joint)
        for i in range(len(b.tree)):
            if b.parent[i] < 0:
                self.p_target[i] = apply(self.seg_target[i], b.joint[i])
                continue
            P = self.seg_target[b.parent[i]]
            self.p_target[i] = apply(P, b.joint[i])  # the joint centre rides on the parent
            rel = np.linalg.inv(P) @ self.seg_target[i]
            self.theta[i] = Rotation.from_matrix(rel[:3, :3]).as_rotvec()
        self.__dict__.pop("_systems", None)

    def share(self, bone, j):
        return sum(w * self.body.inside[j, s] for s, w in self.body.bone_share[bone])

    def system(self, stiffness_scale=1.0):
        b = self.body
        n_seg = len(b.tree)
        rows, rhs, wts, tags = [], [], [], []
        gvec = self.gvec
        spot_pts = [apply(self.target[s.bone], s.point) for s in self.spots]
        spot_dir = [self.target[s.bone][:3, :3] @ s.normal if s.kind == "never" else s.normal for s in self.spots]
        load_pts = [apply(self.target[bone], c) for c, m, sh, bone in b.loads]
        for j in range(n_seg):
            pj = self.p_target[j]
            if b.parent[j] < 0:
                # whole body: forces and moments
                A = np.array([d for d in spot_dir]).T
                rhs_f = -sum(m * gvec for _, m, _, _ in b.loads)
                for a in range(3):
                    rows.append(A[a]); rhs.append(rhs_f[a]); wts.append(10.0 / (b.weight * G)); tags.append(("force", "body", a))
                Am = np.array([np.cross(p - pj, d) for p, d in zip(spot_pts, spot_dir)]).T
                rhs_m = -sum(np.cross(lp - pj, m * gvec) for lp, (_, m, _, _) in zip(load_pts, b.loads))
                for a in range(3):
                    rows.append(Am[a]); rhs.append(rhs_m[a]); wts.append(10.0 / (b.weight * G * 0.1)); tags.append(("moment", "body", a))
                continue
            sh_spot = np.array([self.share(s.bone, j) for s in self.spots])
            Am = np.array([sh * np.cross(p - pj, d) for sh, p, d in zip(sh_spot, spot_pts, spot_dir)]).T
            grav = sum(self.share(bone, j) * np.cross(lp - pj, m * gvec) for lp, (_, m, _, bone) in zip(load_pts, b.loads))
            k = b.stiffness(b.kind[j], self.theta[j]) * stiffness_scale  # N m / rad per local axis
            Rp = self.seg_target[b.parent[j]][:3, :3]
            passive = Rp @ (k * self.theta[j])
            need = passive - grav
            # equations in the parent's local axes so each one has its own stiffness
            Al = Rp.T @ Am
            nl = Rp.T @ need
            for a in range(3):
                if b.kind[j] in ("hip", "knee", "ankle") and a > 0:
                    continue  # leg spread and turn: set by where the feet are placed (heel friction)
                rows.append(Al[a]); rhs.append(nl[a]); wts.append(1.0 / k[a]); tags.append(("joint", b.seg_names[j], a))
        return np.array(rows), np.array(rhs), np.array(wts), tags

    def solve(self, active=None, stiffness_scale=1.0):
        cache = self.__dict__.setdefault("_systems", {})
        if stiffness_scale not in cache:
            cache[stiffness_scale] = self.system(stiffness_scale)
        A, y, w, tags = cache[stiffness_scale]
        cols = np.arange(len(self.spots)) if active is None else np.asarray(active)
        f = np.zeros(len(self.spots))
        reg = np.sqrt(self.reg) / (self.body.weight * G) * np.eye(len(cols))
        M = np.vstack([A[:, cols] * w[:, None], reg])
        sol, _ = nnls(M, np.concatenate([y * w, np.zeros(len(cols))]), maxiter=20000)
        f[cols] = sol
        res = (A @ f - y) * w
        return f, res, tags

    def angle_error_deg(self, res, tags):
        joint = np.array([t[0] == "joint" for t in tags])
        return np.degrees(np.abs(res[joint])).max(), np.degrees(np.sqrt(np.mean(res[joint] ** 2)))


def prune(prob, max_supports, tol_deg=0.5):
    f, res, tags = prob.solve()
    active = list(np.nonzero(f > 1e-6)[0])
    history = []
    while True:
        f, res, tags = prob.solve(active)
        mx, rms = prob.angle_error_deg(res, tags)
        history.append((len(active), mx, rms))
        if len(active) <= 1:
            break
        # try dropping each of the weakest few; keep the drop that hurts least
        # the head and neck are light and their joints are soft: always keep a pillow and a neck roll
        def last_of_kind(k):
            kind = prob.spots[k].kind
            return kind in ("head", "neck") and sum(prob.spots[a].kind == kind for a in active) == 1
        cand = [k for k in sorted(active, key=lambda k: f[k]) if not last_of_kind(k)][:8]
        if not cand:
            break
        best = None
        for k in cand:
            trial = [a for a in active if a != k]
            f2, r2, _ = prob.solve(trial)
            score = prob.angle_error_deg(r2, tags)[1] + 1e-3 * np.abs(r2[-6:]).sum()
            if best is None or score < best[0]:
                best = (score, k, prob.angle_error_deg(r2, tags))
        if len(active) <= max_supports and best[2][0] > tol_deg:
            break
        active.remove(best[1])
    f, res, tags = prob.solve(active)
    # a cushion carrying under 5 N (half a kilo) is not worth placing
    while True:
        weak = [k for k in active if f[k] < 5.0 and prob.spots[k].kind not in ("head", "neck")]
        if not weak:
            break
        active = [k for k in active if k not in weak]
        f, res, tags = prob.solve(active)
    return f, res, tags, active, history


def merge_close(prob, f, active):
    """Supports of the same kind within 35 mm of each other become one (force-weighted)."""
    return active


SQUASH_MM = 8.0


def foam(force, area, gap, kind, squash_mm=None):
    """Free height, squash and firmness for one cushion: a block as tall as the skin gap plus
    the squash, firm enough to squash only `squash_mm` under its load. Firm blocks make the pose
    follow their heights rather than the (uncertain) joint stiffness, and keep the body from
    rolling off soft pads; a thin soft layer on top can be added for comfort."""
    squash = (SQUASH_MM if squash_mm is None else squash_mm) / 1000.0
    height = 0.02 if kind == "side" else gap + squash
    k = force / squash  # N/m
    modulus = k * height / area  # Pa (k = E A / H)
    return height, squash, modulus, k


def firmness_word(modulus_kpa):
    if modulus_kpa < 15:
        return "soft (pillow foam)"
    if modulus_kpa < 40:
        return "medium (mattress foam)"
    if modulus_kpa < 100:
        return "firm (high-density foam)"
    if modulus_kpa < 300:
        return "very firm (rebond / EVA foam)"
    return "hard (folded towel on a board, cork)"


def main(argv):
    rig_path, ct_path, pose, out_path = argv[:4]
    opt = lambda k, d: type(d)(argv[argv.index(k) + 1]) if k in argv else d
    weight = opt("--weight", 75.0)
    max_supports = opt("--max-supports", 10)
    bed_gap = opt("--bed-gap", 10.0) / 1000.0
    body = Body(np.load(rig_path), np.load(ct_path), weight)
    prob = Problem(body, np.load(ct_path), pose, lateral="--no-lateral" not in argv, reg=opt("--reg", 0.02))
    print(f"{pose}: {len(prob.spots)} candidate spots, body {weight:.0f} kg (CT trunk {body.ct_trunk_kg:.1f} kg before scaling)")
    big = np.degrees(np.abs(prob.theta))
    print("largest joint turns from scan (deg):", sorted(((round(float(big[i].max()), 1), body.seg_names[i]) for i in range(len(big))), reverse=True)[:6])
    f_all, res_all, tags = prob.solve()
    print("all spots: %d carry load, pose error max %.2f deg rms %.2f deg" % ((f_all > 1e-6).sum(), *prob.angle_error_deg(res_all, tags)))
    f, res, tags, active, hist = prune(prob, max_supports)
    mx, rms = prob.angle_error_deg(res, tags)
    print("pruned to %d supports: pose error max %.2f deg rms %.2f deg" % (len(active), mx, rms))
    # heights: lift the whole body so no unsupported skin goes below bed + gap
    pts = {k: apply(prob.target[prob.spots[k].bone], prob.spots[k].point) for k in range(len(prob.spots))}
    unsupported_y = [pts[k][1] for k in range(len(prob.spots)) if k not in active and prob.spots[k].kind != "side"]
    skin_t = np.array([apply(prob.target[o], p)[1] for p, o in zip(prob.skin, prob.skin_owner)])
    lowest = max(max(unsupported_y), skin_t.max())
    lift = lowest - (BED_Y - bed_gap)  # move the body up (towards -y) by this much
    supports = []
    for k in sorted(active, key=lambda k: -prob.spots[k].point[2]):
        s = prob.spots[k]
        p = pts[k].copy()
        p[1] -= lift
        gap = BED_Y - p[1]
        height, squash, modulus, kk = foam(f[k], s.area, gap, s.kind, opt("--squash", SQUASH_MM))
        supports.append({
            "label": s.label, "kind": s.kind, "bone": s.bone, "force_N": round(float(f[k]), 1),
            "force_kg": round(float(f[k] / G), 2), "skin_point_m": [round(float(v), 4) for v in p],
            "direction": [float(v) for v in s.normal], "skin_gap_mm": round(gap * 1000, 1),
            "height_mm": round(height * 1000, 1), "squash_mm": round(squash * 1000, 1),
            "area_cm2": round(s.area * 1e4), "foam_modulus_kPa": round(modulus / 1000, 1),
            "stiffness_N_per_mm": round(kk / 1000, 2), "firmness": firmness_word(modulus / 1000),
            "spot_index": int(k),
        })
    # sensitivity: same supports, stiffness halved / doubled -> the forces needed then
    sens = {}
    for scale in (0.5, 2.0):
        f2, r2, _ = prob.solve(active, scale)
        sens[str(scale)] = {"pose_error_max_deg": round(prob.angle_error_deg(r2, tags)[0], 2),
                            "forces_N": {prob.spots[k].label: round(float(f2[k]), 1) for k in active}}
    worst = sorted(((abs(np.degrees(r)), t) for r, t in zip(res, tags) if t[0] == "joint"), reverse=True)[:6]
    out = {"pose": pose, "weight_kg": weight, "bed_y_m": BED_Y, "lift_mm": round(lift * 1000, 1), "bed_gap_mm": bed_gap * 1000,
           "pose_error_max_deg": round(mx, 2), "pose_error_rms_deg": round(rms, 2),
           "worst_joints": [(t[1], "xyz"[t[2]], round(float(e), 2)) for e, t in worst],
           "placement": prob.place.tolist(), "supports": supports, "sensitivity": sens, "prune_history": hist,
           "total_up_N": round(float(sum(s["force_N"] for s in supports if s["kind"] != "side")), 1),
           "body_weight_N": round(weight * G, 1)}
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("supports", "placement", "prune_history", "sensitivity")}, indent=1))
    for s in supports:
        print("  %-26s %-14s %6.1f N  gap %5.1f mm  height %5.1f mm  squash %4.1f  %5.1f kPa %s" % (
            s["label"], s["bone"], s["force_N"], s["skin_gap_mm"], s["height_mm"], s["squash_mm"], s["foam_modulus_kPa"], s["firmness"]))
    for scale, v in sens.items():
        print("stiffness x%s: pose error %.2f deg, forces" % (scale, v["pose_error_max_deg"]), v["forces_N"])


if __name__ == "__main__":
    main(sys.argv[1:])
