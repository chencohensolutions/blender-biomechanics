"""Forward check: lie the body on the solved cushions under gravity and see where it settles.

    .venv/bin/python tools/ct/supine_supports/forward_check.py RIG_EXPORT.npz CT_TRUNK.npz SUPPORTS.json OUT.npz
        [--scales 0.5,1,2] [--start scan|target]

Same reduced body as the solver (ball joints with passive stiffness, de Leva + CT masses), but now
nothing is assumed: the pose is whatever minimises the total energy
    joint springs + gravity + cushions (one-sided foam springs) + the bed under every other bit of skin.
Cushions are frictionless planes at their solved heights; side bolsters are vertical planes.
Leg spread/turn and the body's slide along the bed are held where you place them (friction), as
in the solver. Run at the nominal joint stiffness and at half and double, to show how much the
settled pose depends on the stiffness values from the literature.
Prints joint angle errors vs the target (deg), vertebra position errors (mm) and which cushions
lose contact; writes the settled bone matrices (scene frame, for loading into Blender).
"""

import json
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from body_model import ARMS, G, Body  # noqa: E402
from solve_supports import BED_Y, OCCIPUT_MM, Problem, apply

OCCIPUT = OCCIPUT_MM / 1000.0  # noqa: E402

PAD_MODULUS = 30e3  # Pa, the bed/mattress under the rest of the skin
PAD_THICK = 0.03
SKIN_CELL = 25e-6
FOOT_W, FOOT_L = 0.30, 0.08  # back cushion footprint across / along the body (m)
CRADLE_K = 3000.0  # N/m, the raised sides of the head pillow
FRICTION_SLIDE = 5000.0  # N/m: the body slides 1 cm on 50 N of sideways push
FRICTION_TURN = 100.0  # N m / rad about the vertical  # m2 per back-skin grid point (5 mm grid)


def rot(v):
    return Rotation.from_rotvec(v).as_matrix()


def joint_tf(p, theta):
    T = np.eye(4)
    Rm = rot(theta)
    T[:3, :3] = Rm
    T[:3, 3] = p - Rm @ p
    return T


class Forward:
    def __init__(self, body, prob, sol):
        self.b, self.prob = body, prob
        b = body
        lift = sol["lift_mm"] / 1000.0
        L = np.eye(4)
        L[1, 3] = -lift
        self.seg_t = np.array([L @ M for M in prob.seg_target])
        self.bone_t = {n: L @ M for n, M in prob.target.items()}
        n = len(b.tree)
        self.offset = [None] * n
        for i in range(n):
            if b.parent[i] < 0:
                continue
            rel = np.linalg.inv(self.seg_t[b.parent[i]]) @ self.seg_t[i]
            self.offset[i] = np.linalg.inv(joint_tf(b.joint[i], prob.theta[i])) @ rel
        # each bone rides on one segment (shared cage bones on T4)
        self.bone_seg = {}
        for bone, shares in b.bone_share.items():
            seg = max(shares, key=lambda s: s[1])[0] if len(shares) == 1 else b.seg_index["T4"]
            self.bone_seg[bone] = seg
        self.bone_rel = {bone: np.linalg.inv(self.seg_t[s]) @ self.bone_t[bone] for bone, s in self.bone_seg.items()}
        # point sets in segment-local coordinates (local = scan world for the segment's frame)
        def local(bone, pts_scan):
            # scan world -> bone target world -> segment target local
            s = self.bone_seg[bone]
            return s, apply(np.linalg.inv(self.seg_t[s]) @ self.bone_t[bone], pts_scan)

        self.loads = []
        for c, m, _, bone in b.loads:
            s, p = local(bone, c[None])
            self.loads.append((s, p[0], m))
        self.supports = []
        for sp in sol["supports"]:
            spot = prob.spots[sp["spot_index"]]
            k = sp["stiffness_N_per_mm"] * 1000.0
            target_world = np.array(sp["skin_point_m"])
            squash = sp["squash_mm"] / 1000.0
            nrm = np.array(spot.normal)
            # a back cushion is a 12 x 8 cm block: it touches every bit of skin in its footprint
            if spot.kind == "back":
                sel = (np.abs(prob.skin[:, 0] - spot.point[0]) < FOOT_W / 2) & (np.abs(prob.skin[:, 2] - spot.point[2]) < FOOT_L / 2)
                pts = [(prob.skin_owner[i], prob.skin[i]) for i in np.nonzero(sel)[0] if prob.skin_owner[i] in self.bone_seg]
            elif spot.kind == "head":
                # a pillow hollowed to the head's shape (memory foam): it touches the back of the
                # skull over a 12 x 10 cm footprint, each bit of skin at its own depth
                v = body.world["skull"]
                near = (np.abs(v[:, 0] - spot.point[0]) < 0.06) & (np.abs(v[:, 2] - spot.point[2]) < 0.05)
                back = v[near][v[near][:, 1] > v[near][:, 1].max() - 0.03].copy()
                back[:, 1] += OCCIPUT
                back = back[::max(1, len(back) // 40)]
                segs, locs = [], []
                for p in back:
                    sg, lp = local("skull", p[None])
                    segs.append(sg)
                    locs.append(lp[0])
                tws = apply(self.bone_t["skull"], back)
                self.supports.append((np.array(segs), np.array(locs), nrm, np.full(len(segs), k / len(segs)), squash, tws, sp["label"]))
                continue
            else:
                pts = [(spot.bone, spot.point)]
            segs, locs, pen0 = [], [], []
            for bone, p in pts:
                sg, lp = local(bone, p[None])
                segs.append(sg)
                locs.append(lp[0])
                r = apply(self.bone_t[bone], p[None])[0]
                pen0.append(squash - nrm @ (r - target_world))
            pen0 = np.maximum(np.array(pen0), 0.0)
            k_each = np.full(len(segs), k * squash / max(pen0.sum(), 1e-9))  # same total force at the target
            self.supports.append((np.array(segs), np.array(locs), nrm, k_each, squash, target_world, sp["label"]))
        # the pillow cradles the head: raised sides that just touch it (a hollowed pillow or two
        # rolled towels), otherwise the soft upper neck lets the head roll to one side
        v = body.world["skull"]
        c = v.mean(axis=0)
        for side, sgn in (("left", 1.0), ("right", -1.0)):
            # back-and-side of the skull, 45 degrees round from the back: the cradle's slope
            ring = v[np.abs(v[:, 2] - c[2]) < 0.02]
            d = (ring[:, 0] - c[0]) * sgn + (ring[:, 1] - c[1])
            pt = ring[np.argmax(d)].copy()
            nx = np.array([-sgn, -1.0, 0.0]) / np.sqrt(2.0)
            sg, lp = local("skull", pt[None])
            tw = apply(self.bone_t["skull"], pt[None])[0]
            self.supports.append((np.array([sg]), lp, nx, np.array([CRADLE_K]), 0.0, tw, f"pillow side {side}"))
        used = {sp["spot_index"] for sp in sol["supports"]}
        bed = []
        for p, o in zip(prob.skin, prob.skin_owner):
            if o in self.bone_seg:
                bed.append(local(o, p[None]))
        for k, spot in enumerate(prob.spots):
            if k not in used and spot.kind in ("head", "neck", "leg"):
                bed.append(local(spot.bone, spot.point[None]))
        self.bed_seg = np.array([s for s, _ in bed])
        self.bed_pts = np.array([p[0] for _, p in bed])
        self.bed_k = PAD_MODULUS * SKIN_CELL / PAD_THICK * np.ones(len(bed))
        # free coordinates: root pitch/roll/lift + every joint axis except leg spread/turn
        self.free = []
        for a in range(6):  # whole body: tip, turn, roll, slide, lift (slide and turn held by friction springs)
            self.free.append(("root", a))
        for i in range(n):
            if b.parent[i] < 0:
                continue
            for a in range(3):
                if b.kind[i] in ("hip", "knee", "ankle") and a > 0:
                    continue
                self.free.append((i, a))
        self.scale = 1.0

    def segments(self, q):
        b = self.b
        theta = self.prob.theta.copy()
        root = np.zeros(6)
        for (i, a), v in zip(self.free, q):
            if i == "root":
                root[a] += v
            else:
                theta[i, a] += v
        T = [None] * len(b.tree)
        R0 = self.seg_t[0]
        c = b.joint[b.seg_index["L5"]]  # pivot the body about the lumbosacral disc
        pivot = apply(R0, c)
        D = np.eye(4)
        D[:3, :3] = rot(root[:3])
        D[:3, 3] = pivot - D[:3, :3] @ pivot + root[3:]
        T[0] = D @ R0
        for i in range(1, len(b.tree)):
            T[i] = T[b.parent[i]] @ joint_tf(b.joint[i], theta[i]) @ self.offset[i]
        return np.array(T), theta

    def support_forces(self, T):
        out = []
        for segs, locs, nrm, k, squash, tw, _ in self.supports:
            r = np.einsum("nij,nj->ni", T[segs][:, :3, :3], locs) + T[segs][:, :3, 3]
            pen = np.maximum(squash - (r - tw) @ nrm, 0.0)
            out.append((float(np.sum(k * pen)), float(0.5 * np.sum(k * pen * pen))))
        return out

    def energy(self, q):
        b = self.b
        T, theta = self.segments(q)
        e = 0.0
        for i in range(1, len(b.tree)):
            k = b.stiffness(b.kind[i], theta[i]) * self.scale
            if b.kind[i] in ("hip", "knee", "ankle"):
                k = k * np.array([1.0, 0.0, 0.0])  # spread/turn held, their springs do no work
            e += 0.5 * np.sum(k * theta[i] ** 2)
        for s, p, m in self.loads:
            e -= m * (self.prob.gvec @ apply(T[s], p[None])[0])
        # friction on the bed: sliding sideways / along the bed and turning about the vertical
        root = dict(((a, v) for (i, a), v in zip(self.free, q) if i == "root"))
        e += 0.5 * FRICTION_SLIDE * (root[3] ** 2 + root[5] ** 2) + 0.5 * FRICTION_TURN * root[1] ** 2
        for f in self.support_forces(T):
            e += f[1]
        R = T[self.bed_seg][:, :3, :3]
        t = T[self.bed_seg][:, :3, 3]
        y = np.einsum("ij,ij->i", R[:, 1, :], self.bed_pts) + t[:, 1]
        pen = np.maximum(y - BED_Y, 0.0)
        e += 0.5 * np.sum(self.bed_k * pen * pen)
        return e

    def settle(self, q0=None):
        q0 = np.zeros(len(self.free)) if q0 is None else q0
        # stay in the lying-down basin: a few degrees per joint, the body can tip a little
        bounds = [(-0.25, 0.25) if i == "root" and a < 3 else (-0.15, 0.15) if i == "root" else (-0.35, 0.35) for i, a in self.free]
        res = minimize(self.energy, q0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 3000, "maxfun": 400000, "ftol": 1e-12, "gtol": 1e-7})
        return res

    def report(self, q):
        b = self.b
        T, theta = self.segments(q)
        err = np.degrees(theta - self.prob.theta)
        spine = [b.seg_index[s] for s in b.seg_names if s not in ("pelvis",) and not s.startswith(("thigh", "shank", "foot"))]
        pos_err = []
        for s in spine + [0]:
            bone = b.tree[s][3][0]
            c = b.centroid[bone]
            pos_err.append(np.linalg.norm(apply(T[s], c[None])[0] - apply(self.seg_t[s], c[None])[0]) * 1000)
        contacts = []
        for (force, _), sp in zip(self.support_forces(T), self.supports):
            contacts.append((sp[-1], round(float(force), 1)))
        R = T[self.bed_seg][:, :3, :3]
        t = T[self.bed_seg][:, :3, 3]
        y = np.einsum("ij,ij->i", R[:, 1, :], self.bed_pts) + t[:, 1]
        bed_force = float(np.sum(self.bed_k * np.maximum(y - BED_Y, 0)))
        rows = []
        for i in range(1, len(b.tree)):
            axes = (0,) if b.kind[i] in ("hip", "knee", "ankle") else (0, 1, 2)
            for a in axes:
                rows.append((abs(err[i, a]), b.seg_names[i], "xyz"[a], err[i, a]))
        rows.sort(reverse=True)
        spine_rows = [r for r in rows if r[1] not in ("thigh_left", "thigh_right", "shank_left", "shank_right", "foot_left", "foot_right")]
        sagittal = [abs(err[i, 0]) for i in range(1, len(b.tree))]
        return {
            "joint_err_max_deg": round(rows[0][0], 2),
            "joint_err_rms_deg": round(float(np.sqrt(np.mean([r[0] ** 2 for r in rows]))), 2),
            "sagittal_err_max_deg": round(max(sagittal), 2),
            "worst": [(r[1], r[2], round(r[3], 2)) for r in rows[:6]],
            "spine_worst": [(r[1], r[2], round(r[3], 2)) for r in spine_rows[:4]],
            "vertebra_err_max_mm": round(max(pos_err), 1),
            "vertebra_err_mean_mm": round(float(np.mean(pos_err)), 1),
            "cushion_forces_N": contacts,
            "bed_force_N": round(bed_force, 1),
        }, T

    def bone_matrices(self, T):
        out = {}
        for bone, s in self.bone_seg.items():
            out[bone] = T[s] @ self.bone_rel[bone]
        t4 = self.b.seg_index["T4"]  # the arms (left out of the mechanics) ride along with the upper chest
        carry = T[t4] @ np.linalg.inv(self.seg_t[t4])
        for bone in ARMS:
            out[bone] = carry @ self.bone_t[bone]
        return out


def main(argv):
    rig_path, ct_path, sup_path, out_path = argv[:4]
    scales = [float(v) for v in (argv[argv.index("--scales") + 1] if "--scales" in argv else "0.5,1,2").split(",")]
    sol = json.load(open(sup_path))
    rig, ct = np.load(rig_path), np.load(ct_path)
    body = Body(rig, ct, sol["weight_kg"])
    prob = Problem(body, ct, sol["pose"])
    fw = Forward(body, prob, sol)
    results = {}
    saved = {}
    for scale in scales:
        fw.scale = scale
        res = fw.settle()
        rep, T = fw.report(res.x)
        rep["energy_iterations"] = int(res.nit)
        results[str(scale)] = rep
        mats = fw.bone_matrices(T)
        saved[str(scale)] = np.array([mats.get(n, np.full((4, 4), np.nan)) for n in body.names])
        print(f"stiffness x{scale}: {json.dumps(rep)}")
    np.savez(out_path, names=np.array(body.names), scales=np.array(scales), **{f"mats_{k}": v for k, v in saved.items()},
             target=np.array([fw.bone_t.get(n, np.full((4, 4), np.nan)) for n in body.names]))
    with open(out_path.replace(".npz", ".json"), "w") as fh:
        json.dump(results, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
