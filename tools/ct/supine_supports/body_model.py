"""Reduced body model for supine supports: segments, joints, masses, stiffness (no Blender).

The rig's 77 bones are grouped into a tree of segments joined by ball joints:

  pelvis (sacrum + both hip bones, the root)
    L5 .. L1, T12 .. T1, C7 .. C1, head (skull + mandible + hyoid)   one joint per level
    femur -> shank (tibia + fibula + patella) -> foot                  both legs
  ribs ride on their own thoracic vertebra; sternum, clavicles and scapulae are spread over
  T2..T7 (the cage carries them). The arms are left out: they lie on the bed beside you and
  their weight goes straight into it (they do not change the spine).

Coordinates are the scene's: x = left, y = posterior, z = superior, metres. Lying on the back,
gravity points along +y (towards the table). In the Scan pose every bone matrix is the
identity, so a joint's rotation vector in the parent's frame reads directly as
x = flexion/extension, y = side bending, z = axial twist (for the spine).

Stiffness is passive, muscles relaxed, small range, from in-vitro motion-segment data scaled to
whole joints (White & Panjabi ROM tables; Panjabi 1994 cervical; Oda 1996 / Watkins 2005
thoracic with rib cage; hip/knee/ankle mid-range passive moments, Riener & Edrich 1999).
Values in N m per degree: (flexion, extension, side bend, twist). They are the weakest input,
so the solver reports how the result changes at half and double stiffness.
"""

import numpy as np

G = 9.81

# N m / deg: flexion, extension, side bend (each side), axial twist (each side)
STIFF = {
    "occ": (0.10, 0.10, 0.30, 0.30),  # C0-C1 (skull on atlas)
    "atl": (0.15, 0.15, 0.30, 0.05),  # C1-C2
    "cerv": (0.25, 0.30, 0.25, 0.30),
    "thor": (2.5, 3.0, 2.0, 1.5),  # with the rib cage
    "lumb": (1.0, 1.5, 1.3, 4.0),
    "lumbosacral": (1.0, 1.5, 1.0, 3.0),
    "hip": (0.30, 0.30, 0.30, 0.20),
    "knee": (0.15, 0.15, 1.5, 0.30),
    "ankle": (0.15, 0.15, 0.30, 0.30),
}

# de Leva 1996 (male) mass fractions for the parts the CT does not cover
HEAD_NECK = 0.0694
THIGH = 0.1416
SHANK = 0.0433
FOOT = 0.0137
TRUNK = 0.4346
NECK_SHARE = 0.20  # of HEAD_NECK, spread over C1..C7
THIGH_COM = 0.4095  # from the hip towards the knee
SHANK_COM = 0.4459

SPINE = ["L5", "L4", "L3", "L2", "L1", "T12", "T11", "T10", "T9", "T8", "T7", "T6", "T5", "T4", "T3", "T2", "T1",
         "C7", "C6", "C5", "C4", "C3", "C2", "C1"]
CAGE_SPREAD = ["T2", "T3", "T4", "T5", "T6", "T7"]


def segment_tree():
    """List of (segment, parent, joint kind, bones carried). Root first, parents before children."""
    segs = [("pelvis", None, None, ["sacrum", "hip_left", "hip_right"])]
    parent = "pelvis"
    for level in SPINE:
        bones = ["vertebrae_" + level]
        if level.startswith("T"):
            n = int(level[1:])
            bones += [f"rib_left_{n}", f"rib_right_{n}"]
        kind = "lumbosacral" if level == "L5" else "lumb" if level[0] == "L" else "thor" if level[0] == "T" else "cerv"
        if level == "C1":
            kind = "atl"
        segs.append((level, parent, kind, bones))
        parent = level
    segs.append(("head", "C1", "occ", ["skull", "mandible", "hyoid"]))
    for side in ("left", "right"):
        segs.append((f"thigh_{side}", "pelvis", "hip", [f"femur_{side}"]))
        segs.append((f"shank_{side}", f"thigh_{side}", "knee", [f"tibia_{side}", f"fibula_{side}", f"patella_{side}"]))
        segs.append((f"foot_{side}", f"shank_{side}", "ankle", [f"foot_{side}"]))
    return segs


SHARED = {"sternum": CAGE_SPREAD, "clavicula_left": CAGE_SPREAD, "clavicula_right": CAGE_SPREAD,
          "scapula_left": CAGE_SPREAD, "scapula_right": CAGE_SPREAD}
ARMS = ["humerus_left", "humerus_right", "ulna_left", "ulna_right", "radius_left", "radius_right", "hand_left", "hand_right"]


class Body:
    """Everything the support solver needs, built from the rig export and the CT trunk masses."""

    def __init__(self, rig, ct, weight_kg=75.0):
        self.names = [str(n) for n in rig["names"]]
        self.index = {n: i for i, n in enumerate(self.names)}
        self.poses = [str(p) for p in rig["poses"]]
        self.mats = rig["mats"]
        self.verts = {n: rig["v_" + n] for n in self.names}
        self.weight = weight_kg
        self.tree = segment_tree()
        self.seg_names = [s[0] for s in self.tree]
        self.seg_index = {s: i for i, s in enumerate(self.seg_names)}
        self.parent = [self.seg_index[p] if p else -1 for _, p, _, _ in self.tree]
        self.kind = [k for _, _, k, _ in self.tree]
        # bone -> list of (segment index, share)
        self.bone_share = {}
        for i, (_, _, _, bones) in enumerate(self.tree):
            for b in bones:
                self.bone_share[b] = [(i, 1.0)]
        for b, levels in SHARED.items():
            self.bone_share[b] = [(self.seg_index[lv], 1.0 / len(levels)) for lv in levels]
        scan = self.mats[self.poses.index("Scan")]
        assert np.allclose(scan, np.eye(4)), "the Scan pose must be the identity (scanner frame)"
        self.world = {n: self.verts[n] for n in self.names}  # scan pose = local
        self.centroid = {n: self.verts[n].mean(axis=0) for n in self.names}
        self._joints()
        self._masses(ct)
        # subtree membership: inside[j, s] = 1 when segment s is in the subtree of joint j's child
        n = len(self.tree)
        self.inside = np.zeros((n, n))
        for s in range(n):
            k = s
            while k >= 0:
                self.inside[k, s] = 1.0
                k = self.parent[k]

    # --- geometry -------------------------------------------------------------------------
    def _contact_center(self, a_bones, b_bones, reach=0.006):
        from scipy.spatial import cKDTree

        A = np.concatenate([self.world[b] for b in a_bones])
        B = np.concatenate([self.world[b] for b in b_bones])
        for r in (reach, 2 * reach, 4 * reach, 8 * reach):
            ta, tb = cKDTree(A), cKDTree(B)
            da, _ = tb.query(A, distance_upper_bound=r)
            db, _ = ta.query(B, distance_upper_bound=r)
            near = np.concatenate([A[np.isfinite(da)], B[np.isfinite(db)]])
            if len(near) >= 20:
                return near.mean(axis=0)
        return 0.5 * (A.mean(axis=0) + B.mean(axis=0))

    def _joints(self):
        self.joint = np.zeros((len(self.tree), 3))
        for i, (seg, parent, kind, bones) in enumerate(self.tree):
            if parent is None:
                continue
            pbones = self.tree[self.seg_index[parent]][3][:1] if parent != "pelvis" else ["sacrum"]
            cb = bones[:1]
            if kind == "hip":
                pbones = [f"hip_{seg.split('_')[1]}"]
            if kind in ("lumb", "thor", "cerv", "lumbosacral", "atl"):
                # disc centre: midway between the two vertebral bodies' centres along the spine
                pc = self.centroid[pbones[0]]
                cc = self.centroid[cb[0]]
                self.joint[i] = 0.5 * (pc + cc)
            else:
                self.joint[i] = self._contact_center(pbones, cb)

    def _masses(self, ct):
        """Point loads (position in scan world, mass kg, [(segment, share)]) for the whole body."""
        loads = []
        ct_names = [str(n) for n in ct["names"]]
        ct_mass = dict(zip(ct_names, ct["seg_mass"]))
        ct_com = dict(zip(ct_names, ct["seg_com"]))
        trunk_bones = [b for b in self.names if b.startswith(("vertebrae_T", "vertebrae_L", "rib_", "sacrum", "hip_"))] + list(SHARED)
        trunk_bones += ["vertebrae_C7"]
        total = sum(ct_mass.get(b, 0.0) for b in trunk_bones)
        scale = TRUNK * self.weight / total
        self.ct_trunk_kg = total
        for b in trunk_bones:
            m = ct_mass.get(b, 0.0)
            if m > 0:
                loads.append((ct_com[b], m * scale, self.bone_share[b], b))
        neck = [f"vertebrae_C{k}" for k in range(1, 7)]
        for b in neck:
            loads.append((self.centroid[b] + np.array([0, -0.02, 0]), HEAD_NECK * NECK_SHARE * self.weight / len(neck), self.bone_share[b], b))
        loads.append((self.centroid["skull"], HEAD_NECK * (1 - NECK_SHARE) * self.weight, self.bone_share["skull"], "skull"))
        for side in ("left", "right"):
            hip = self.joint[self.seg_index[f"thigh_{side}"]]
            knee = self.joint[self.seg_index[f"shank_{side}"]]
            ankle = self.joint[self.seg_index[f"foot_{side}"]]
            loads.append((hip + THIGH_COM * (knee - hip), THIGH * self.weight, self.bone_share[f"femur_{side}"], f"femur_{side}"))
            loads.append((knee + SHANK_COM * (ankle - knee), SHANK * self.weight, self.bone_share[f"tibia_{side}"], f"tibia_{side}"))
            loads.append((self.centroid[f"foot_{side}"], FOOT * self.weight, self.bone_share[f"foot_{side}"], f"foot_{side}"))
        self.loads = loads
        self.load_mass = sum(m for _, m, _, _ in loads)

    # --- pose -----------------------------------------------------------------------------
    def bone_matrix(self, pose, bone):
        return self.mats[self.poses.index(pose)][self.index[bone]]

    def segment_matrices(self, pose):
        """One 4x4 per segment: the matrix of the segment's first (lead) bone."""
        return np.array([self.bone_matrix(pose, bones[0]) for _, _, _, bones in self.tree])

    def stiffness(self, k, theta):
        """Restoring moment magnitude per axis for rotation vector theta (rad) of joint kind k.
        Spine: +x = extension (top tilts back). Legs (child below): +x = hip/knee flexion forward."""
        f, e, s, t = (v * 180.0 / np.pi for v in STIFF[k])
        kx = e if theta[0] > 0 else f
        return np.array([kx, s, t])
