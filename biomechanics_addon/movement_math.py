"""Movement between two saved poses, read in body language (bpy-free, NumPy only).

Rotation Colours says how far each bone turns and about which axis in space. This module turns the
same two poses into things you can act on:

  decompose      every joint's turn split into bend / side-bend / twist (ribs: pump handle, bucket
                 handle, flare) with a sign, the slide of the joint in mm, and each part's share of
                 the joint's normal range
  key_joints     which few joints do most of the work (greedy: apply one joint's change at a time)
                 (joints that only help together come as one last step)
  mix            a pose built from chosen ingredients only (region by direction): the mixer
  posture        curve angles, kyphosis, lordosis, twist, plumb line, rib hump of one pose
  agreement      what several target poses ask for in common, and where they differ
  string_changes how much every muscle / ligament string shortens or lengthens
  gap_change     how much the gap between facing bone surfaces opens or closes

A pose is {bone name: 4x4 world matrix}. A rig (build_rig) holds what does not change with the
pose: the joint tree, each bone's anatomical frame and joint centre in the bone's own coordinates.

Body axes (the CT's LPS frame): x = the body's left, y = its back, z = up. A turn is written as a
rotation vector (axis times angle, right-hand rule) in the frame of the bone the joint hangs on:
  about left (x)  + = the top tips forward   (bend forward, flexion)
  about back (y)  + = the top tips to the left   (side-bend left)
  about up   (z)  + = the front turns to the left (twist left)
Angles here are small enough (a few degrees to ~25) that the three parts add up like a vector.
"""

import math
import re

import numpy as np

LUMBAR = [f"vertebrae_L{i}" for i in range(5, 0, -1)]
THORACIC = [f"vertebrae_T{i}" for i in range(12, 0, -1)]
CERVICAL = [f"vertebrae_C{i}" for i in range(7, 0, -1)]
SPINE = ["sacrum"] + LUMBAR + THORACIC + CERVICAL + ["skull"]  # bottom up
RIB_RE = re.compile(r"^rib_(left|right)_(\d+)$")
CARTILAGE_RE = re.compile(r"^costal_cartilage_(left|right)_(\d+)$")
DISC_RE = re.compile(r"^disc_(\w+?)_(\w+)$")
LIMB_PARENT = {"hip": "sacrum", "femur": "hip", "patella": "femur", "tibia": "femur", "fibula": "tibia", "foot": "tibia",
               "clavicula": "sternum", "scapula": "clavicula", "humerus": "scapula", "ulna": "humerus", "radius": "humerus", "hand": "radius"}
ROOT = "sacrum"

# Typical segmental range of motion in degrees, keyed by the upper bone of the joint:
# (bend forward + back combined, side-bend to one side, twist to one side).
# Representative values after White & Panjabi, Clinical Biomechanics of the Spine (1990). A rough
# yardstick for "is this a lot for this joint", not a limit of this person's spine.
SPINE_RANGE = {
    "skull": (25, 5, 5), "vertebrae_C1": (20, 5, 40), "vertebrae_C2": (10, 10, 3), "vertebrae_C3": (15, 11, 7),
    "vertebrae_C4": (20, 11, 7), "vertebrae_C5": (20, 8, 7), "vertebrae_C6": (17, 7, 6), "vertebrae_C7": (9, 4, 2),
    "vertebrae_T1": (4, 5, 9), "vertebrae_T2": (4, 6, 8), "vertebrae_T3": (4, 5, 8), "vertebrae_T4": (4, 6, 8),
    "vertebrae_T5": (4, 6, 8), "vertebrae_T6": (5, 6, 7), "vertebrae_T7": (6, 6, 7), "vertebrae_T8": (6, 6, 6),
    "vertebrae_T9": (6, 6, 4), "vertebrae_T10": (9, 7, 2), "vertebrae_T11": (12, 9, 2), "vertebrae_T12": (12, 8, 2),
    "vertebrae_L1": (12, 6, 2), "vertebrae_L2": (14, 6, 2), "vertebrae_L3": (15, 8, 2), "vertebrae_L4": (16, 6, 2),
    "vertebrae_L5": (17, 3, 1),
}
# A rib's swing between a relaxed and a full breath is roughly this many degrees (order of magnitude
# from CT breathing studies); used only to say "more than a full breath's worth".
RIB_RANGE = 12.0

SPINE_PARTS = (("bend", "forward", "back"), ("side", "left", "right"), ("twist", "left", "right"))
RIB_PARTS = (("pump", "up", "down"), ("bucket", "up", "down"), ("flare", "out", "in"))
OTHER_PARTS = (("nod", "forward", "back"), ("tilt", "left", "right"), ("turn", "left", "right"))
SLIDE_PARTS = (("sideways", "left", "right"), ("forward", "forward", "back"), ("apart", "up", "down"))
PART_TITLES = {"bend": "bend", "side": "side-bend", "twist": "twist", "pump": "pump handle", "bucket": "bucket handle",
               "flare": "flare", "nod": "nod", "tilt": "tilt", "turn": "turn"}


# ---------------------------------------------------------------- names and tree


def is_passenger(name):
    """Discs and costal cartilage ride on their bones; they are not joints of their own."""
    return bool(CARTILAGE_RE.match(name) or DISC_RE.match(name))


def side_of(name):
    return "left" if name.endswith("_left") or "_left_" in name else "right" if name.endswith("_right") or "_right_" in name else None


def parent_of(name, names):
    """The bone `name` hangs on (as Rotation Colours' Joint mode), None for the root."""
    if name == ROOT:
        return None
    candidate = None
    if name in SPINE:
        below = [n for n in SPINE[: SPINE.index(name)] if n in names]
        candidate = below[-1] if below else None
    else:
        m = RIB_RE.match(name)
        if m:
            candidate = f"vertebrae_T{m.group(2)}"
        elif name in ("mandible", "hyoid"):
            candidate = "skull"
        elif name == "sternum":
            candidate = "vertebrae_T4"
        else:
            side = side_of(name)
            stem = name[: -len(side) - 1] if side else name
            parent = LIMB_PARENT.get(stem)
            if parent is not None:
                candidate = parent if parent in ("sacrum", "sternum") else f"{parent}_{side}"
    if candidate is not None and candidate not in names:
        candidate = parent_of(candidate, names) if candidate != name else None
    if candidate is None and ROOT in names:
        candidate = ROOT
    return candidate


def kind_of(name):
    if RIB_RE.match(name):
        return "rib"
    if name in SPINE:
        return "spine"
    return "other"


def short(name):
    m = RIB_RE.match(name)
    if m:
        return f"rib {m.group(2)} {m.group(1)}"
    return name.replace("vertebrae_", "").replace("_", " ")


def joint_label(name, parent):
    if parent is None:
        return short(name)
    return f"{short(name)} on {short(parent)}"


REGIONS = ("pelvis", "lumbar", "low thoracic", "high thoracic", "neck", "ribs left", "ribs right", "chest and arms", "legs")


def region_of(name):
    """The mixer row a joint (named by its upper / outer bone) belongs to."""
    if name in LUMBAR:
        return "lumbar"
    if name in THORACIC:
        return "low thoracic" if int(name.split("T")[1]) >= 7 else "high thoracic"
    if name in CERVICAL or name in ("skull", "mandible", "hyoid"):
        return "neck"
    m = RIB_RE.match(name)
    if m:
        return f"ribs {m.group(1)}"
    stem = name.rsplit("_", 1)[0] if side_of(name) else name
    if stem == "hip" or name == ROOT:
        return "pelvis"
    if stem in ("femur", "patella", "tibia", "fibula", "foot"):
        return "legs"
    return "chest and arms"


# ---------------------------------------------------------------- rotations


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def pure_rotation(m):
    """The rotation of a 3x3 (scale and shear removed)."""
    u, _s, vt = np.linalg.svd(np.asarray(m, dtype=np.float64)[:3, :3])
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return r


def rotation_vector(r):
    """Axis times angle (radians) of a rotation matrix."""
    r = np.asarray(r, dtype=np.float64)
    cos = max(-1.0, min(1.0, (np.trace(r) - 1.0) / 2.0))
    angle = math.acos(cos)
    v = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    if angle < 1e-9:
        return v / 2.0
    if angle > math.pi - 1e-5:  # near a half turn the antisymmetric part vanishes
        w, vecs = np.linalg.eigh((r + r.T) / 2.0)
        axis = vecs[:, int(np.argmax(w))]
        if axis @ v < 0:
            axis = -axis
        return axis * angle
    return v * (angle / (2.0 * math.sin(angle)))


def rotation_matrix(w):
    """Rotation matrix of a rotation vector (Rodrigues)."""
    w = np.asarray(w, dtype=np.float64)
    angle = float(np.linalg.norm(w))
    if angle < 1e-12:
        return np.eye(3)
    k = w / angle
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def rigid(rotation, translation):
    m = np.eye(4)
    m[:3, :3] = rotation
    m[:3, 3] = translation
    return m


def inverse(m):
    """Inverse of a rigid 4x4 (falls back to the general inverse when it carries scale)."""
    m = np.asarray(m, dtype=np.float64)
    r = m[:3, :3]
    if abs(np.linalg.det(r) - 1.0) < 1e-6 and np.allclose(r @ r.T, np.eye(3), atol=1e-6):
        out = np.eye(4)
        out[:3, :3] = r.T
        out[:3, 3] = -r.T @ m[:3, 3]
        return out
    return np.linalg.inv(m)


def apply(m, points):
    points = np.asarray(points, dtype=np.float64)
    return points @ m[:3, :3].T + m[:3, 3]


def kabsch(source, target):
    """Rigid 4x4 that best lays points `source` on `target`."""
    cs, ct = source.mean(0), target.mean(0)
    u, _s, vt = np.linalg.svd((source - cs).T @ (target - ct))
    sign = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1.0, 1.0, sign]) @ u.T
    return rigid(rotation, ct - rotation @ cs)


# ---------------------------------------------------------------- the rig


class Rig:
    """What stays the same in every pose: tree, anatomical frames, joint centres, sample points."""

    def __init__(self):
        self.names = []  # bones in tree order (a parent before its children)
        self.parent = {}
        self.neutral = {}  # scan pose, world 4x4
        self.frame = {}  # bone -> 3x3, columns = the bone's own left, back, up in its local coordinates
        self.centre = {}  # bone -> the centre of the joint with its parent, in the bone's local coordinates
        self.centroid = {}  # bone -> local centroid
        self.box = {}  # bone -> (8, 3) local bounding box corners (cheap stand-in for the bone's shape)
        self.points = {}  # bone -> (K, 3) local sample points
        self.rib_axes = {}  # rib -> (hinge axis, long axis) unit vectors in the rib's local coordinates
        self.mm = 1000.0  # millimetres per scene unit
        self.measured_ups = False  # True when the vertebrae's "up" comes from their discs (end plates)

    def children(self, name):
        return [n for n in self.names if self.parent.get(n) == name]


def _corners(points):
    lo, hi = points.min(0), points.max(0)
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def _closest_midpoint(a, b, limit=500):
    a = a[:: max(1, len(a) // limit)]
    b = b[:: max(1, len(b) // limit)]
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    i, j = np.unravel_index(int(np.argmin(d)), d.shape)
    return (a[i] + b[j]) / 2.0


def build_rig(neutral, points, lefts=None, joint_points=None, rib_joints=None, mm=1000.0, ups=None):
    """neutral {bone: 4x4 scan matrix}, points {bone: (K,3) local sample points}.

    ups          {bone: world vector at the scan} the bone's own "up" (the normal of its discs /
                 end plates); the line through the neighbouring vertebra centres is used where missing.

    lefts        {bone: unit vector} the bone's own left-right axis in local coordinates (mirror-plane
                 normal, tools/movement/fit_frames.py); world left is used where missing.
    joint_points {bone: world point at the scan} centre of the joint with its parent (disc centre,
                 rib head); guessed from the two bones' shapes where missing.
    rib_joints   {rib: {"head": xyz, "tubercle": xyz}} scan-world points, for the rib's hinge axis.
    """
    lefts = lefts or {}
    joint_points = joint_points or {}
    rib_joints = rib_joints or {}
    ups = ups or {}
    rig = Rig()
    rig.measured_ups = bool(ups)
    rig.mm = float(mm)
    names = {n for n in neutral if n in points and not is_passenger(n) and len(points[n])}
    parent = {n: parent_of(n, names) for n in names}
    order, frontier = [], [n for n in names if parent[n] is None]
    frontier.sort(key=lambda n: (n != ROOT, n))
    while frontier:
        n = frontier.pop(0)
        order.append(n)
        frontier.extend(sorted(c for c in names if parent[c] == n))
    rig.names, rig.parent = order, {n: parent[n] for n in order}
    world_points = {}
    for n in order:
        rig.neutral[n] = np.asarray(neutral[n], dtype=np.float64)
        rig.points[n] = np.asarray(points[n], dtype=np.float64)
        rig.centroid[n] = rig.points[n].mean(0)
        rig.box[n] = _corners(rig.points[n])
        world_points[n] = apply(rig.neutral[n], rig.points[n])
    centre_world = {n: apply(rig.neutral[n], rig.centroid[n]) for n in order}

    # anatomical frames (world at the scan, then stored in local coordinates)
    world_frame = {}
    column = [n for n in SPINE if n in names and n not in (ROOT, "skull")]
    for i, n in enumerate(column):
        lo, hi = column[max(i - 1, 0)], column[min(i + 1, len(column) - 1)]
        tangent = _unit(centre_world[hi] - centre_world[lo]) if hi != lo else np.array([0.0, 0.0, 1.0])
        if n in ups:
            own = _unit(np.asarray(ups[n], dtype=np.float64))
            tangent = own if own @ tangent >= 0 else -own
        world_frame[n] = _frame_from(tangent, _world_left(rig, n, lefts))
    if ROOT in names:
        up = world_frame[column[0]][:, 2] if column else np.array([0.0, 0.0, 1.0])
        if ROOT in ups:
            own = _unit(np.asarray(ups[ROOT], dtype=np.float64))
            up = own if own @ up >= 0 else -own
        world_frame[ROOT] = _frame_from(up, _world_left(rig, ROOT, lefts))
    if "skull" in names:
        up = world_frame[column[-1]][:, 2] if column else np.array([0.0, 0.0, 1.0])
        world_frame["skull"] = _frame_from(up, _world_left(rig, "skull", lefts))
    for n in order:
        fw = world_frame.get(n)
        if fw is None:
            fw = np.eye(3)  # the body's axes as it lay in the scan
        rig.frame[n] = pure_rotation(rig.neutral[n]).T @ fw

    # joint centres
    for n in order:
        p = rig.parent[n]
        if p is None:
            rig.centre[n] = rig.centroid[n]
            continue
        if n in joint_points:
            world = np.asarray(joint_points[n], dtype=np.float64)
        elif kind_of(n) == "spine" and kind_of(p) == "spine":
            world = (centre_world[n] + centre_world[p]) / 2.0
        else:
            world = _closest_midpoint(world_points[n], world_points[p])
        rig.centre[n] = apply(inverse(rig.neutral[n]), world)

    # rib axes: hinge = head -> tubercle (the neck the rib swings about), long = head -> far tip
    for n in order:
        if kind_of(n) != "rib":
            continue
        to_local = inverse(rig.neutral[n])
        joint = rib_joints.get(n) or {}
        head = apply(to_local, np.asarray(joint["head"], dtype=np.float64)) if joint.get("head") is not None else rig.centre[n]
        far = rig.points[n][int(np.argmax(np.linalg.norm(rig.points[n] - head, axis=1)))]
        hinge = None
        if joint.get("tubercle") is not None:
            tubercle = apply(to_local, np.asarray(joint["tubercle"], dtype=np.float64))
            if np.linalg.norm(tubercle - head) > 1e-9:
                hinge = _unit(tubercle - head)
        rig.rib_axes[n] = (hinge, _unit(far - head))
    return rig


def _world_left(rig, name, lefts):
    left = lefts.get(name)
    if left is None:
        return np.array([1.0, 0.0, 0.0])
    world = _unit(pure_rotation(rig.neutral[name]) @ np.asarray(left, dtype=np.float64))
    return world if world[0] >= 0 else -world


def _frame_from(up, left):
    """Columns left, back, up: `left` kept exactly, `up` made square to it."""
    left = _unit(left)
    up = _unit(up - (up @ left) * left)
    back = np.cross(up, left)
    return np.column_stack([left, back, up])


# ---------------------------------------------------------------- 1. joint breakdown


def _relative(rig, pose):
    """{bone: its matrix in its parent's coordinates} (the root: its world matrix)."""
    out = {}
    for n in rig.names:
        if n not in pose:
            continue
        p = rig.parent[n]
        m = np.asarray(pose[n], dtype=np.float64)
        out[n] = m if p is None or p not in pose else inverse(np.asarray(pose[p], dtype=np.float64)) @ m
    return out


def joint_motion(rig, name, rel_a, rel_b):
    """(rotation vector, slide) of bone `name` as seen from its parent, both in the parent's
    anatomical axes (left, back, up): radians and scene units. The slide is how far the joint
    centre (fixed in the bone) travels."""
    p = rig.parent[name]
    ra, rb = rel_a[name], rel_b[name]
    frame = rig.frame[p] if p is not None else pure_rotation(rig.neutral[name]).T
    w = rotation_vector(pure_rotation(rb) @ pure_rotation(ra).T)
    slide = apply(rb, rig.centre[name]) - apply(ra, rig.centre[name])
    if p is None:  # the root moves in space: world axes
        return w, slide
    return frame.T @ w, frame.T @ slide


def named_parts(name, vector_deg):
    """[(part, signed degrees, direction word)] of a joint turn given in anatomical axes."""
    x, y, z = (float(c) for c in vector_deg)
    kind = kind_of(name)
    if kind == "rib":
        s = 1.0 if side_of(name) == "left" else -1.0
        values, parts = (-x, -s * y, s * z), RIB_PARTS
    else:
        values, parts = (x, y, z), SPINE_PARTS if kind == "spine" else OTHER_PARTS
    return [(part, value, pos if value >= 0 else neg) for (part, pos, neg), value in zip(parts, values)]


def normal_range(name):
    """One-way normal range (degrees) for the three named parts of the joint, None where unknown."""
    kind = kind_of(name)
    if kind == "spine" and name in SPINE_RANGE:
        bend, side, twist = SPINE_RANGE[name]
        return (bend / 2.0, float(side), float(twist))
    if kind == "rib":
        return (RIB_RANGE, RIB_RANGE, None)
    return (None, None, None)


def decompose(rig, pose_a, pose_b):
    """One row per joint: the turn from pose_a to pose_b split into named parts.

    row = {bone, parent, kind, label, region, degrees (whole turn), parts [(part, signed deg, word)],
           raw (3,) degrees about left/back/up, slide_mm [(part, signed mm, word)], slide_total_mm,
           range (3,), share (3,) of the normal range (None where unknown),
           hinge_deg, along_deg (ribs: the turn about the rib's own hinge and along its length)}
    """
    rel_a, rel_b = _relative(rig, pose_a), _relative(rig, pose_b)
    rows = []
    for n in rig.names:
        p = rig.parent[n]
        if p is None or n not in rel_a or n not in rel_b or p not in pose_a or p not in pose_b:
            continue
        w, slide = joint_motion(rig, n, rel_a, rel_b)
        raw = np.degrees(w)
        parts = named_parts(n, raw)
        rng = normal_range(n)
        share = tuple(None if r is None else abs(v) / r for (_part, v, _word), r in zip(parts, rng))
        slide_mm = slide * rig.mm
        slides = [(part, float(v), pos if v >= 0 else neg) for (part, pos, neg), v in zip(SLIDE_PARTS, (slide_mm[0], -slide_mm[1], slide_mm[2]))]
        row = {"bone": n, "parent": p, "kind": kind_of(n), "label": joint_label(n, p), "region": region_of(n),
               "degrees": float(np.linalg.norm(raw)), "parts": parts, "raw": raw, "slide_mm": slides,
               "slide_total_mm": float(np.linalg.norm(slide_mm)), "range": rng, "share": share}
        if n in rig.rib_axes:
            hinge, along = rig.rib_axes[n]
            # the same turn seen from the vertebra, as a vector in the rib's own coordinates at pose_a
            to_rib = pure_rotation(rel_a[n]).T @ rig.frame[p]
            w_rib = to_rib @ w
            row["hinge_deg"] = None if hinge is None else float(np.degrees(w_rib @ hinge))
            row["along_deg"] = float(np.degrees(w_rib @ along))
        rows.append(row)
    return rows


def spine_shifts(rig, pose_a, pose_b):
    """One row per spine bone above the pelvis, bottom up: how far it is moved from pose_a to pose_b.

    row = {bone, slide_mm [(part, signed mm, word)], slide_total_mm (its joint centre sliding on the
           bone below, as in decompose), body_mm [(part, signed mm, word)], body_total_mm (its own
           centre as carried by the pelvis: the pelvis's move in space taken out, in the pelvis's
           left / forward / up), degrees}
    """
    rows = {row["bone"]: row for row in decompose(rig, pose_a, pose_b)}
    root = rig.names[0]
    axes = rig.frame[root]
    out = []
    for n in SPINE:
        if n not in rows or n == root:
            continue
        seen = [apply(inverse(np.asarray(pose[root], dtype=np.float64)) @ np.asarray(pose[n], dtype=np.float64), rig.centroid[n]) for pose in (pose_a, pose_b)]
        shift = axes.T @ (seen[1] - seen[0]) * rig.mm
        body = [(part, float(v), pos if v >= 0 else neg) for (part, pos, neg), v in zip(SLIDE_PARTS, (shift[0], -shift[1], shift[2]))]
        out.append({"bone": n, "slide_mm": rows[n]["slide_mm"], "slide_total_mm": rows[n]["slide_total_mm"],
                    "body_mm": body, "body_total_mm": float(np.linalg.norm(shift)), "degrees": rows[n]["degrees"]})
    return out


def root_motion(rig, pose_a, pose_b):
    """The pelvis's own move in space: (degrees about left/back/up of the scan, shift mm left/back/up)."""
    root = rig.names[0]
    a, b = np.asarray(pose_a[root], dtype=np.float64), np.asarray(pose_b[root], dtype=np.float64)
    w = rotation_vector(pure_rotation(b) @ pure_rotation(a).T)
    shift = apply(b, rig.centroid[root]) - apply(a, rig.centroid[root])
    return np.degrees(w), shift * rig.mm


# ---------------------------------------------------------------- 3. key joints


TRUNK_REGIONS = ("pelvis", "lumbar", "low thoracic", "high thoracic", "neck", "ribs left", "ribs right")


def trunk_bones(rig):
    return [n for n in rig.names if region_of(n) in TRUNK_REGIONS or n == "sternum"]


class _Chain:
    """Arrays for fast forward kinematics with any subset of joints switched to the target."""

    def __init__(self, rig, pose_a, pose_b, scope=None):
        self.rig = rig
        self.names = [n for n in rig.names if n in pose_a and n in pose_b]
        index = {n: i for i, n in enumerate(self.names)}
        self.parent = np.array([index.get(rig.parent[n], -1) if rig.parent[n] is not None else -1 for n in self.names])
        rel_a, rel_b = _relative(rig, pose_a), _relative(rig, pose_b)
        self.rel_a = np.array([rel_a[n] for n in self.names])
        self.rel_b = np.array([rel_b[n] for n in self.names])
        # the target as seen with the root where it is in pose_a (the body's overall move taken out)
        roots = [i for i, p in enumerate(self.parent) if p < 0]
        self.target = np.empty_like(self.rel_a)
        for i, n in enumerate(self.names):
            r = i
            while self.parent[r] >= 0:
                r = self.parent[r]
            align = np.asarray(pose_a[self.names[r]], dtype=np.float64) @ inverse(np.asarray(pose_b[self.names[r]], dtype=np.float64))
            self.target[i] = align @ np.asarray(pose_b[n], dtype=np.float64)
        for r in roots:
            self.rel_b[r] = self.rel_a[r]
        self.boxes = np.array([rig.box[n] for n in self.names])  # (N, 8, 3)
        scope = set(scope) if scope is not None else set(self.names)
        self.weight = np.array([1.0 if n in scope else 0.0 for n in self.names])
        self.joints = [i for i, p in enumerate(self.parent) if p >= 0]
        target_points = np.einsum("nij,nkj->nki", self.target[:, :3, :3], self.boxes) + self.target[:, None, :3, 3]
        self.target_points = target_points

    def world(self, masks):
        """(C, N, 4, 4) world matrices for C on/off patterns (C, N) of joints taken from the target."""
        masks = np.atleast_2d(np.asarray(masks, dtype=bool))
        out = np.empty((len(masks), len(self.names), 4, 4))
        for i in range(len(self.names)):  # names are in tree order
            rel = np.where(masks[:, i, None, None], self.rel_b[i], self.rel_a[i])
            out[:, i] = rel if self.parent[i] < 0 else out[:, self.parent[i]] @ rel
        return out

    def error(self, masks):
        """RMS distance (scene units) of the bones' box corners from the target, per pattern."""
        world = self.world(masks)
        points = np.einsum("cnij,nkj->cnki", world[:, :, :3, :3], self.boxes) + world[:, :, None, :3, 3]
        d2 = ((points - self.target_points[None]) ** 2).sum(-1).mean(-1)  # (C, N)
        return np.sqrt((d2 * self.weight).sum(1) / max(self.weight.sum(), 1.0))


KEY_STEP_FLOOR = 0.002  # share of the starting distance a step must remove to count
KEY_BLOCK_SLACK = 0.005  # share of the starting distance the last, joint step may leave behind


def key_joints(rig, pose_a, pose_b, scope=None, steps=None):
    """Greedy ranking of the joints that bring the skeleton closest to the target.

    Starting from pose_a, each step switches on the one joint whose change (taken whole from pose_b,
    everything hanging on it carried along) reduces the remaining distance to the target the most.
    When no joint and no pair of joints helps any more, what is left is given as one last row
    (members: the joint labels): joints that only bring the bones closer when they move together.
    Returns {start_mm, rows: [{bone, label, left_mm, explained (0..1 cumulative), degrees}],
             solo: {bone: mm it removes on its own}, skip: {bone: mm that stay if only it is left out}}.
    The distance is the RMS over the bones in `scope` (default: the trunk) of their bounding-box
    corners, with the pelvis held where it is in pose_a.
    """
    scope = trunk_bones(rig) if scope is None else scope
    chain = _Chain(rig, pose_a, pose_b, scope)
    n = len(chain.names)
    mask = np.zeros(n, dtype=bool)
    start = float(chain.error(mask[None])[0])
    turn = {row["bone"]: row["degrees"] for row in decompose(rig, pose_a, pose_b)}
    remaining = list(chain.joints)
    # what each joint does alone, and what is missing without it
    alone = np.zeros((len(remaining), n), dtype=bool)
    without = np.ones((len(remaining), n), dtype=bool)
    for k, j in enumerate(remaining):
        alone[k, j] = True
        without[k, j] = False
    solo_err, skip_err = chain.error(alone), chain.error(without)
    solo = {chain.names[j]: float(start - e) * rig.mm for j, e in zip(remaining, solo_err)}
    skip = {chain.names[j]: float(e) * rig.mm for j, e in zip(remaining, skip_err)}
    # joints that do not turn or slide cannot matter: leave them out of the ranking
    slide = {row["bone"]: row["slide_total_mm"] for row in decompose(rig, pose_a, pose_b)}
    remaining = [j for j in remaining if turn.get(chain.names[j], 0.0) > 0.05 or slide.get(chain.names[j], 0.0) > 0.05]
    rows, current = [], start
    limit = len(remaining) if steps is None else min(steps, len(remaining))
    floor = KEY_STEP_FLOOR * start  # a step smaller than this is noise, not a key joint

    def add(picked, after, together=False):
        name = chain.names[picked[0]]
        row = {"bone": name, "label": joint_label(name, rig.parent[name]), "left_mm": after * rig.mm,
               "explained": 1.0 - after / start if start > 0 else 1.0, "degrees": turn.get(name, 0.0), "bones": [chain.names[j] for j in picked]}
        if together:
            row["members"] = [joint_label(chain.names[j], rig.parent[chain.names[j]]) for j in picked]
            row["label"] = f"{len(picked)} joints that only work together"
            row["degrees"] = max(turn.get(chain.names[j], 0.0) for j in picked)
        elif len(picked) > 1:
            other = chain.names[picked[1]]
            row["with"] = other
            row["label"] = f"{joint_label(name, rig.parent[name])} with {joint_label(other, rig.parent[other])}"
        rows.append(row)

    stalled = False
    while remaining and len(rows) < limit:
        trial = np.repeat(mask[None], len(remaining), axis=0)
        for k, j in enumerate(remaining):
            trial[k, j] = True
        errors = chain.error(trial)
        best = int(np.argmin(errors))
        picked, after = [remaining[best]], float(errors[best])
        if current - after < floor:
            # no single joint helps on its own: two that counter each other may have to go together
            picked = None
            if len(remaining) > 1:
                pairs = [(x, y) for x in range(len(remaining)) for y in range(x + 1, len(remaining))]
                trial = np.repeat(mask[None], len(pairs), axis=0)
                for k, (x, y) in enumerate(pairs):
                    trial[k, remaining[x]] = trial[k, remaining[y]] = True
                pair_errors = chain.error(trial)
                k = int(np.argmin(pair_errors))
                if current - pair_errors[k] >= floor:
                    picked, after = [remaining[pairs[k][0]], remaining[pairs[k][1]]], float(pair_errors[k])
            if picked is None:
                stalled = True
                break
        for j in picked:
            remaining.remove(j)
            mask[j] = True
        current = after
        add(picked, after)
    if stalled:
        # What is left only helps when it moves together: joints whose turns cancel each other out, so that
        # each one alone carries the bones above it away from the target. Kept as one last step, without
        # the joints the result does not need.
        block = sorted(remaining)
        mask[block] = True
        budget = float(chain.error(mask[None])[0]) + KEY_BLOCK_SLACK * start
        while len(block) > 1:
            trial = np.repeat(mask[None], len(block), axis=0)
            for k, j in enumerate(block):
                trial[k, j] = False
            errors = chain.error(trial)
            k = int(np.argmin(errors))
            if errors[k] > budget:
                break
            mask[block.pop(k)] = False
        after = float(chain.error(mask[None])[0])
        if current - after >= floor:
            add(block, after, together=len(block) > 1)
    return {"start_mm": start * rig.mm, "rows": rows, "solo": solo, "skip": skip}


def key_summary(rows):
    """(count, share): the first `count` single joints cover `share` (0..1) of the distance.

    The count that reaches 80%, or, when the single joints never get that far, the count that
    reaches four fifths of what they reach together (before the last row of joints that only work together).
    """
    single = [row for row in rows if not row.get("members")]
    if not single:
        return 0, 0.0
    goal = 0.8 if single[-1]["explained"] >= 0.8 else 0.8 * single[-1]["explained"]
    count = next(i + 1 for i, row in enumerate(single) if row["explained"] >= goal)
    return count, single[count - 1]["explained"]


# ---------------------------------------------------------------- 2. mixer


def mix(rig, pose_a, pose_b, gains, root_gain=1.0):
    """A pose made of chosen ingredients of the move from pose_a to pose_b.

    gains(bone) -> (gx, gy, gz, g_slide): how much of the joint's turn about the parent's
    left / back / up axis and how much of its slide to apply (0 = as in pose_a, 1 = as in pose_b).
    All ones gives pose_b, all zeros pose_a (root_gain does the same for the pelvis in space).
    """
    rel_a, rel_b = _relative(rig, pose_a), _relative(rig, pose_b)
    out = {}
    for n in rig.names:
        if n not in rel_a or n not in rel_b:
            continue
        p = rig.parent[n]
        if p is None or p not in out:
            out[n] = blend_rigid(rel_a[n], rel_b[n], root_gain, rig.centroid[n])
            continue
        gx, gy, gz, g_slide = gains(n)
        ra, rb = rel_a[n], rel_b[n]
        frame = rig.frame[p]
        w = rotation_vector(pure_rotation(rb) @ pure_rotation(ra).T)
        w_mixed = frame @ (np.array([gx, gy, gz]) * (frame.T @ w))
        pivot_a = apply(ra, rig.centre[n])
        slide = apply(rb, rig.centre[n]) - pivot_a
        rotation = rotation_matrix(w_mixed)
        # turn about the joint centre where it is in pose_a, then slide
        q = rigid(rotation, pivot_a + g_slide * slide - rotation @ pivot_a)
        out[n] = out[p] @ q @ ra
    return out


def blend_rigid(a, b, factor, pivot):
    """`factor` of the way from rigid a to rigid b; the local point `pivot` travels in a straight line."""
    ra, rb = pure_rotation(a), pure_rotation(b)
    rotation = rotation_matrix(factor * rotation_vector(rb @ ra.T)) @ ra
    position = (1.0 - factor) * apply(a, pivot) + factor * apply(b, pivot)
    return rigid(rotation, position - rotation @ pivot)


def uniform_gains(value):
    return lambda _bone: (value, value, value, value)


# ---------------------------------------------------------------- 2b. one joint at a time


def pass_order(rig):
    """The spine bottom up, and for every bone the index of the spine bone it takes its turn with
    (itself, or the nearest spine bone it hangs on: a rib with its vertebra, the legs with the sacrum)."""
    spine = [n for n in SPINE if n in rig.names]
    index = {n: i for i, n in enumerate(spine)}
    pass_of = {}
    for n in rig.names:  # tree order: a parent before its children
        pass_of[n] = index[n] if n in index else pass_of.get(rig.parent.get(n), 0)
    return spine, pass_of


def pass_turns(rig, pose_a, pose_b, spine):
    """Degrees each spine bone turns against the bone below it (the first one: in space) from pose_a to pose_b."""
    rel_a, rel_b = _relative(rig, pose_a), _relative(rig, pose_b)
    return [math.degrees(float(np.linalg.norm(rotation_vector(pure_rotation(rel_b[n]) @ pure_rotation(rel_a[n]).T))))
            if n in rel_a and n in rel_b else 0.0 for n in spine]


def pass_pose(rig, pose_a, pose_b, pass_of, factors):
    """The move from pose_a to pose_b taken one spine joint at a time: factors[i] (0..1) is how far
    pass i has gone. A pass moves its spine bone, and what hangs on it, against the bone below;
    everything above rides along. All zeros gives pose_a, all ones pose_b."""
    def gains(bone):
        f = factors[pass_of.get(bone, 0)]
        return f, f, f, f

    return mix(rig, pose_a, pose_b, gains, root_gain=factors[0])


# ---------------------------------------------------------------- 6. posture numbers


def _body_axes(rig, pose):
    """The pelvis's left / back / up in this pose: the scan's axes carried along with the sacrum."""
    root = rig.names[0]
    return pure_rotation(pose[root]) @ pure_rotation(rig.neutral[root]).T


def posture(rig, pose):
    """Posture measures of one pose, all relative to the pelvis.

    levels: per vertebra (bottom up) {bone, lean_side (deg, + = top leans left), lean_forward (deg),
            turned (deg, + = turned left), left_mm, forward_mm, up_mm (centre from the sacrum's centre)}
    curves: sideways curves [{top, bottom, apex, cobb, convex}] (5 deg and more)
    kyphosis_T4_T12, kyphosis_T1_T12, lordosis_L1_L5, max_turn (bone, deg), c7_left_mm, c7_forward_mm,
    height_mm (sacrum centre to the top vertebra, along the pelvis's up), length_mm (along the column),
    rib_hump: per rib pair {level, deg (+ = left ribs further back)}, rib_hump_max
    """
    root = rig.names[0]
    axes = _body_axes(rig, pose)
    origin = apply(pose[root], rig.centroid[root])
    levels = []
    for n in SPINE:
        if n in (ROOT, "skull") or n not in pose or n not in rig.frame:
            continue
        m = np.asarray(pose[n], dtype=np.float64)
        frame = axes.T @ pure_rotation(m) @ rig.frame[n]
        left, up = frame[:, 0], frame[:, 2]
        centre = axes.T @ (apply(m, rig.centroid[n]) - origin) * rig.mm
        levels.append({"bone": n, "lean_side": math.degrees(math.atan2(up[0], up[2])), "lean_forward": math.degrees(math.atan2(-up[1], up[2])),
                       "turned": math.degrees(math.atan2(left[1], left[0])), "left_mm": float(centre[0]), "forward_mm": float(-centre[1]), "up_mm": float(centre[2])})
    by = {level["bone"]: level for level in levels}
    out = {"levels": levels, "curves": _curves(levels)}

    def between(top, bottom, key):
        return by[top][key] - by[bottom][key] if top in by and bottom in by else None

    out["kyphosis_T4_T12"] = between("vertebrae_T4", "vertebrae_T12", "lean_forward")
    out["kyphosis_T1_T12"] = between("vertebrae_T1", "vertebrae_T12", "lean_forward")
    lordosis = between("vertebrae_L1", "vertebrae_L5", "lean_forward")
    out["lordosis_L1_L5"] = None if lordosis is None else -lordosis
    # the sacrum's top (its frame's up is the L5-S1 disc when discs were measured)
    sacral = axes.T @ pure_rotation(pose[root]) @ rig.frame[root]
    out["sacrum_lean_forward"] = math.degrees(math.atan2(-sacral[1, 2], sacral[2, 2]))
    out["lordosis_L1_S1"] = out["sacrum_lean_forward"] - by["vertebrae_L1"]["lean_forward"] if "vertebrae_L1" in by else None
    if levels:
        worst = max(levels, key=lambda level: abs(level["turned"]))
        out["max_turn"] = (worst["bone"], worst["turned"])
        top = by.get("vertebrae_C7") or levels[-1]
        out["plumb_bone"] = top["bone"]
        out["c7_left_mm"], out["c7_forward_mm"], out["height_mm"] = top["left_mm"], top["forward_mm"], top["up_mm"]
        centres = np.array([[level["left_mm"], level["forward_mm"], level["up_mm"]] for level in levels])
        out["length_mm"] = float(np.linalg.norm(np.diff(centres, axis=0), axis=1).sum())
    humps = []
    for level in range(1, 13):
        left, right = f"rib_left_{level}", f"rib_right_{level}"
        if left not in pose or right not in pose or left not in rig.points or right not in rig.points:
            continue
        spots = []
        for rib in (left, right):
            body = (apply(np.asarray(pose[rib], dtype=np.float64), rig.points[rib]) - origin) @ axes
            back = body[body[:, 1] >= np.percentile(body[:, 1], 95)]
            spots.append(back.mean(0))
        (xl, yl, _zl), (xr, yr, _zr) = spots
        humps.append({"level": level, "deg": math.degrees(math.atan2(yl - yr, xl - xr)), "left_back_mm": float(yl * rig.mm), "right_back_mm": float(yr * rig.mm)})
    out["rib_hump"] = humps
    if humps:
        worst = max(humps, key=lambda h: abs(h["deg"]))
        out["rib_hump_max"] = (worst["level"], worst["deg"])
    return out


def _curves(levels, least=5.0):
    """Sideways curves from the vertebrae's side lean: between each neighbouring pair of extremes."""
    if len(levels) < 3:
        return []
    lean = np.array([level["lean_side"] for level in levels])
    ends = [0]
    last = 0.0
    for i in range(1, len(lean)):
        step = lean[i] - lean[i - 1]
        if abs(step) < 1e-9:
            continue  # a flat stretch is not a turning point by itself
        if last * step < 0:
            ends.append(i - 1)
        last = step
    ends.append(len(lean) - 1)
    # drop wiggles: merge extremes that differ from their neighbour by less than `least`
    changed = True
    while changed and len(ends) > 2:
        changed = False
        gaps = [abs(lean[ends[k + 1]] - lean[ends[k]]) for k in range(len(ends) - 1)]
        k = int(np.argmin(gaps))
        if gaps[k] < least:
            if k == 0:
                ends.pop(1)
            elif k == len(gaps) - 1:
                ends.pop(-2)
            else:
                del ends[k : k + 2]
            changed = True
    curves = []
    for lo, hi in zip(ends[:-1], ends[1:]):
        cobb = lean[hi] - lean[lo]
        # the end vertebrae are the most tilted ones: step in over stretches that lean the same
        while hi - lo > 1 and abs(lean[lo + 1] - lean[lo]) < 0.25:
            lo += 1
        while hi - lo > 1 and abs(lean[hi - 1] - lean[hi]) < 0.25:
            hi -= 1
        if abs(cobb) < least or hi - lo < 2:
            continue
        # apex: the vertebra furthest sideways from the straight line between the curve's ends
        xs = np.array([levels[i]["left_mm"] for i in range(lo, hi + 1)])
        zs = np.array([levels[i]["up_mm"] for i in range(lo, hi + 1)])
        t = (zs - zs[0]) / (zs[-1] - zs[0]) if abs(zs[-1] - zs[0]) > 1e-9 else np.linspace(0, 1, len(zs))
        off = xs - (xs[0] + t * (xs[-1] - xs[0]))
        k = int(np.argmax(np.abs(off)))
        curves.append({"bottom": levels[lo]["bone"], "top": levels[hi]["bone"], "apex": levels[lo + k]["bone"], "cobb": float(abs(cobb)),
                       "convex": "right" if cobb > 0 else "left", "apex_off_mm": float(off[k])})
    return curves


# ---------------------------------------------------------------- 7. what the targets agree on


def agreement(rig, pose_a, targets):
    """Per joint and part: what the target poses ask for, together.

    targets {pose name: pose}. Returns rows {bone, label, kind, part, word (direction of the mean),
    mean, low, high, spread (standard deviation), values {pose name: degrees}, verdict}, where verdict is
      "all"      every target asks for it, in the same direction and about the same amount
      "depends"  the targets disagree by more than they agree
      "small"    under 2 degrees everywhere
    """
    tables = {name: {row["bone"]: row for row in decompose(rig, pose_a, pose)} for name, pose in targets.items()}
    bones = [n for n in rig.names if all(n in table for table in tables.values())]
    rows = []
    for n in bones:
        for k in range(3):
            values = {name: table[n]["parts"][k][1] for name, table in tables.items()}
            v = np.array(list(values.values()))
            mean, spread = float(v.mean()), float(v.std())
            part = tables[next(iter(tables))][n]["parts"][k][0]
            parts = RIB_PARTS if kind_of(n) == "rib" else SPINE_PARTS if kind_of(n) == "spine" else OTHER_PARTS
            word = parts[k][1] if mean >= 0 else parts[k][2]
            if np.abs(v).max() < 2.0:
                verdict = "small"
            elif abs(mean) >= 2.0 and (v.min() * v.max() > 0) and spread <= 0.5 * abs(mean):
                verdict = "all"
            else:
                verdict = "depends"
            rows.append({"bone": n, "label": joint_label(n, rig.parent[n]), "kind": kind_of(n), "part": part, "word": word, "mean": mean,
                         "low": float(v.min()), "high": float(v.max()), "spread": spread, "values": values, "verdict": verdict})
    return rows


# ---------------------------------------------------------------- 5a. muscles and ligaments


def _string_length(points, neutral_inverse, pose):
    world = []
    for bone, point in points:
        m = pose.get(bone)
        if m is None or bone not in neutral_inverse:
            return None
        world.append(apply(np.asarray(m, dtype=np.float64) @ neutral_inverse[bone], np.asarray(point, dtype=np.float64)))
    world = np.array(world)
    return float(np.linalg.norm(np.diff(world, axis=0), axis=1).sum()) if len(world) > 1 else None


def string_changes(strings, neutral, pose_a, pose_b, mm=1000.0):
    """Length of every string in the two poses.

    strings [{"name", "kind" (muscle / ligament / disc), "muscle", "points": [(bone, scan-world point)]}].
    Returns rows {name, kind, muscle, side, a_mm, b_mm, change_mm, change (fraction of a_mm)}.
    """
    inverses = {bone: inverse(np.asarray(m, dtype=np.float64)) for bone, m in neutral.items()}
    rows = []
    for string in strings:
        a = _string_length(string["points"], inverses, pose_a)
        b = _string_length(string["points"], inverses, pose_b)
        if not a or b is None:
            continue
        muscle = string.get("muscle") or string.get("name", "")
        rows.append({"name": string.get("name", muscle), "kind": string.get("kind", "ligament"), "muscle": muscle, "side": string_side(muscle),
                     "a_mm": a * mm, "b_mm": b * mm, "change_mm": (b - a) * mm, "change": b / a - 1.0})
    return rows


_SIDE_TAILS = (("_left", "left"), ("_right", "right"), (".l", "left"), (".r", "right"), (" L", "left"), (" R", "right"), (" left", "left"), (" right", "right"))


def string_side(name):
    for tail, side in _SIDE_TAILS:
        if name.endswith(tail):
            return side
    return None


def string_stem(name):
    for tail, _side in _SIDE_TAILS:
        if name.endswith(tail):
            return name[: -len(tail)]
    return name


def muscle_table(rows, kind="muscle"):
    """One row per muscle with its left and right side next to each other.

    {muscle, left / right: {strings, change (mean fraction), change_mm (mean), most (largest fraction by size)},
     size (largest |mean change| of the two sides), gap (left minus right, fraction)}; sorted by size.
    """
    groups = {}
    for row in rows:
        if row["kind"] != kind:
            continue
        stem = string_stem(row["muscle"])
        groups.setdefault(stem, {}).setdefault(row["side"] or "middle", []).append(row)
    table = []
    for stem, sides in groups.items():
        entry = {"muscle": stem}
        for side, members in sides.items():
            changes = np.array([m["change"] for m in members])
            entry[side] = {"strings": len(members), "change": float(changes.mean()), "change_mm": float(np.mean([m["change_mm"] for m in members])),
                           "most": float(changes[int(np.argmax(np.abs(changes)))]), "length_mm": float(np.mean([m["a_mm"] for m in members]))}
        entry["size"] = max(abs(v["change"]) for k, v in entry.items() if k != "muscle")
        if "left" in entry and "right" in entry:
            entry["gap"] = entry["left"]["change"] - entry["right"]["change"]
        table.append(entry)
    table.sort(key=lambda e: -e["size"])
    return table


# ---------------------------------------------------------------- 8. joint gaps


def gap_change(points, matrix_a, matrix_b, neighbours, reach, far=1e9):
    """How much the gap from a bone's surface points to its neighbours opens (+) or closes (-).

    points       (K, 3) local points of the bone
    matrix_a/b   the bone's world matrix in the two poses
    neighbours   [(field, world matrix a, world matrix b[, reach])]: the neighbour's signed distance
                 field (local frame, .sample(points) -> distance) and its matrices in the two poses
    reach        only points within this distance of a neighbour in pose a are measured
    Returns (change (K,) NaN where no neighbour is within reach, gap_a (K,), which (K,) neighbour index or -1).
    """
    points = np.asarray(points, dtype=np.float64)
    best_a = np.full(len(points), far)
    best_b = np.full(len(points), far)
    which = np.full(len(points), -1, dtype=np.int64)
    world_a, world_b = apply(matrix_a, points), apply(matrix_b, points)
    base_reach = reach
    for index, entry in enumerate(neighbours):
        field, other_a, other_b = entry[:3]
        reach = entry[3] if len(entry) > 3 else base_reach  # a neighbour may bring its own reach (rib to rib)
        local_a = apply(inverse(other_a), world_a)
        lo, hi = field.origin - reach, field.extent_max + reach
        near = np.all((local_a >= lo) & (local_a <= hi), axis=1)
        if not near.any():
            continue
        ids = np.nonzero(near)[0]
        da = np.asarray(field.sample(local_a[ids]), dtype=np.float64)
        closer = (da < reach) & (da < best_a[ids])
        if not closer.any():
            continue
        ids, da = ids[closer], da[closer]
        db = np.asarray(field.sample(apply(inverse(other_b), world_b[ids])), dtype=np.float64)
        best_a[ids], best_b[ids], which[ids] = da, db, index
    change = np.where(which >= 0, best_b - best_a, np.nan)
    return change, np.where(which >= 0, best_a, np.nan), which


# ---------------------------------------------------------------- export file and the whole analysis


def save_export(path, data):
    """Write everything the analyses need (see ct_movement.export_data) to one .npz."""
    import json

    bones = list(data["neutral"])
    meta = {"mm": data.get("mm", 1000.0), "bones": bones, "poses": list(data["poses"]), "strings": [
        {**{k: v for k, v in s.items() if k != "points"}, "points": [[bone, [float(c) for c in point]] for bone, point in s["points"]]} for s in data.get("strings", [])],
        "source": data.get("source", ""), "saved": data.get("saved", "")}
    arrays = {"neutral": np.array([data["neutral"][b] for b in bones], dtype=np.float64)}
    for i, b in enumerate(bones):
        arrays[f"points_{i}"] = np.asarray(data["points"].get(b, np.zeros((0, 3))), dtype=np.float32)
    for k, pose in enumerate(data["poses"].values()):
        arrays[f"pose_{k}"] = np.array([pose.get(b, np.full((4, 4), np.nan)) for b in bones], dtype=np.float64)
    for key in ("lefts", "ups", "joint_points"):
        meta[key] = {b: [float(c) for c in v] for b, v in (data.get(key) or {}).items()}
    meta["rib_joints"] = {rib: {k: (None if v is None else [float(c) for c in v]) for k, v in entry.items() if k in ("head", "tubercle")} for rib, entry in (data.get("rib_joints") or {}).items()}
    np.savez_compressed(path, meta=np.array(json.dumps(meta)), **arrays)


def load_export(path):
    import json

    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        bones = meta["bones"]
        data = {"mm": meta["mm"], "source": meta.get("source", ""), "saved": meta.get("saved", ""),
                "neutral": {b: z["neutral"][i] for i, b in enumerate(bones)},
                "points": {b: z[f"points_{i}"].astype(np.float64) for i, b in enumerate(bones)}, "poses": {}}
        for k, name in enumerate(meta["poses"]):
            stack = z[f"pose_{k}"]
            data["poses"][name] = {b: stack[i] for i, b in enumerate(bones) if np.isfinite(stack[i]).all()}
    for key in ("lefts", "ups", "joint_points", "rib_joints"):
        data[key] = meta.get(key, {})
    data["strings"] = [{**s, "points": [(bone, np.array(point)) for bone, point in s["points"]]} for s in meta.get("strings", [])]
    return data


def rig_from_export(data):
    points = {b: p for b, p in data["points"].items() if len(p)}
    return build_rig({b: data["neutral"][b] for b in points}, points, lefts=data.get("lefts"), joint_points=data.get("joint_points"),
                     rib_joints=data.get("rib_joints"), mm=data.get("mm", 1000.0), ups=data.get("ups"))


HIDDEN_POSES = ("Animation target",)


def target_names(poses, start):
    """Saved poses that count as targets: all but the start, helpers (two leading underscores) and the animation's scratch pose."""
    return [name for name in poses if name != start and not name.startswith("__") and name not in HIDDEN_POSES]


def analyse(rig, data, start, target, others=None):
    """Every pose-pair analysis in one plain dictionary (JSON-ready after `plain`)."""
    poses = data["poses"]
    a, b = poses[start], poses[target]
    out = {"from": start, "to": target, "mm": rig.mm, "measured_ups": rig.measured_ups, "source": data.get("source", ""), "saved": data.get("saved", "")}
    out["breakdown"] = decompose(rig, a, b)
    turn, shift = root_motion(rig, a, b)
    out["pelvis"] = {"turn_deg": turn, "shift_mm": shift}
    out["key"] = key_joints(rig, a, b)
    out["posture"] = {"from": posture(rig, a), "to": posture(rig, b)}
    names = target_names(poses, start) if others is None else list(others)
    out["targets"] = names
    out["posture_all"] = {name: posture(rig, poses[name]) for name in names}
    out["agreement"] = agreement(rig, a, {name: poses[name] for name in names}) if len(names) >= 2 else []
    strings = data.get("strings") or []
    rows = string_changes(strings, data["neutral"], a, b, rig.mm) if strings else []
    out["muscles"] = muscle_table(rows, "muscle")
    out["ligaments"] = sorted((r for r in rows if r["kind"] != "muscle"), key=lambda r: -abs(r["change"]))[:40]
    out["string_count"] = len(rows)
    return out


def plain(value):
    """NumPy values and tuples turned into plain JSON types."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return [plain(v) for v in value.tolist()]
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    if isinstance(value, float):
        return None if value != value else round(value, 4)
    return value


def gap_sides(rig, bone, points, change):
    """Mean gap change (scene units) on the left / right / front / back half of a bone's facing
    surface, split about the joint centre in the bone's own axes: the wedge a disc space makes."""
    ok = np.isfinite(change)
    if ok.sum() < 8:
        return None
    local = (np.asarray(points, dtype=np.float64)[ok] - rig.centre[bone]) @ rig.frame[bone]
    c = change[ok]

    def mean(mask):
        return float(c[mask].mean()) if mask.sum() >= 3 else None

    return {"all": float(c.mean()), "left": mean(local[:, 0] > 0), "right": mean(local[:, 0] < 0), "front": mean(local[:, 1] < 0), "back": mean(local[:, 1] > 0),
            "most_open": float(c.max()), "most_closed": float(c.min()), "points": int(ok.sum())}


# ---------------------------------------------------------------- views along a bone's own axes

VIEW_SIDES = ("FRONT", "BACK", "LEFT", "RIGHT", "TOP", "BOTTOM")


def view_from(toward, screen_up):
    """3x3 whose columns are the screen's right, the screen's up and the direction toward the viewer
    (a viewport rotation): the view looks along -`toward`, with `screen_up` (made square to it) up."""
    z = _unit(np.asarray(toward, dtype=np.float64))
    up = np.asarray(screen_up, dtype=np.float64)
    y = _unit(up - (up @ z) * z)
    return np.column_stack([np.cross(y, z), y, z])


def view_basis(left, back, up, side):
    """The viewport rotation (see view_from) that looks at a bone from `side` along its own anatomical
    axes (`left`, `back`, `up`: world vectors). FRONT, BACK, LEFT and RIGHT keep the bone's up at the
    top of the screen; TOP and BOTTOM put its front at the top (BOTTOM is the radiology axial view,
    with the body's left on the screen's right)."""
    left, back, up = (_unit(np.asarray(v, dtype=np.float64)) for v in (left, back, up))
    toward, screen_up = {"FRONT": (-back, up), "BACK": (back, up), "LEFT": (left, up), "RIGHT": (-left, up),
                         "TOP": (up, -back), "BOTTOM": (-up, -back)}[side]
    return view_from(toward, screen_up)


def joint_screw(child_a, child_b, parent_a=None, parent_b=None):
    """The helical axis of a joint between pose a and pose b: the child's move with its parent held
    still (the parent where it sits in b). (point on the axis, unit direction, degrees, slide along
    the axis) in world coordinates, the direction by the right-hand rule; None when it hardly turns."""
    child_a, child_b = np.asarray(child_a, dtype=np.float64), np.asarray(child_b, dtype=np.float64)
    if parent_a is not None and parent_b is not None:
        child_a = np.asarray(parent_b, dtype=np.float64) @ inverse(np.asarray(parent_a, dtype=np.float64)) @ child_a
    move = child_b @ inverse(child_a)
    r, t = pure_rotation(move), move[:3, 3]
    w = rotation_vector(r)
    angle = float(np.linalg.norm(w))
    if angle < 1e-6:
        return None
    u = w / angle
    point, *_ = np.linalg.lstsq(np.eye(3) - r, t - (t @ u) * u, rcond=None)
    return point, u, math.degrees(angle), float(t @ u)
