"""Rig topology for the extended CT skeleton (bpy-free): bodies, base, joints, ordering.

Phase 5 of the muscle-driven rig lets the pelvis and the limbs move and completes the
skeleton with estimated bones from the atlas. This module is the single place that
says which objects are solver bodies, which are the fixed base, which pairs are held
by a ball joint and how that joint's centre is found. `ct_rig` asks it at export
time; the solver itself knows nothing about anatomy.

Object names follow the CT scene's style. Real CT bones keep their names; estimated
bones (collection `bones_estimated`, custom property `ct_structure = "estimated"`)
are named the same way so the topology does not care where a bone came from:

    vertebrae_C1 .. vertebrae_C5, skull, mandible, hyoid,
    radius_left/right, ulna_left/right, hand_left/right,
    patella_left/right, tibia_left/right, fibula_left/right, foot_left/right

A `plan` is built from the names that actually exist, so a scene without hands or
without a skull still gets a consistent rig.
"""

import numpy as np

SIDES = ("left", "right")

# ---------------------------------------------------------------------------
# Names

CERVICAL_ALL = tuple(f"vertebrae_C{level}" for level in range(1, 8))
THORACIC = tuple(f"vertebrae_T{level}" for level in range(1, 13))
LUMBAR = tuple(f"vertebrae_L{level}" for level in range(1, 6))
SPINE_TOP_DOWN = CERVICAL_ALL + THORACIC + LUMBAR  # C1 ... L5
RIBS = tuple(f"rib_{side}_{level}" for side in SIDES for level in range(1, 13))
HEAD = ("skull", "mandible", "hyoid")
PELVIS = ("sacrum", "hip_left", "hip_right")


def sided(stem):
    return tuple(f"{stem}_{side}" for side in SIDES)


LEG_SEGMENTS = ("femur", "patella", "tibia", "fibula", "foot")  # proximal to distal
ARM_SEGMENTS = ("clavicula", "scapula", "humerus", "radius", "ulna", "hand")
ESTIMATED_CANDIDATES = (
    tuple(f"vertebrae_C{level}" for level in range(1, 6))
    + HEAD
    + sided("radius")
    + sided("ulna")
    + sided("hand")
    + sided("patella")
    + sided("tibia")
    + sided("fibula")
    + sided("foot")
)

BASES = {
    # name: the objects held fixed when that base is chosen
    "pelvis": PELVIS + sided("femur"),
    "feet": sided("foot"),
    # Nothing fixed: every bone moves. Internal forces cannot move the skeleton's centre
    # of mass, but a soft pose hold on the anchor keeps it in view and gives the sweeps
    # a root; see ANCHOR_HOLD.
    "none": (),
}

# With base "none", a compliant 6-DOF pose constraint on this body (the older rig's
# "pelvis hold", compliance in solver units) stands in for the ground.
ANCHOR_BODY = "sacrum"
ANCHOR_HOLD = {"position_compliance": 0.005, "rotation_compliance": 0.005}


def rib_vertebra(rib):
    level = int(rib.rsplit("_", 1)[1])
    return f"vertebrae_T{level}"


EXTENSION_SUFFIX = "_extension"


def extension_base(name):
    """`femur_left_extension` -> `femur_left`; None for a bone that is not an extension."""
    return name[: -len(EXTENSION_SUFFIX)] if name.endswith(EXTENSION_SUFFIX) else None


def distal_name(stem_or_name, have):
    """The object that carries a bone's far end: its `_extension` when the scan cut the bone short.

    The CT scan keeps only the top of the femurs and humeri and a fragment of C6; the
    atlas part below the scanned piece is a separate object welded to it, and the
    joints beyond it (knee, elbow, the discs around C6) sit on that extension.
    """
    extended = f"{stem_or_name}{EXTENSION_SUFFIX}"
    return extended if extended in have else stem_or_name


# ---------------------------------------------------------------------------
# Joints

# Near-rigid zero-length links between two bodies, as in the older rig: fully rigid
# joints oscillate against the ligaments at the solver's sweep budget.
JOINT_COMPLIANCE = 1e-4

# How a ball joint's centre is found from geometry (all points in world units):
#   sphere_fit   least-squares sphere through the vertices of `fit` that lie within
#                `near_mm` of the other bone (femoral head in the acetabulum, humeral
#                head at the glenoid, occipital condyles on the atlas)
#   contact_mid  midpoint between the two bones' closest surface points (small
#                synovial joints without a spherical head)
#   ligament     centre of a named ligament bundle from the ligament atlas, falling
#                back to contact_mid when the ligament is not in the scene
BALL_JOINTS = (
    {"name": "hip_left", "a": "hip_left", "b": "femur_left", "method": "sphere_fit", "fit": "femur_left", "near_mm": 6.0},
    {"name": "hip_right", "a": "hip_right", "b": "femur_right", "method": "sphere_fit", "fit": "femur_right", "near_mm": 6.0},
    {"name": "si_left", "a": "sacrum", "b": "hip_left", "method": "ligament", "ligament": "Interosseous sacroiliac ligament", "side": "L"},
    {"name": "si_right", "a": "sacrum", "b": "hip_right", "method": "ligament", "ligament": "Interosseous sacroiliac ligament", "side": "R"},
    {"name": "pubic", "a": "hip_left", "b": "hip_right", "method": "ligament", "ligament": "Pubic symphysis ligaments", "side": "M"},
    {"name": "shoulder_left", "a": "scapula_left", "b": "humerus_left", "method": "sphere_fit", "fit": "humerus_left", "near_mm": 6.0},
    {"name": "shoulder_right", "a": "scapula_right", "b": "humerus_right", "method": "sphere_fit", "fit": "humerus_right", "near_mm": 6.0},
    {"name": "ac_left", "a": "clavicula_left", "b": "scapula_left", "method": "contact_mid"},
    {"name": "ac_right", "a": "clavicula_right", "b": "scapula_right", "method": "contact_mid"},
    {"name": "sc_left", "a": "sternum", "b": "clavicula_left", "method": "contact_mid"},
    {"name": "sc_right", "a": "sternum", "b": "clavicula_right", "method": "contact_mid"},
    {"name": "atlanto_occipital", "a": "vertebrae_C1", "b": "skull", "method": "contact_mid"},
    {"name": "atlanto_axial", "a": "vertebrae_C2", "b": "vertebrae_C1", "method": "contact_mid"},
    {"name": "tmj_mandible", "a": "skull", "b": "mandible", "method": "contact_mid"},
)

# Limb joints: a contact-midpoint ball joint per side, ligaments and contact on top. Written
# with bone stems; `plan` expands them per side and moves the proximal end onto the bone's
# `_extension` when the scan cut it short (knee on femur_left_extension, elbow on
# humerus_right_extension). Without these the forearm dislocates at the elbow and the
# limbs drift when nothing is fixed.
LIMB_BALL_JOINTS = (
    {"name": "knee", "a": "femur", "b": "tibia"},
    {"name": "tibiofibular", "a": "tibia", "b": "fibula"},
    {"name": "ankle", "a": "tibia", "b": "foot"},
    {"name": "elbow", "a": "humerus", "b": "ulna"},
    {"name": "radioulnar", "a": "ulna", "b": "radius"},
    {"name": "wrist", "a": "radius", "b": "hand"},
)

# Joints held by ligaments and bone contact only (no zero-length link): the knee
# (femur-tibia, femur-patella), ankle (tibia/fibula-foot), tibiofibular, elbow
# (humerus-ulna, humerus-radius), radioulnar, wrist (radius/ulna-hand), hyoid
# (suspended by muscles). They need nothing here beyond being adjacent bodies with
# contact pairs and atlas ligaments; listed so the export can check they exist.
LIGAMENT_JOINTS = (
    ("femur", "tibia"),
    ("femur", "patella"),
    ("tibia", "fibula"),
    ("tibia", "foot"),
    ("fibula", "foot"),
    ("humerus", "ulna"),
    ("humerus", "radius"),
    ("radius", "ulna"),
    ("radius", "hand"),
    ("ulna", "hand"),
)


# ---------------------------------------------------------------------------
# Geometry helpers for joint centres


def fit_sphere(points):
    """Least-squares sphere through (N, 3) points: (center, radius)."""
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 4:
        raise ValueError("sphere fit needs at least 4 points")
    a = np.concatenate([2.0 * points, np.ones((len(points), 1))], axis=1)
    b = np.einsum("ij,ij->i", points, points)
    solution, _residual, _rank, _sv = np.linalg.lstsq(a, b, rcond=None)
    center = solution[:3]
    radius = float(np.sqrt(max(solution[3] + center @ center, 0.0)))
    return center, radius


def closest_points(points_a, points_b, chunk=4096):
    """Closest pair between two point sets: (point on a, point on b, distance). Brute force in chunks."""
    points_a = np.asarray(points_a, dtype=np.float64)
    points_b = np.asarray(points_b, dtype=np.float64)
    best = (None, None, np.inf)
    for start in range(0, len(points_a), chunk):
        block = points_a[start : start + chunk]
        d2 = np.einsum("ij,ij->i", block, block)[:, None] + np.einsum("ij,ij->i", points_b, points_b)[None, :] - 2.0 * block @ points_b.T
        index = int(np.argmin(d2))
        i, j = divmod(index, len(points_b))
        distance = float(np.sqrt(max(d2[i, j], 0.0)))
        if distance < best[2]:
            best = (block[i].copy(), points_b[j].copy(), distance)
    return best


def joint_center(joint, points, distances_to_other=None, ligament_centers=None, units_per_mm=0.001):
    """World centre of a ball joint from world vertex arrays.

    `points` maps object name -> (N, 3) world points (proxy vertices are enough).
    `distances_to_other` maps the `fit` bone's name -> per-point distance to the other
    bone's surface (for sphere_fit); when absent the nearest points to the other
    bone's point set are used. `ligament_centers` maps (label, side) -> world point.
    Returns (center, info) where info holds the method actually used and, for a
    sphere fit, the radius.
    """
    method = joint["method"]
    if method == "ligament" and ligament_centers:
        center = ligament_centers.get((joint["ligament"], joint.get("side", "M")))
        if center is not None:
            return np.asarray(center, dtype=np.float64), {"method": "ligament"}
        method = "contact_mid"
    if method == "sphere_fit":
        fit_name = joint["fit"]
        other = joint["a"] if fit_name == joint["b"] else joint["b"]
        fit_points = np.asarray(points[fit_name], dtype=np.float64)
        near_units = joint.get("near_mm", 6.0) * units_per_mm
        if distances_to_other is not None and fit_name in distances_to_other:
            mask = np.asarray(distances_to_other[fit_name]) <= near_units
        else:
            other_points = np.asarray(points[other], dtype=np.float64)
            mask = _distance_to_set(fit_points, other_points) <= near_units
        if mask.sum() >= 12:
            center, radius = fit_sphere(fit_points[mask])
            return center, {"method": "sphere_fit", "radius": radius, "points": int(mask.sum())}
        method = "contact_mid"
    point_a, point_b, distance = closest_points(points[joint["a"]], points[joint["b"]])
    return 0.5 * (point_a + point_b), {"method": "contact_mid", "gap": distance}


def _distance_to_set(points, targets, chunk=2048):
    out = np.empty(len(points))
    for start in range(0, len(points), chunk):
        block = points[start : start + chunk]
        d2 = np.einsum("ij,ij->i", block, block)[:, None] + np.einsum("ij,ij->i", targets, targets)[None, :] - 2.0 * block @ targets.T
        out[start : start + chunk] = np.sqrt(np.maximum(d2.min(axis=1), 0.0))
    return out


# ---------------------------------------------------------------------------
# The plan


def plan(available, base="feet"):
    """Rig plan for the objects in `available` (an iterable of names).

    Returns a dict with:
      bodies     every bone that is a solver body, base first, then outward along the
                 skeleton so a Gauss-Seidel sweep propagates from the ground up
      fixed      the bodies of the chosen base that exist (empty for base "none")
      anchor     with base "none", the body that gets the soft pose hold (ANCHOR_HOLD)
      followers  {object: body} for bones that ride on a body (only costal cartilage 1,
                 which has no joint of its own)
      joints     BALL_JOINTS whose two bones exist, plus LIMB_BALL_JOINTS per side
      ligament_joints  (a, b) pairs whose two bones exist, on the distal extension where
                 the scan cut the bone short (femur_left_extension-tibia_left)
      welds      (bone, bone_extension) pairs: the extension is a body welded to its bone
      missing    estimated bones the scene lacks (information for the panel)
      base       the base name
    """
    have = set(available)
    if base not in BASES:
        raise ValueError(f"unknown base {base!r}; one of {sorted(BASES)}")
    fixed = [name for name in BASES[base] if name in have]
    if not fixed and base != "none":
        raise ValueError(f"base {base!r} needs one of {BASES[base]} in the scene")
    anchor = ANCHOR_BODY if base == "none" and ANCHOR_BODY in have else None

    ordered = []

    def add(*names):
        for name in names:
            if name in have and name not in ordered:
                ordered.append(name)
                extension = f"{name}{EXTENSION_SUFFIX}"
                if extension in have and extension not in ordered:
                    ordered.append(extension)  # an extension rides right behind its bone

    # Ground up: feet, legs, pelvis, lumbar ... cervical, head, then the cage and arms.
    add(*fixed)
    if anchor:
        add(anchor, *PELVIS)  # the anchor leads the sweep when nothing is fixed
    for stem in ("foot", "fibula", "tibia", "patella", "femur"):
        add(*sided(stem))
    add(*PELVIS)
    add(*reversed(SPINE_TOP_DOWN))  # L5 ... C1
    add(*HEAD)
    add("sternum")
    add(*RIBS)
    for stem in ("clavicula", "scapula", "humerus", "ulna", "radius", "hand"):
        add(*sided(stem))
    bodies = ordered
    followers = {}
    for side in SIDES:
        cartilage = f"costal_cartilage_{side}_1"
        if cartilage in have and f"rib_{side}_1" in have:
            followers[cartilage] = f"rib_{side}_1"
    joints = [dict(joint) for joint in BALL_JOINTS if joint["a"] in have and joint["b"] in have]
    for joint in LIMB_BALL_JOINTS:
        for side in SIDES:
            a, b = f"{joint['a']}_{side}", f"{joint['b']}_{side}"
            if a in have and b in have:
                joints.append({"name": f"{joint['name']}_{side}", "a": distal_name(a, have), "b": distal_name(b, have), "method": "contact_mid"})
    ligament_joints = [
        (distal_name(f"{a}_{side}", have), distal_name(f"{b}_{side}", have))
        for a, b in LIGAMENT_JOINTS
        for side in SIDES
        if f"{a}_{side}" in have and f"{b}_{side}" in have
    ]
    # Welds: an extension is a body fixed to its scanned bone (zero-length links across the
    # overlap, emitted by the export); listed so the rig can check every extension has one.
    welds = [(extension_base(name), name) for name in bodies if extension_base(name) in have]
    missing = [name for name in ESTIMATED_CANDIDATES if name not in have]
    return {
        "base": base,
        "bodies": bodies,
        "fixed": fixed,
        "anchor": anchor,
        "anchor_hold": dict(ANCHOR_HOLD) if anchor else None,
        "followers": followers,
        "joints": joints,
        "ligament_joints": ligament_joints,
        "welds": welds,
        "missing": missing,
    }


def expected_pairs(plan_dict):
    """Adjacent-body pairs the contact graph should contain (a sanity list, not a replacement for it)."""
    have = set(plan_dict["bodies"])
    pairs = set()
    spine = [distal_name(name, have) for name in SPINE_TOP_DOWN if name in have]
    for upper, lower in zip(spine, spine[1:]):
        pairs.add((upper, lower))
    if "sacrum" in have and "vertebrae_L5" in have:
        pairs.add(("vertebrae_L5", "sacrum"))
    for joint in plan_dict["joints"]:
        pairs.add((joint["a"], joint["b"]))
    pairs.update(plan_dict["ligament_joints"])
    for rib in RIBS:
        if rib in have and rib_vertebra(rib) in have:
            pairs.add((rib, rib_vertebra(rib)))
    # A bone and its own extension are welded, never a contact pair.
    pairs = {(a, b) for a, b in pairs if extension_base(a) != b and extension_base(b) != a}
    return sorted(pairs)
