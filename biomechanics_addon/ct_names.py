"""Name map between the add-on's atlas names and the CT scene (bpy-free).

The add-on was written for a scene with one Original and one Rigid copy of every
bone, named like `L3`, `T05`, `ilium L`, `femur R`, `T05 rib L`, and `strenum`.
The CT scene (`ct_bones.blend`) has a single copy of every bone, in collection
`bones`, named `vertebrae_L3`, `vertebrae_T5`, `hip_left`, `femur_right`,
`rib_left_5`, and `sternum`. That one copy is both the reference and the moving
skeleton: its CT pose is the neutral pose (stored per object, see `ct_rig`).

Atlas code (landmarks, ligament strings) keeps its own names; everything that
touches the CT scene goes through `to_ct` / `to_atlas`.
"""

import re

SIDE_TO_CT = {"L": "left", "R": "right"}
SIDE_TO_ATLAS = {"left": "L", "right": "R"}

CERVICAL = ("C6", "C7")
THORACIC = tuple(f"T{level}" for level in range(1, 13))
LUMBAR = tuple(f"L{level}" for level in range(1, 6))
# Top to bottom, as levels (no prefix): C6 ... L5.
LEVELS = CERVICAL + THORACIC + LUMBAR

FIXED_BASE = ("sacrum", "hip_left", "hip_right", "femur_left", "femur_right")
SPINE = tuple(f"vertebrae_{level}" for level in LEVELS)  # C6 ... L5
RIBS = tuple(f"rib_{side}_{level}" for side in ("left", "right") for level in range(1, 13))
STERNUM = "sternum"
# Bodies of the solver, base first, then the spine bottom-up, the sternum, the ribs.
FREE_BODIES = tuple(reversed(SPINE)) + (STERNUM,) + RIBS
# Bones that ride rigidly on a body instead of being one (not part of the ask).
FOLLOWERS = {
    "clavicula_left": STERNUM,
    "clavicula_right": STERNUM,
    "scapula_left": "vertebrae_T4",
    "scapula_right": "vertebrae_T4",
    "humerus_left": "vertebrae_T4",
    "humerus_right": "vertebrae_T4",
    "costal_cartilage_left_1": "rib_left_1",
    "costal_cartilage_right_1": "rib_right_1",
}

COLLECTION_BONES = "bones"
COLLECTION_ESTIMATED = "bones_estimated"  # atlas bones outside the scan (ct_structure = "estimated")
COLLECTION_DISCS = "discs"
COLLECTION_MUSCLES = "muscles"
COLLECTION_CARTILAGE = "cartilage"

_ATLAS_VERTEBRA = re.compile(r"^([CTL])0*(\d+)$")
_ATLAS_RIB = re.compile(r"^T0*(\d+) rib ([LR])$")
_ATLAS_CARTILAGE = re.compile(r"^T0*(\d+) cartilage ([LR])$")
_ATLAS_SIDED = re.compile(r"^(ilium|femur|clavicle|scapula|humerus|radius|ulna|hand|patella|tibia|fibula|foot) ([LR])$")
_CT_VERTEBRA = re.compile(r"^vertebrae_([CTL])(\d+)$")
_CT_RIB = re.compile(r"^rib_(left|right)_(\d+)$")
_CT_CARTILAGE = re.compile(r"^costal_cartilage_(left|right)_(\d+)$")
_CT_SIDED = re.compile(r"^(hip|femur|clavicula|scapula|humerus|radius|ulna|hand|patella|tibia|fibula|foot)_(left|right)$")
_CT_DISC = re.compile(r"^disc_([CTL]\d+)_([CTLS]\d+)$")

_SIDED_TO_CT = {
    "ilium": "hip",
    "femur": "femur",
    "clavicle": "clavicula",
    "scapula": "scapula",
    "humerus": "humerus",
    **{stem: stem for stem in ("radius", "ulna", "hand", "patella", "tibia", "fibula", "foot")},
}
UNSIDED = ("skull", "mandible", "hyoid")
_SIDED_TO_ATLAS = {value: key for key, value in _SIDED_TO_CT.items()}


def atlas_level(level):
    """CT level ("T5", "L3", "C7") -> atlas vertebra name ("T05", "L3", "C7")."""
    return f"T{int(level[1:]):02d}" if level[0] == "T" else level


def to_ct(name):
    """Atlas bone name -> CT object name, or None when the CT scene has no such bone."""
    if name in ("strenum", "sternum"):
        return STERNUM
    if name == "sacrum" or name in UNSIDED:
        return name
    match = _ATLAS_VERTEBRA.match(name)
    if match:
        return f"vertebrae_{match.group(1)}{int(match.group(2))}"
    match = _ATLAS_RIB.match(name)
    if match:
        return f"rib_{SIDE_TO_CT[match.group(2)]}_{int(match.group(1))}"
    match = _ATLAS_CARTILAGE.match(name)
    if match:
        return f"costal_cartilage_{SIDE_TO_CT[match.group(2)]}_{int(match.group(1))}"
    match = _ATLAS_SIDED.match(name)
    if match:
        return f"{_SIDED_TO_CT[match.group(1)]}_{SIDE_TO_CT[match.group(2)]}"
    return None


def to_atlas(name):
    """CT object name -> atlas bone name, or None when the atlas has no name for it."""
    if name == STERNUM:
        return "strenum"  # the atlas keeps the old scene's spelling
    if name == "sacrum" or name in UNSIDED:
        return name
    match = _CT_VERTEBRA.match(name)
    if match:
        return atlas_level(f"{match.group(1)}{match.group(2)}")
    match = _CT_RIB.match(name)
    if match:
        return f"T{int(match.group(2)):02d} rib {SIDE_TO_ATLAS[match.group(1)]}"
    match = _CT_CARTILAGE.match(name)
    if match:
        return f"T{int(match.group(2)):02d} cartilage {SIDE_TO_ATLAS[match.group(1)]}"
    match = _CT_SIDED.match(name)
    if match:
        return f"{_SIDED_TO_ATLAS[match.group(1)]} {SIDE_TO_ATLAS[match.group(2)]}"
    return None


def disc_neighbors(disc_name):
    """`disc_L4_L5` -> ("vertebrae_L4", "vertebrae_L5"); `disc_L5_S1` -> ("vertebrae_L5", "sacrum")."""
    match = _CT_DISC.match(disc_name)
    if not match:
        return None
    upper, lower = match.group(1), match.group(2)
    return f"vertebrae_{upper}", ("sacrum" if lower.startswith("S") else f"vertebrae_{lower}")


def muscle_side(name):
    """`erector_spinae_left` -> ("erector_spinae", "left"); unsided names get side ""."""
    for side in ("left", "right"):
        if name.endswith(f"_{side}"):
            return name[: -len(side) - 1], side
    return name, ""


def rib_vertebra(rib_name):
    """`rib_left_5` -> `vertebrae_T5`."""
    match = _CT_RIB.match(rib_name)
    return f"vertebrae_T{int(match.group(2))}" if match else None


def is_ct_bone_set(names):
    """True when a set of object names looks like the CT skeleton."""
    names = set(names)
    return "sacrum" in names and sum(1 for name in SPINE if name in names) >= 10
