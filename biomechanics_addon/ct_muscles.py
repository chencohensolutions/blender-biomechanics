"""How each CT muscle mesh becomes strings (bpy-free).

The CT scene has one mesh per muscle group and side (`erector_spinae_left`).
Attachment patches come from where the mesh touches bone (`ct_geometry`); this
table says how the patches are joined:

- "segmental": patch to patch along the muscle's long axis, each to the next
  `fan` bones (columns of short fascicles: erector spinae, transversospinalis).
- "converge": every patch to the nearest patch on an insertion bone (a muscle
  that fans out from one insertion, or runs between two attachment regions).

`fallback` names an atlas landmark (atlas bone name with `{side}`, landmark key)
used when the insertion bone has no contact patch because the tendon is not in
the scan; without one, the insertion bone's point nearest the muscle is used.
Either way the string is flagged for review in muscle_attachments_ct.json.
Bones are CT names with `{side}` for the muscle's side.
"""

MUSCLES = {
    "erector_spinae": {"pattern": "segmental", "fan": 3, "group": "erector_spinae"},
    "transversospinalis": {"pattern": "segmental", "fan": 2, "group": "transversospinalis"},
    "prevertebral": {"pattern": "segmental", "fan": 2, "group": "deep_back"},
    "quadratus_lumborum": {"pattern": "converge", "insertion": ["hip_{side}"], "group": "deep_back"},
    "iliopsoas": {
        "pattern": "converge",
        "insertion": ["femur_{side}", "femur_{side}_extension"],
        "fallback": ("femur {side}", "lesser_trochanter"),
        "group": "hip_flexor",
    },
    "rectus_abdominis": {"pattern": "converge", "insertion": ["hip_{side}"], "group": "abdominal"},
    "external_oblique": {"pattern": "converge", "insertion": ["hip_{side}"], "group": "abdominal"},
    "internal_oblique": {"pattern": "converge", "insertion": ["hip_{side}"], "group": "abdominal"},
    "gluteus_maximus": {
        "pattern": "converge",
        "insertion": ["femur_{side}", "femur_{side}_extension"],
        "fallback": ("femur {side}", "gluteal_tuberosity"),
        "group": "gluteal",
    },
    "gluteus_medius": {
        "pattern": "converge",
        "insertion": ["femur_{side}", "femur_{side}_extension"],
        "fallback": ("femur {side}", "greater_trochanter"),
        "group": "gluteal",
    },
    "gluteus_minimus": {
        "pattern": "converge",
        "insertion": ["femur_{side}", "femur_{side}_extension"],
        "fallback": ("femur {side}", "trochanter_anterior"),
        "group": "gluteal",
    },
    "latissimus_dorsi": {"pattern": "converge", "insertion": ["humerus_{side}", "humerus_{side}_extension"], "group": "shoulder"},
    "pectoralis_major": {"pattern": "converge", "insertion": ["humerus_{side}", "humerus_{side}_extension"], "group": "shoulder"},
    # The trapezius and levator scapulae meshes lie on the ribs without attaching to them.
    "trapezius": {"pattern": "converge", "insertion": ["clavicula_{side}", "scapula_{side}"], "group": "shoulder", "exclude": ["rib_"],
                  # the scan cuts the upper trapezius, and its thoracic origin is an aponeurosis over the
                  # spinous processes: reach the vertebrae within 12 mm and add the Z-Anatomy origins (occiput)
                  "reach": {"prefix": "vertebrae_", "mm": 12.0}, "atlas_origins": True},
    "serratus_anterior": {"pattern": "converge", "insertion": ["scapula_{side}"], "group": "shoulder"},
    "levator_scapulae": {"pattern": "converge", "insertion": ["scapula_{side}"], "group": "shoulder", "exclude": ["rib_"],
                         "atlas_origins": True},  # C1-C4 transverse processes (estimated bones), above the scan
    "sternocleidomastoid": {"pattern": "converge", "insertion": ["sternum", "clavicula_{side}"], "group": "neck", "origin_fallback": False},  # mastoid not in the scan
    "anterior_scalene": {"pattern": "converge", "insertion": ["rib_{side}_1"], "group": "neck"},
    "middle_scalene": {"pattern": "converge", "insertion": ["rib_{side}_1"], "group": "neck"},
    "posterior_scalene": {"pattern": "converge", "insertion": ["rib_{side}_2"], "group": "neck"},
}

GROUP_COLORS = {
    "erector_spinae": (0.85, 0.2, 0.2, 1.0),
    "transversospinalis": (0.95, 0.55, 0.15, 1.0),
    "deep_back": (0.75, 0.6, 0.3, 1.0),
    "abdominal": (0.95, 0.85, 0.2, 1.0),
    "hip_flexor": (0.3, 0.8, 0.35, 1.0),
    "gluteal": (0.25, 0.5, 0.95, 1.0),
    "shoulder": (0.8, 0.4, 0.8, 1.0),
    "neck": (0.6, 0.9, 0.6, 1.0),
    "atlas_limb": (0.85, 0.45, 0.65, 1.0),  # Z-Anatomy muscles on the limbs, head, and girdles
}


# Z-Anatomy muscle names (lower case, parts and heads folded into their muscle, as
# tools/ct/map_atlas_strings.py core_name does) whose attachment regions stand in for the
# ends a CT muscle mesh does not reach (tendons are not in the scan).
ATLAS_NAMES = {
    "iliopsoas": ("iliopsoas", "iliacus", "psoas major"),
    "gluteus_maximus": ("gluteus maximus",),
    "gluteus_medius": ("gluteus medius",),
    "gluteus_minimus": ("gluteus minimus",),
    "latissimus_dorsi": ("latissimus dorsi",),
    "pectoralis_major": ("pectoralis major",),
    "serratus_anterior": ("serratus anterior",),
    "levator_scapulae": ("levator scapulae",),
    "rectus_abdominis": ("rectus abdominis",),
    "external_oblique": ("external abdominal oblique",),
    "internal_oblique": ("internal abdominal oblique",),
    "anterior_scalene": ("scalenus anterior",),
    "middle_scalene": ("scalenus medius",),
    "posterior_scalene": ("scalenus posterior",),
    "sternocleidomastoid": ("sternocleidomastoid",),
    "trapezius": ("trapezius",),
    "erector_spinae": ("erector spinae", "iliocostalis colli", "longissimus thoracis", "spinalis capitis"),
}


def config_for(muscle_key, side):
    """The table entry with `{side}` filled in; unknown muscles get a plain segmental pattern."""
    entry = dict(MUSCLES.get(muscle_key, {"pattern": "segmental", "fan": 2, "group": "deep_back"}))
    entry["insertion"] = [bone.format(side=side) for bone in entry.get("insertion", [])]
    entry["atlas_names"] = ATLAS_NAMES.get(muscle_key, ())
    if "fallback" in entry:
        bone, landmark = entry["fallback"]
        entry["fallback"] = (bone.format(side={"left": "L", "right": "R"}.get(side, side)), landmark)
    return entry
