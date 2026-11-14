"""Colour the CT rig's strings by how far the current pose stretches or shortens them.

Every string (muscle, ligament, disc spring) stores its attachment points at the neutral pose
(ct_rig.STRING_PROPERTY). Its length now is the same polyline carried by the bones it hangs
on; strain = now / neutral - 1. Ligaments and disc springs run grey (at rest) -> yellow
(10 % stretched) -> red (30 % and more); slack ones turn blue. Muscles run grey -> green
(10 % shorter, contracted) -> deep green (30 %); lengthened muscles turn purple. The colours
go on the objects (Object colour shading), so the materials are untouched; switching the view
off puts the viewport back on Material colour.
"""

import json

import bpy  # pyright: ignore[reportMissingImports]
import numpy as np

GREY = np.array((0.75, 0.75, 0.75))
YELLOW = np.array((1.0, 0.85, 0.1))
RED = np.array((0.9, 0.05, 0.05))
BLUE = np.array((0.2, 0.45, 1.0))
GREEN = np.array((0.3, 0.9, 0.3))
DEEP_GREEN = np.array((0.0, 0.45, 0.1))
PURPLE = np.array((0.65, 0.25, 0.9))


def _ramp(value, low, high, a, b, c):
    """a at 0, b at `low`, c at `high` and beyond."""
    if value <= low:
        t = value / low if low else 1.0
        return a + (b - a) * t
    t = min((value - low) / (high - low), 1.0)
    return b + (c - b) * t


WHITE = np.array((0.92, 0.92, 0.92))
HEAT_RED = np.array((0.95, 0.05, 0.05))
HEAT_BLUE = np.array((0.05, 0.25, 1.0))


def heat_color(strain, full=0.25):
    """Heat map against the scan: white unchanged, red shorter (contracted), blue longer (stretched)."""
    t = min(abs(strain) / full, 1.0) ** 0.7
    return WHITE + ((HEAT_RED if strain < 0.0 else HEAT_BLUE) - WHITE) * t


def strain_color(kind, strain, scheme="STATUS"):
    if scheme == "HEAT":
        return heat_color(strain)
    if kind == "muscle":
        if strain < 0.0:
            return _ramp(-strain, 0.10, 0.30, GREY, GREEN, DEEP_GREEN)
        return _ramp(strain, 0.10, 0.30, GREY, GREY * 0.5 + PURPLE * 0.5, PURPLE)
    if strain >= 0.0:
        return _ramp(strain, 0.10, 0.30, GREY, YELLOW, RED)
    return _ramp(-strain, 0.10, 0.30, GREY, GREY * 0.5 + BLUE * 0.5, BLUE)


REGIONS = (
    ("neck", ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "capitis", "scalene", "sternocleidomastoid", "hyoid", "levator scapulae", "levator_scapulae", "masseter", "temporalis", "pterygoid")),
    ("ribs", ("rib", "Costotransverse", "Radiate", "costal", "intercostal", "serratus")),
    ("thoracic spine", ("T0", "T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9")),
    ("lumbar spine", ("L1", "L2", "L3", "L4", "L5", "S1", "quadratus", "erector", "transversospinalis", "psoas", "iliopsoas")),
    ("pelvis and hips", ("sacr", "ilio", "pubic", "glute", "piriformis", "femoral head", "iliofemoral", "adductor", "pectineus", "gracilis", "sartorius")),
    ("shoulders and arms", ("scapula", "clavic", "deltoid", "trapezius", "pectoralis", "latissimus", "biceps_brachii", "triceps_brachii", "humer", "coraco", "acromio", "infraspinatus", "supraspinatus", "subscapularis", "teres", "rhomboid")),
    ("legs", ("femoris", "tibia", "fibula", "patell", "knee", "ankle", "soleus", "gastrocnemius", "triceps_surae", "hamstring", "semitend", "semimem", "quadriceps", "foot", "hallucis", "digitorum")),
    ("abdomen", ("oblique", "rectus_abdominis", "transversus")),
)


def _region(name):
    lowered = name.lower()
    for region, words in REGIONS:
        if any(word.lower() in lowered for word in words):
            return region
    return "other"


def _length(points):
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()) if len(points) > 1 else 0.0


def string_strains(scene):
    """[(object, kind, strain)] for every drawn string, from the bones' current matrices."""
    from . import ct_rig

    units = ct_rig._units(scene)  # mm per Blender unit
    deltas = {}

    def delta(bone):
        if bone not in deltas:
            obj = bpy.data.objects.get(bone)
            deltas[bone] = None if obj is None else ct_rig._np_matrix(obj.matrix_world) @ np.linalg.inv(ct_rig.neutral_matrix(obj))
        return deltas[bone]

    found = []
    for name in ct_rig.STRING_COLLECTIONS:
        collection = bpy.data.collections.get(name)
        if collection is None:
            continue
        for obj in collection.objects:
            raw = obj.get(ct_rig.STRING_PROPERTY)
            if not raw:
                continue
            spec = json.loads(raw)
            neutral = np.array([point for _bone, point in spec["points"]], dtype=np.float64) / units
            current = []
            for (bone, _point), rest in zip(spec["points"], neutral):
                matrix = delta(bone)
                current.append(rest if matrix is None else matrix[:3, :3] @ rest + matrix[:3, 3])
            rest_length = _length(neutral)
            if rest_length <= 0.0:
                continue
            found.append((obj, spec.get("kind", "ligament"), _length(np.array(current)) / rest_length - 1.0))
    return found


def _shading_spaces():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                for space in area.spaces:
                    if space.type == "VIEW_3D":
                        yield space


def refresh(scene):
    """Recolour every string for the pose on screen (only while the strain view is on)."""
    if not getattr(scene, "biomechanics_strain_colors", False):
        return None
    summary = {"stretched": [], "contracted": [], "regions": {}}
    for obj, kind, strain in string_strains(scene):
        obj.color = (*strain_color(kind, strain, getattr(scene, "biomechanics_strain_scheme", "STATUS")), 1.0)
        if strain < -0.05:
            summary["contracted"].append((strain, obj.name))
        elif strain > 0.10:
            summary["stretched"].append((strain, obj.name))
        region = _region(obj.name)
        bucket = summary["regions"].setdefault(region, [0, 0, 0])
        bucket[0] += 1
        bucket[1] += int(strain > 0.10)
        bucket[2] += int(strain < -0.05)
    for key in ("stretched", "contracted"):
        summary[key].sort(key=lambda item: -abs(item[0]))
    scene["biomechanics_strain_summary"] = json.dumps({"stretched": summary["stretched"][:12], "contracted": summary["contracted"][:12], "regions": summary["regions"]})
    return summary


def _update(scene, _context):
    for space in _shading_spaces():
        space.shading.color_type = "OBJECT" if scene.biomechanics_strain_colors else "MATERIAL"
    if scene.biomechanics_strain_colors:
        refresh(scene)
    else:
        from . import ct_rig

        for name in ct_rig.STRING_COLLECTIONS:
            collection = bpy.data.collections.get(name)
            for obj in collection.objects if collection else ():
                if obj.data and obj.data.materials:
                    obj.color = obj.data.materials[0].diffuse_color


def draw(layout, scene):
    """Toggle, legend and the most stretched / contracted strings for the pose on screen."""
    box = layout.box()
    box.prop(scene, "biomechanics_strain_colors", toggle=True, icon="COLOR")
    if not scene.biomechanics_strain_colors:
        return
    box.prop(scene, "biomechanics_strain_scheme", expand=True)
    column = box.column(align=True)
    if scene.biomechanics_strain_scheme == "HEAT":
        column.label(text="Against the scan: red shorter, blue stretched, white unchanged (full colour at 25%)")
    else:
        column.label(text="Ligaments: grey rest, yellow +10%, red +30%, blue slack")
        column.label(text="Muscles: green 10% shorter, dark green 30%, purple longer")
    try:
        summary = json.loads(scene.get("biomechanics_strain_summary", "{}"))
    except ValueError:
        summary = {}
    regions = summary.get("regions") or {}
    if regions:
        column.label(text="By area (stretched / shortened of all):")
        for region, (total, stretched, shortened) in sorted(regions.items(), key=lambda kv: -(kv[1][1] + kv[1][2])):
            column.label(text=f"  {region}: {stretched} / {shortened} of {total}")
    for key, title in (("stretched", "Most stretched"), ("contracted", "Most shortened")):
        items = summary.get(key) or []
        if items:
            column.label(text=f"{title}:")
            for strain, name in items[:6]:
                column.label(text=f"  {name}  {strain * 100:+.0f}%")


def _update_scheme(scene, _context):
    refresh(scene)


def register():
    bpy.types.Scene.biomechanics_strain_scheme = bpy.props.EnumProperty(
        name="Colours", items=(("STATUS", "Status", "Ligaments by stretch, muscles by contraction"),
                               ("HEAT", "Heat map", "Every string against the scan: red shorter, blue stretched")),
        default="STATUS", update=_update_scheme)
    bpy.types.Scene.biomechanics_strain_colors = bpy.props.BoolProperty(
        name="Strain Colours",
        description="Colour ligaments by stretch and muscles by contraction for the pose on screen",
        default=False,
        update=_update,
    )


def unregister():
    for prop in ("biomechanics_strain_colors", "biomechanics_strain_scheme"):
        if hasattr(bpy.types.Scene, prop):
            delattr(bpy.types.Scene, prop)
