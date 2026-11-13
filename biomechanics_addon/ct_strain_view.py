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


def strain_color(kind, strain):
    if kind == "muscle":
        if strain < 0.0:
            return _ramp(-strain, 0.10, 0.30, GREY, GREEN, DEEP_GREEN)
        return _ramp(strain, 0.10, 0.30, GREY, GREY * 0.5 + PURPLE * 0.5, PURPLE)
    if strain >= 0.0:
        return _ramp(strain, 0.10, 0.30, GREY, YELLOW, RED)
    return _ramp(-strain, 0.10, 0.30, GREY, GREY * 0.5 + BLUE * 0.5, BLUE)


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
    summary = {"stretched": [], "contracted": []}
    for obj, kind, strain in string_strains(scene):
        obj.color = (*strain_color(kind, strain), 1.0)
        if kind == "muscle" and strain < -0.05:
            summary["contracted"].append((strain, obj.name))
        elif kind != "muscle" and strain > 0.10:
            summary["stretched"].append((strain, obj.name))
    for key in summary:
        summary[key].sort(key=lambda item: -abs(item[0]))
    scene["biomechanics_strain_summary"] = json.dumps({key: value[:12] for key, value in summary.items()})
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
    column = box.column(align=True)
    column.label(text="Ligaments: grey rest, yellow +10%, red +30%, blue slack")
    column.label(text="Muscles: green 10% shorter, dark green 30%, purple longer")
    try:
        summary = json.loads(scene.get("biomechanics_strain_summary", "{}"))
    except ValueError:
        summary = {}
    for key, title in (("stretched", "Most stretched"), ("contracted", "Most contracted")):
        items = summary.get(key) or []
        if items:
            column.label(text=f"{title}:")
            for strain, name in items[:6]:
                column.label(text=f"  {name}  {strain * 100:+.0f}%")


def register():
    bpy.types.Scene.biomechanics_strain_colors = bpy.props.BoolProperty(
        name="Strain Colours",
        description="Colour ligaments by stretch and muscles by contraction for the pose on screen",
        default=False,
        update=_update,
    )


def unregister():
    if hasattr(bpy.types.Scene, "biomechanics_strain_colors"):
        del bpy.types.Scene.biomechanics_strain_colors
