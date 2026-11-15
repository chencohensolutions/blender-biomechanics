"""Rotation colours: colour every bone by how far it turns between the two Compare poses.

Two ways to measure:
  Total   the bone's whole turn in space (a vertebra high in the spine shows every bend below it)
  Joint   the turn of the bone relative to the bone it hangs on (vertebra on the one below, rib on
          its vertebra, thigh on the hip ...): where the movement really happens
Grey 0, blue 5, green 10, yellow 15, red 20 degrees and more. The colours go on the objects
(Object colour shading); switching off puts back each bone's own colour.
"""

import json
import math
import re

import bpy  # pyright: ignore[reportMissingImports]

_saved = {}

STOPS = ((0.0, (0.88, 0.88, 0.88)), (0.25, (0.2, 0.5, 1.0)), (0.5, (0.1, 0.85, 0.4)), (0.75, (1.0, 0.85, 0.1)), (1.0, (0.95, 0.1, 0.1)))
FULL_DEG = 20.0


def ramp(degrees):
    t = min(max(degrees / FULL_DEG, 0.0), 1.0)
    for (a, c0), (b, c1) in zip(STOPS[:-1], STOPS[1:]):
        if t <= b:
            f = (t - a) / (b - a)
            return tuple(c0[i] + (c1[i] - c0[i]) * f for i in range(3))
    return STOPS[-1][1]


SPINE = ["sacrum"] + [f"vertebrae_L{i}" for i in range(5, 0, -1)] + [f"vertebrae_T{i}" for i in range(12, 0, -1)] + [f"vertebrae_C{i}" for i in range(7, 0, -1)] + ["skull"]


def parent_of(name):
    """The bone `name` hangs on, for joint rotations (None: measured in space)."""
    if name in SPINE[1:]:
        return SPINE[SPINE.index(name) - 1]
    m = re.match(r"^rib_(left|right)_(\d+)$", name)
    if m:
        return f"vertebrae_T{m.group(2)}"
    m = re.match(r"^costal_cartilage_(left|right)_(\d+)$", name)
    if m:
        return f"rib_{m.group(1)}_{m.group(2)}"
    m = re.match(r"^disc_(\w+?)_(\w+)$", name)
    if m:
        return "sacrum" if m.group(2) == "S1" else f"vertebrae_{m.group(2)}"
    side = "left" if name.endswith("_left") else "right" if name.endswith("_right") else None
    table = {"hip": "sacrum", "femur": "hip", "patella": "femur", "tibia": "femur", "fibula": "tibia", "foot": "tibia",
             "clavicula": "sternum", "scapula": "clavicula", "humerus": "scapula", "ulna": "humerus", "radius": "humerus", "hand": "radius"}
    if side:
        stem = name[: -len(side) - 1]
        if stem in table:
            parent = table[stem]
            return parent if parent == "sacrum" or parent == "sternum" else f"{parent}_{side}"
    return {"sternum": "vertebrae_T4", "mandible": "skull", "hyoid": "skull"}.get(name)


def rotations(scene, first, second, mode="JOINT"):
    """[(object, degrees)] for every posed object present in both poses."""
    from . import ct_poses

    out = []
    for obj in ct_poses._objects():
        a, b = ct_poses._matrix(obj, first), ct_poses._matrix(obj, second)
        if a is None or b is None:
            continue
        qa, qb = a.to_quaternion(), b.to_quaternion()
        parent = bpy.data.objects.get(parent_of(obj.name) or "") if mode == "JOINT" else None
        pa = ct_poses._matrix(parent, first) if parent is not None else None
        pb = ct_poses._matrix(parent, second) if parent is not None else None
        if pa is not None and pb is not None:
            qa = pa.to_quaternion().inverted() @ qa
            qb = pb.to_quaternion().inverted() @ qb
        out.append((obj, math.degrees(qa.rotation_difference(qb).angle)))
    return out


def refresh(scene):
    if not getattr(scene, "biomechanics_rotation_colors", False):
        return None
    first, second = scene.biomechanics_pose_a, scene.biomechanics_pose_b
    if not first or not second:
        return None
    rows = rotations(scene, first, second, scene.biomechanics_rotation_mode)
    for obj, degrees in rows:
        _saved.setdefault(obj.name, tuple(obj.color))
        obj.color = (*ramp(degrees), 1.0)
    rows.sort(key=lambda r: -r[1])
    scene["biomechanics_rotation_summary"] = json.dumps([(obj.name, round(d, 1)) for obj, d in rows[:10]])
    return rows


def _restore():
    for name, color in _saved.items():
        obj = bpy.data.objects.get(name)
        if obj is not None:
            obj.color = color
    _saved.clear()


def _update(scene, _context):
    from . import ct_strain_view

    if scene.biomechanics_rotation_colors:
        for space in ct_strain_view._shading_spaces():
            space.shading.type = "SOLID"
            space.shading.color_type = "OBJECT"
        refresh(scene)
    else:
        _restore()
        for space in ct_strain_view._shading_spaces():
            space.shading.color_type = "MATERIAL"


def _update_mode(scene, _context):
    refresh(scene)


def draw(layout, scene):
    box = layout.box()
    box.prop(scene, "biomechanics_rotation_colors", toggle=True, icon="ORIENTATION_GIMBAL")
    if not scene.biomechanics_rotation_colors:
        return
    box.prop(scene, "biomechanics_rotation_mode", expand=True)
    column = box.column(align=True)
    column.label(text=f"{scene.biomechanics_pose_a} -> {scene.biomechanics_pose_b}")
    column.label(text="grey 0, blue 5, green 10, yellow 15, red 20+ deg")
    try:
        rows = json.loads(scene.get("biomechanics_rotation_summary", "[]"))
    except ValueError:
        rows = []
    for name, degrees in rows[:8]:
        column.label(text=f"  {name}  {degrees:.1f} deg")


def register():
    scene = bpy.types.Scene
    scene.biomechanics_rotation_colors = bpy.props.BoolProperty(
        name="Rotation Colours", default=False, update=_update,
        description="Colour every bone by how far it turns between the two Compare poses")
    scene.biomechanics_rotation_mode = bpy.props.EnumProperty(
        name="Measure", default="JOINT", update=_update_mode,
        items=(("JOINT", "Joint", "Turn relative to the bone it hangs on: where the movement happens"),
               ("TOTAL", "Total", "Whole turn in space: includes every bend below the bone")))


def unregister():
    for prop in ("biomechanics_rotation_colors", "biomechanics_rotation_mode"):
        if hasattr(bpy.types.Scene, prop):
            delattr(bpy.types.Scene, prop)
