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
import gpu  # pyright: ignore[reportMissingImports]
import numpy as np
from gpu_extras.batch import batch_for_shader  # pyright: ignore[reportMissingImports]
from mathutils import Matrix  # pyright: ignore[reportMissingImports]

_saved = {}
_axes = []  # [(point, direction, degrees, colour, radius)] for the overlay
_handle = None
MIN_AXIS_DEG = 2.0
TOP_AXES = 8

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


def screw_axis(D):
    """(point on the axis, unit direction, degrees) of the rigid motion D (4x4): the rotation axis
    of D placed where the motion is a pure turn (plus a slide along the axis)."""
    R, t = D[:3, :3], D[:3, 3]
    angle = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0)))
    if angle < 1e-6:
        return None
    u = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * math.sin(angle))
    u /= np.linalg.norm(u)
    t_perp = t - (t @ u) * u
    point, *_ = np.linalg.lstsq(np.eye(3) - R, t_perp, rcond=None)
    return point, u, math.degrees(angle)


def _np(m):
    return np.array(m, dtype=np.float64)


def motions(scene, first, second, mode="JOINT"):
    """[(object, 4x4 world motion)] from pose `first` to `second`; JOINT: with its parent held still."""
    from . import ct_poses

    out = []
    for obj in ct_poses._objects():
        a, b = ct_poses._matrix(obj, first), ct_poses._matrix(obj, second)
        if a is None or b is None:
            continue
        start = _np(a)
        parent = bpy.data.objects.get(parent_of(obj.name) or "") if mode == "JOINT" else None
        if parent is not None:
            pa, pb = ct_poses._matrix(parent, first), ct_poses._matrix(parent, second)
            if pa is not None and pb is not None:
                start = _np(pb) @ np.linalg.inv(_np(pa)) @ start  # carried along by its parent
        out.append((obj, _np(b) @ np.linalg.inv(start)))
    return out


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
    _axes.clear()
    if getattr(scene, "biomechanics_rotation_axes", True):
        from . import ct_rig

        # selected bones only; with none selected, the bones that turn most (else it is a hairball)
        selected = {o.name for o in bpy.context.selected_objects}
        chosen = [(obj, D) for obj, D in motions(scene, first, second, scene.biomechanics_rotation_mode)]
        if any(obj.name in selected for obj, _D in chosen):
            chosen = [(obj, D) for obj, D in chosen if obj.name in selected]
        else:
            angle = lambda D: math.acos(max(-1.0, min(1.0, (np.trace(D[:3, :3]) - 1.0) / 2.0)))  # noqa: E731
            chosen = sorted(chosen, key=lambda item: -angle(item[1]))[:TOP_AXES]
        for obj, D in chosen:
            axis = screw_axis(D)
            if axis is None or axis[2] < MIN_AXIS_DEG:
                continue
            point, u, degrees = axis
            # put the drawn axis next to the bone: the axis point nearest the bone's centre now
            corners = np.array([obj.matrix_world @ __import__("mathutils").Vector(c) for c in obj.bound_box])
            centre = corners.mean(0)
            point = point + ((centre - point) @ u) * u
            size = float(np.linalg.norm(corners.max(0) - corners.min(0)))
            _axes.append((point, u, degrees, ramp(degrees), max(0.012, min(0.05, 0.25 * size))))
    _tag_redraw()
    rows.sort(key=lambda r: -r[1])
    scene["biomechanics_rotation_summary"] = json.dumps([(obj.name, round(d, 1)) for obj, d in rows[:10]])
    return rows


def _tag_redraw():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _draw_axes():
    """Each turning bone: its rotation axis through the centre of rotation (a line), a ring around
    it and an arrowhead on the ring showing the direction of the turn (right-hand rule)."""
    if not _axes:
        return
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.depth_test_set("NONE")
    gpu.state.blend_set("ALPHA")
    gpu.state.line_width_set(4.0)
    try:
        for point, u, degrees, colour, radius in _axes:
            helper = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            e1 = np.cross(u, helper)
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(u, e1)
            lines = [tuple(point - u * radius * 1.8), tuple(point + u * radius * 1.8)]
            # ring: an arc of 300 deg plus an arrowhead at its end pointing along the turn
            n = 40
            arc = [point + radius * (math.cos(a) * e1 + math.sin(a) * e2) for a in np.linspace(0.0, math.radians(300), n)]
            for p0, p1 in zip(arc[:-1], arc[1:]):
                lines += [tuple(p0), tuple(p1)]
            tip = arc[-1]
            tangent = -math.sin(math.radians(300)) * e1 + math.cos(math.radians(300)) * e2
            outward = tip - point
            outward /= np.linalg.norm(outward)
            for side in (outward, -outward):
                lines += [tuple(tip), tuple(tip - tangent * radius * 0.45 + side * radius * 0.25)]
            batch = batch_for_shader(shader, "LINES", {"pos": lines})
            shader.bind()
            shader.uniform_float("color", (*colour, 0.95))
            batch.draw(shader)
            # centre of rotation: a small white star
            r = radius * 0.35
            star = []
            for axis in (e1, e2, u):
                star += [tuple(point - axis * r), tuple(point + axis * r)]
            shader.uniform_float("color", (1.0, 1.0, 1.0, 1.0))
            batch_for_shader(shader, "LINES", {"pos": star}).draw(shader)
    finally:
        gpu.state.line_width_set(1.0)
        gpu.state.point_size_set(1.0)
        gpu.state.blend_set("NONE")
        gpu.state.depth_test_set("LESS_EQUAL")


def _set_overlay(on):
    global _handle
    if on and _handle is None:
        _handle = bpy.types.SpaceView3D.draw_handler_add(_draw_axes, (), "WINDOW", "POST_VIEW")
    elif not on and _handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handle, "WINDOW")
        _handle = None
    _tag_redraw()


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
        _set_overlay(True)
        refresh(scene)
    else:
        _restore()
        _axes.clear()
        _set_overlay(False)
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
    box.prop(scene, "biomechanics_rotation_axes")
    if scene.biomechanics_rotation_axes:
        box.label(text="line = rotation axis, white star = centre, arrow = direction (right hand)", icon="INFO")
        box.label(text=f"Selected bones, or the {TOP_AXES} that turn most. Reselect, then toggle to update")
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
    scene.biomechanics_rotation_axes = bpy.props.BoolProperty(
        name="Show axes and centres", default=True, update=_update_mode,
        description="Draw each turning bone's rotation axis through its centre of rotation, with an arrow for the direction")
    scene.biomechanics_rotation_colors = bpy.props.BoolProperty(
        name="Rotation Colours", default=False, update=_update,
        description="Colour every bone by how far it turns between the two Compare poses")
    scene.biomechanics_rotation_mode = bpy.props.EnumProperty(
        name="Measure", default="JOINT", update=_update_mode,
        items=(("JOINT", "Joint", "Turn relative to the bone it hangs on: where the movement happens"),
               ("TOTAL", "Total", "Whole turn in space: includes every bend below the bone")))


def unregister():
    _set_overlay(False)
    for prop in ("biomechanics_rotation_colors", "biomechanics_rotation_mode", "biomechanics_rotation_axes"):
        if hasattr(bpy.types.Scene, prop):
            delattr(bpy.types.Scene, prop)
