"""Movement heat map: colour every spot of every bone by how far it travels in the animation.

For each vertex the largest distance from where it starts (first frame) over the whole animation
is measured. "Whole model" (default) first takes out the body's overall shift and tilt (the rigid
move that best lays the whole skeleton back on its first frame); "Space / pin" measures it as seen
on screen, relative to the pinned point when one is pinned. Blue = still,
then cyan, green, yellow, red = moves the most (the scale's top is the 98th percentile so a few
fast spots do not wash the rest out). The colours go in a "Movement" colour attribute on each
mesh and the viewport switches to Attribute colours; switching off puts Material colours back.

The bone matrices are read straight from the keyframes (no frame changes), every `step` frames.
"""

import bpy  # pyright: ignore[reportMissingImports]
import numpy as np
from mathutils import Quaternion  # pyright: ignore[reportMissingImports]

ATTRIBUTE = "Movement"
STOPS = ((0.0, (0.05, 0.1, 0.55)), (0.25, (0.0, 0.6, 1.0)), (0.5, (0.1, 0.85, 0.3)), (0.75, (1.0, 0.85, 0.05)), (1.0, (0.9, 0.05, 0.05)))
_result = {}  # "top_mm", "frames", "bones": [(name, max mm)] most moving first


def ramp(t):
    t = np.clip(t, 0.0, 1.0)
    xs = np.array([s[0] for s in STOPS])
    cols = np.array([s[1] for s in STOPS])
    return np.stack([np.interp(t, xs, cols[:, c]) for c in range(3)], axis=-1)


def _objects():
    from . import ct_rig

    return ct_rig.neutral_objects()


def _fcurve_matrix(obj, frame):
    """The object's keyed (raw) world matrix at `frame`, or None when it is not animated."""
    action = obj.animation_data.action if obj.animation_data is not None else None
    if action is None:
        return None
    loc = list(obj.location)
    quat = list(obj.rotation_quaternion)
    found = False
    for fc in _fcurves(action, obj):
        if fc.data_path == "location":
            loc[fc.array_index] = fc.evaluate(frame)
            found = True
        elif fc.data_path == "rotation_quaternion":
            quat[fc.array_index] = fc.evaluate(frame)
            found = True
    if not found:
        return None
    m = np.eye(4)
    m[:3, :3] = np.array(Quaternion(quat).normalized().to_matrix()) @ np.diag(list(obj.scale))
    m[:3, 3] = loc
    return m


def _fcurves(action, obj):
    curves = getattr(action, "fcurves", None)
    if curves is not None:
        try:
            return list(curves)
        except TypeError:
            pass
    # layered actions (Blender 4.4+): the channelbag of this object's slot
    out = []
    slot = getattr(obj.animation_data, "action_slot", None)
    for layer in getattr(action, "layers", []):
        for strip in layer.strips:
            bag = strip.channelbag(slot) if slot is not None else None
            if bag is not None:
                out.extend(bag.fcurves)
    return out


def _np(matrix):
    return np.array([list(row) for row in matrix], dtype=np.float64)


def _kabsch(source, target):
    """Rigid 4x4 that best moves points `source` onto `target` (least squares)."""
    cs, ct = source.mean(0), target.mean(0)
    u, _s, vt = np.linalg.svd((source - cs).T @ (target - ct))
    sign = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1.0, 1.0, sign]) @ u.T
    m = np.eye(4)
    m[:3, :3] = rotation
    m[:3, 3] = ct - rotation @ cs
    return m


def _whole_model_views(objects, frames, raw, per_object=400):
    """Per frame, the rigid move that best lays the whole skeleton back on its first frame: what is
    left over is movement relative to the whole model (the body's overall shift and tilt removed).
    Every object counts by its size (a sample of its vertices, as many as its share allows)."""
    total = sum(len(obj.data.vertices) for obj in objects) or 1
    samples = []
    for obj in objects:
        count = len(obj.data.vertices)
        if count == 0:
            continue
        take = max(4, int(per_object * len(objects) * count / total))
        co = np.empty(count * 3, dtype=np.float32)
        obj.data.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)[:: max(1, count // take)].astype(np.float64)
        samples.append((obj, co))

    def world(frame):
        return np.concatenate([co @ raw(obj, frame)[:3, :3].T + raw(obj, frame)[:3, 3] for obj, co in samples])

    first = world(frames[0])
    return [_kabsch(world(frame), first) for frame in frames]


def compute(scene, step=4):
    """Per object: max displacement (metres) of each vertex from the first frame. Returns {name: array}."""
    from . import ct_pin

    objects = list(_objects())
    frames = list(range(scene.frame_start, scene.frame_end + 1, step))
    if frames[-1] != scene.frame_end:
        frames.append(scene.frame_end)
    static = {obj.name: _np(ct_pin.raw_matrix(obj)) for obj in objects}

    def raw(obj, frame):
        m = _fcurve_matrix(obj, frame)
        return static[obj.name] if m is None else m

    if getattr(scene, "biomechanics_motion_heat_frame", "MODEL") == "MODEL":
        views = _whole_model_views(objects, frames, raw)
    else:
        pin = ct_pin.pin_info() if ct_pin.active(scene) else None
        pinned = bpy.data.objects.get(pin["bone"]) if pin else None
        views = [ct_pin.correction(raw(pinned, frame), scene) if pinned is not None else np.eye(4) for frame in frames]
    out = {}
    for obj in objects:
        co = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
        obj.data.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        first = None
        best = np.zeros(len(co), dtype=np.float32)
        for frame, view in zip(frames, views):
            m = view @ raw(obj, frame)
            if first is None:
                first = m
                continue
            d = m - first
            moved = co @ d[:3, :3].T.astype(np.float32) + d[:3, 3].astype(np.float32)
            np.maximum(best, np.einsum("ij,ij->i", moved, moved), out=best)
        out[obj.name] = np.sqrt(best)
    return out, len(frames)


def show(scene):
    from . import ct_rig, ct_strain_view

    moves, frame_count = compute(scene)
    units = 1000.0 * scene.unit_settings.scale_length  # metres -> mm when the scene is in metres
    everything = np.concatenate(list(moves.values())) if moves else np.zeros(1)
    top = float(np.percentile(everything, 98)) or 1e-9
    bones = []
    for obj in _objects():
        d = moves.get(obj.name)
        if d is None or len(d) == 0:
            continue
        colours = np.ones((len(d), 4), dtype=np.float32)
        colours[:, :3] = ramp(d / top)
        mesh = obj.data
        attr = mesh.color_attributes.get(ATTRIBUTE)
        if attr is None or attr.domain != "POINT" or attr.data_type != "FLOAT_COLOR":
            if attr is not None:
                mesh.color_attributes.remove(attr)
            attr = mesh.color_attributes.new(ATTRIBUTE, "FLOAT_COLOR", "POINT")
        attr.data.foreach_set("color", colours.ravel())
        mesh.color_attributes.active_color = attr
        mesh.update()
        if obj.name in ct_rig.bone_objects():
            bones.append((obj.name, float(np.median(d)) * units, float(d.max()) * units))
    bones.sort(key=lambda row: -row[1])
    _result.update(top_mm=top * units, frames=frame_count, bones=bones)
    for space in ct_strain_view._shading_spaces():
        space.shading.type = "SOLID"
        space.shading.color_type = "VERTEX"
    return _result


def hide(scene):
    from . import ct_strain_view

    for space in ct_strain_view._shading_spaces():
        if space.shading.color_type == "VERTEX":
            space.shading.color_type = "MATERIAL"
    _result.clear()


def _update(scene, _context):
    if scene.biomechanics_motion_heat:
        show(scene)
    else:
        hide(scene)


def _update_frame(scene, _context):
    if scene.biomechanics_motion_heat:
        show(scene)


class BIOMECHANICS_OT_motion_heat_refresh(bpy.types.Operator):
    """Measure the animation again (after a new animation or a new pin)"""

    bl_idname = "biomechanics.motion_heat_refresh"
    bl_label = "Measure Again"

    def execute(self, context):
        show(context.scene)
        return {"FINISHED"}


def draw(layout, scene):
    box = layout.box()
    row = box.row(align=True)
    row.prop(scene, "biomechanics_motion_heat", toggle=True, icon="MOD_DYNAMICPAINT")
    if not scene.biomechanics_motion_heat:
        box.prop(scene, "biomechanics_motion_heat_frame", expand=True)
        return
    box.prop(scene, "biomechanics_motion_heat_frame", expand=True)
    row.operator(BIOMECHANICS_OT_motion_heat_refresh.bl_idname, text="", icon="FILE_REFRESH")
    if _result:
        top = _result["top_mm"]
        box.label(text=f"blue 0  cyan {top * 0.25:.0f}  green {top * 0.5:.0f}  yellow {top * 0.75:.0f}  red {top:.0f}+ mm")
        column = box.column(align=True)
        column.label(text="Moves most (median / max mm):")
        for name, median, peak in _result["bones"][:5]:
            column.label(text=f"  {name}  {median:.0f} / {peak:.0f}")
        column.label(text="Most stable:")
        for name, median, peak in _result["bones"][-5:][::-1]:
            column.label(text=f"  {name}  {median:.0f} / {peak:.0f}")


def register():
    bpy.utils.register_class(BIOMECHANICS_OT_motion_heat_refresh)
    bpy.types.Scene.biomechanics_motion_heat_frame = bpy.props.EnumProperty(
        name="Relative to", default="MODEL", update=_update_frame,
        items=(("MODEL", "Whole model", "The body's overall shift and tilt are taken out: only how the parts move against the whole skeleton"),
               ("SCREEN", "Space / pin", "Movement in space as on screen (relative to the pinned point when one is pinned)")))
    bpy.types.Scene.biomechanics_motion_heat = bpy.props.BoolProperty(
        name="Movement Heat Map", default=False, update=_update,
        description="Colour every spot of every bone by how far it travels in the animation (relative to the pinned point when one is pinned): blue still, red moves most")


def unregister():
    for name in ("biomechanics_motion_heat", "biomechanics_motion_heat_frame"):
        if hasattr(bpy.types.Scene, name):
            delattr(bpy.types.Scene, name)
    try:
        bpy.utils.unregister_class(BIOMECHANICS_OT_motion_heat_refresh)
    except RuntimeError:
        pass
