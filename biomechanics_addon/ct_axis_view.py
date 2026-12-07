"""View along a vertebra's axes: Play-tab buttons that turn the 3D view to look at the active bone
straight from its front, back, left, right, top or bottom, along the bone's own anatomical axes
(the left from anatomical_frames.json, the up from its discs: the rig's frames, not the object's
local axes), centred on the bone where it sits now. "Joint axis" looks down the helical axis of the
bone's joint between the Scan pose and now (the bone's move with the one below held still); that
axis can sit well away from the disc, so the view is centred on the axis point nearest the disc.
"""

import bpy  # pyright: ignore[reportMissingImports]
import numpy as np
from mathutils import Matrix, Vector  # pyright: ignore[reportMissingImports]

SCAN = "Scan"
SIDES = (
    ("FRONT", "Front", "Look at the vertebra from its front, along its own back axis", "AXIS_FRONT"),
    ("BACK", "Back", "Look at the vertebra from behind, along its own front axis", "AXIS_FRONT"),
    ("LEFT", "Left", "Look at the vertebra from its left side, along its own left-right axis", "AXIS_SIDE"),
    ("RIGHT", "Right", "Look at the vertebra from its right side, along its own left-right axis", "AXIS_SIDE"),
    ("TOP", "Top", "Look down on the vertebra along its own up axis (its front at the top)", "AXIS_TOP"),
    ("BOTTOM", "Bottom", "Look up at the vertebra along its own up axis (radiology view: its left on the right)", "AXIS_TOP"),
    ("JOINT", "Joint axis", "Look down the helical axis of the vertebra's joint between the Scan pose and now (the vertebra's turn on the one below)", "ORIENTATION_GIMBAL"),
)
_state = {"side": "FRONT", "bone": None, "text": ""}


def _np(matrix):
    return np.array([list(row) for row in matrix], dtype=np.float64)


def _bone_name(obj, rig):
    """The rig bone an object stands for (a disc: the vertebra above it); None when it is not one."""
    from . import movement_math as mm

    if obj is None:
        return None
    if obj.name in rig.frame:
        return obj.name
    m = mm.DISC_RE.match(obj.name)
    if m and "vertebrae_" + m.group(1) in rig.frame:
        return "vertebrae_" + m.group(1)
    return None


def _rig(scene):
    from . import ct_movement

    return ct_movement.static(scene)["rig"]


def current_bone(context, build=True):
    """The bone the view buttons work on: the active object, else the one last viewed. With
    build=False (panel drawing) the rig is not built when it is not cached yet: spine bones only."""
    from . import ct_movement, movement_math as mm

    rig = ct_movement._static.get("rig")
    if rig is None and build:
        try:
            rig = _rig(context.scene)
        except Exception:  # noqa: BLE001 - no CT rig in this scene
            return None
    if rig is None:
        class _Spine:
            frame = set(mm.SPINE)

        rig = _Spine
    return _bone_name(context.active_object, rig) or (_state["bone"] if _state["bone"] in rig.frame else None)


def _scan_matrix(obj):
    from . import ct_poses, ct_rig

    saved = ct_poses._matrix(obj, SCAN)
    return _np(saved) if saved is not None else np.asarray(ct_rig.neutral_matrix(obj), dtype=np.float64)


def view_for(scene, name, side):
    """(viewport rotation 3x3, centre, message) to look at bone `name` from `side`."""
    from . import movement_math as mm

    rig = _rig(scene)
    obj = bpy.data.objects[name]
    now = _np(obj.matrix_world)
    if side != "JOINT":
        left, back, up = (mm.pure_rotation(now) @ rig.frame[name]).T
        return mm.view_basis(left, back, up, side), mm.apply(now, rig.centroid[name]), ""
    parent = rig.parent.get(name)
    parent_obj = bpy.data.objects.get(parent) if parent else None
    if parent_obj is not None:
        parent_now = _np(parent_obj.matrix_world)
        screw = mm.joint_screw(_scan_matrix(obj), now, _scan_matrix(parent_obj), parent_now)
        axes = mm.pure_rotation(parent_now) @ rig.frame[parent]
    else:
        screw = mm.joint_screw(_scan_matrix(obj), now)
        axes = mm.pure_rotation(now) @ rig.frame[name]
    if screw is None or screw[2] < 0.05:
        raise ValueError(f"{mm.short(name)} has not turned on {mm.short(parent) if parent else 'the bed'} since {SCAN}")
    point, direction, degrees, slide = screw
    disc = mm.apply(now, rig.centre[name])  # the joint centre (the disc below it) where it is now
    centre = point + ((disc - point) @ direction) * direction  # the axis point nearest the disc
    up = axes[:, 2] if abs(axes[:, 2] @ direction) < 0.9 else -axes[:, 1]
    away = float(np.linalg.norm(centre - disc)) * rig.mm
    on = f" on {mm.short(parent)}" if parent else ""
    text = f"{mm.short(name)} turns {degrees:.1f}°{on} since {SCAN}; its axis passes {away:.0f} mm from the disc centre, slide along it {slide * rig.mm:+.1f} mm"
    return mm.view_from(direction, up), centre, text


def _views(context):
    if context.area is not None and context.area.type == "VIEW_3D":
        return [context.area]
    return [a for a in (context.screen.areas if context.screen else ()) if a.type == "VIEW_3D"]


def apply_view(context, name, side):
    basis, centre, text = view_for(context.scene, name, side)
    rotation = Matrix(basis.tolist()).to_quaternion()
    for area in _views(context):
        r3d = area.spaces.active.region_3d
        r3d.view_perspective = "ORTHO"  # looking straight along an axis: no perspective tilt
        r3d.view_location = Vector(centre.tolist())
        r3d.view_rotation = rotation
        area.tag_redraw()
    _state.update(side=side, bone=name, text=text)
    return text


class BIOMECHANICS_OT_view_vertebra_axis(bpy.types.Operator):
    """Turn the view to look along one of the active vertebra's own axes, centred on it"""

    bl_idname = "biomechanics.view_vertebra_axis"
    bl_label = "View Along Vertebra Axis"
    bl_options = {"REGISTER"}

    side: bpy.props.EnumProperty(name="Side", items=[s[:3] for s in SIDES], default="FRONT")
    step: bpy.props.IntProperty(name="Step", description="1: the vertebra above, -1: the one below, 0: this one", default=0, min=-1, max=1)

    @classmethod
    def poll(cls, context):
        from . import ct_rig

        return ct_rig.is_ct_scene(context.scene)

    def execute(self, context):
        from . import movement_math as mm

        name = current_bone(context)
        if name is None:
            self.report({"WARNING"}, "Select a vertebra first")
            return {"CANCELLED"}
        side = self.side
        if self.step:
            side = _state["side"]
            rig = _rig(context.scene)
            spine = [n for n in mm.SPINE if n in rig.frame and n in bpy.data.objects]
            if name in spine:
                at = spine.index(name) + self.step
                if not 0 <= at < len(spine):
                    self.report({"INFO"}, f"{mm.short(name)} is the {'top' if self.step > 0 else 'bottom'} of the spine")
                    return {"CANCELLED"}
                name = spine[at]
            else:
                name = spine[0]
            obj = bpy.data.objects[name]
            if obj.visible_get():
                for other in context.selected_objects:
                    other.select_set(False)
                obj.select_set(True)
                context.view_layer.objects.active = obj
        try:
            text = apply_view(context, name, side)
        except ValueError as error:
            _state.update(bone=name, text=str(error))
            self.report({"WARNING"}, str(error))
            return {"CANCELLED"}
        if text:
            self.report({"INFO"}, text)
        return {"FINISHED"}


def draw(layout, context):
    from . import movement_math as mm

    box = layout.box()
    name = current_bone(context, build=False)
    row = box.row(align=True)
    row.label(text=f"View along {mm.short(name)}" if name else "View along a vertebra: select one", icon="VIEW3D")
    op = row.operator(BIOMECHANICS_OT_view_vertebra_axis.bl_idname, text="", icon="TRIA_DOWN")
    op.step = -1
    op = row.operator(BIOMECHANICS_OT_view_vertebra_axis.bl_idname, text="", icon="TRIA_UP")
    op.step = 1
    col = box.column(align=True)
    col.enabled = name is not None
    for group in (SIDES[0:2], SIDES[2:4], SIDES[4:6], SIDES[6:7]):
        row = col.row(align=True)
        for side, label, _description, icon in group:
            op = row.operator(BIOMECHANICS_OT_view_vertebra_axis.bl_idname, text=label, icon=icon, depress=_state["side"] == side and _state["bone"] == name)
            op.side = side
    if _state["text"] and _state["bone"] == name:
        for line in _state["text"].split("; "):
            box.label(text=line)


class BIOMECHANICS_PT_vertebra_axis_view(bpy.types.Panel):
    bl_label = "Vertebra View"
    bl_idname = "BIOMECHANICS_PT_vertebra_axis_view"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Play"

    @classmethod
    def poll(cls, context):
        from . import ct_rig

        return ct_rig.is_ct_scene(context.scene)

    def draw(self, context):
        draw(self.layout, context)


CLASSES = (BIOMECHANICS_OT_view_vertebra_axis, BIOMECHANICS_PT_vertebra_axis_view)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass
