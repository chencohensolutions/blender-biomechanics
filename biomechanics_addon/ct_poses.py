"""Saved poses for the CT rig: save, load, delete, and blend two poses to compare them.

A pose is the world matrix of every bone, disc, and cartilage (the objects the neutral pose
covers), stored on each object as the custom property ``biomechanics_pose:<name>`` (16 floats).
The pose names live on the scene. Loading or blending stops the solver (keeping its pose) so
it does not pull the bones away while you look.
"""

import json

import bpy  # pyright: ignore[reportMissingImports]
from mathutils import Matrix  # pyright: ignore[reportMissingImports]

PREFIX = "biomechanics_pose:"
NAMES = "biomechanics_pose_names"


def pose_names(scene):
    try:
        return list(json.loads(scene.get(NAMES, "[]")))
    except (TypeError, ValueError):
        return []


def _set_names(scene, names):
    scene[NAMES] = json.dumps(names)


def _objects():
    from . import ct_rig

    return ct_rig.neutral_objects()


def _stop_solver():
    from . import ct_rig

    if ct_rig.solver_running():
        ct_rig.stop_solver(restore=False)


def save_pose(scene, name):
    name = name.strip()
    if not name:
        raise ValueError("Give the pose a name")
    count = 0
    for obj in _objects():
        obj[PREFIX + name] = [value for row in obj.matrix_world for value in row]
        count += 1
    names = pose_names(scene)
    if name not in names:
        names.append(name)
        _set_names(scene, names)
    return count


def _matrix(obj, name):
    values = obj.get(PREFIX + name)
    if values is None:
        return None
    values = list(values)
    return Matrix([values[0:4], values[4:8], values[8:12], values[12:16]])


def load_pose(scene, name):
    _stop_solver()
    count = 0
    for obj in _objects():
        matrix = _matrix(obj, name)
        if matrix is not None:
            obj.matrix_world = matrix
            count += 1
    return count


def delete_pose(scene, name):
    for obj in _objects():
        if PREFIX + name in obj:
            del obj[PREFIX + name]
    _set_names(scene, [item for item in pose_names(scene) if item != name])


def blend_poses(scene, first, second, factor):
    """Every object at factor of the way from pose `first` to pose `second` (lerp + slerp)."""
    _stop_solver()
    for obj in _objects():
        a, b = _matrix(obj, first), _matrix(obj, second)
        if a is None or b is None:
            continue
        location = a.to_translation().lerp(b.to_translation(), factor)
        rotation = a.to_quaternion().slerp(b.to_quaternion(), factor)
        obj.matrix_world = Matrix.Translation(location) @ rotation.to_matrix().to_4x4()


# ---------------------------------------------------------------- operators and properties


def _pose_items(self, context):
    names = pose_names(context.scene) if context and context.scene else []
    return [(name, name, "") for name in names] or [("", "(no saved poses)", "")]


def _update_blend(scene, context):
    if scene.biomechanics_pose_a and scene.biomechanics_pose_b:
        blend_poses(scene, scene.biomechanics_pose_a, scene.biomechanics_pose_b, scene.biomechanics_pose_blend)


class BIOMECHANICS_OT_save_pose(bpy.types.Operator):
    """Save the current pose of every bone, disc, and cartilage under the given name"""

    bl_idname = "biomechanics.save_pose"
    bl_label = "Save Pose"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        try:
            count = save_pose(context.scene, context.scene.biomechanics_pose_name)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Saved pose '{context.scene.biomechanics_pose_name}' ({count} objects)")
        return {"FINISHED"}


class BIOMECHANICS_OT_load_pose(bpy.types.Operator):
    """Put the skeleton in a saved pose (stops the solver, keeping its pose)"""

    bl_idname = "biomechanics.load_pose"
    bl_label = "Load Pose"
    bl_options = {"REGISTER", "UNDO"}

    name: bpy.props.StringProperty()

    def execute(self, context):
        count = load_pose(context.scene, self.name)
        self.report({"INFO"}, f"Loaded pose '{self.name}' ({count} objects)")
        return {"FINISHED"}


class BIOMECHANICS_OT_delete_pose(bpy.types.Operator):
    """Delete a saved pose"""

    bl_idname = "biomechanics.delete_pose"
    bl_label = "Delete Pose"
    bl_options = {"REGISTER", "UNDO"}

    name: bpy.props.StringProperty()

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        delete_pose(context.scene, self.name)
        return {"FINISHED"}


def draw_poses(layout, context):
    """The Poses box: save, the saved list (load / delete), and the compare slider."""
    scene = context.scene
    box = layout.box()
    box.label(text="Poses", icon="ARMATURE_DATA")
    row = box.row(align=True)
    row.prop(scene, "biomechanics_pose_name", text="")
    row.operator(BIOMECHANICS_OT_save_pose.bl_idname, text="Save", icon="FILE_TICK")
    names = pose_names(scene)
    column = box.column(align=True)
    for name in names:
        row = column.row(align=True)
        row.operator(BIOMECHANICS_OT_load_pose.bl_idname, text=name, icon="POSE_HLT").name = name
        row.operator(BIOMECHANICS_OT_delete_pose.bl_idname, text="", icon="X").name = name
    if len(names) >= 2:
        compare = box.column(align=True)
        compare.label(text="Compare")
        row = compare.row(align=True)
        row.prop(scene, "biomechanics_pose_a", text="")
        row.prop(scene, "biomechanics_pose_b", text="")
        compare.prop(scene, "biomechanics_pose_blend", slider=True)


CLASSES = (BIOMECHANICS_OT_save_pose, BIOMECHANICS_OT_load_pose, BIOMECHANICS_OT_delete_pose)
PROPERTIES = ("biomechanics_pose_name", "biomechanics_pose_a", "biomechanics_pose_b", "biomechanics_pose_blend")


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    scene = bpy.types.Scene
    scene.biomechanics_pose_name = bpy.props.StringProperty(name="Pose Name", default="My pose")
    scene.biomechanics_pose_a = bpy.props.EnumProperty(name="From", items=_pose_items)
    scene.biomechanics_pose_b = bpy.props.EnumProperty(name="To", items=_pose_items)
    scene.biomechanics_pose_blend = bpy.props.FloatProperty(
        name="Blend", description="0 shows the first pose, 1 the second; in between blends them",
        min=0.0, max=1.0, default=0.0, update=_update_blend,
    )


def unregister():
    for name in PROPERTIES:
        if hasattr(bpy.types.Scene, name):
            delattr(bpy.types.Scene, name)
    for cls in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass
