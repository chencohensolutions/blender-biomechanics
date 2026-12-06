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
    from . import ct_pin

    count = 0
    for obj in _objects():
        obj[PREFIX + name] = [value for row in ct_pin.raw_matrix(obj) for value in row]  # without a pin's view correction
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


def _neutral(obj):
    from . import ct_rig

    return Matrix(ct_rig.neutral_matrix(obj).tolist())


def carry_passengers(scene):
    """Bring the discs and costal cartilage along with the bones they sit on.

    A disc takes the average motion of the two vertebrae it joins; a cartilage follows its leader
    rigidly (as the solver's 60 Hz writer does). The disc deform keys go back to rest.
    """
    from . import ct_rig

    def delta(obj):
        return obj.matrix_world @ _neutral(obj).inverted()

    for disc in ct_rig.collection_meshes(ct_rig.names.COLLECTION_DISCS).values():
        parts = disc.name.split("_")
        if len(parts) != 3:
            continue
        upper = bpy.data.objects.get("vertebrae_" + parts[1])
        lower = bpy.data.objects.get("vertebrae_" + parts[2]) or (bpy.data.objects.get("sacrum") if parts[2] == "S1" else None)
        if upper is None or lower is None:
            continue
        a, b = delta(upper), delta(lower)
        location = a.to_translation().lerp(b.to_translation(), 0.5)
        rotation = a.to_quaternion().slerp(b.to_quaternion(), 0.5)
        disc.matrix_world = (Matrix.Translation(location) @ rotation.to_matrix().to_4x4()) @ _neutral(disc)
    for follower, leader in ct_rig.rig_plan(scene)["followers"].items():
        follower_obj, leader_obj = bpy.data.objects.get(follower), bpy.data.objects.get(leader)
        if follower_obj is not None and leader_obj is not None:
            follower_obj.matrix_world = delta(leader_obj) @ _neutral(follower_obj)
    ct_rig.clear_disc_deformation()
    from . import ct_strain_view

    ct_strain_view.refresh(scene)
    if getattr(scene, "biomechanics_fabric", False):
        from . import ct_fabric

        ct_fabric.update(scene)


def load_pose(scene, name):
    _stop_solver()
    count = 0
    for obj in _objects():
        matrix = _matrix(obj, name)
        if matrix is not None:
            obj.matrix_world = matrix
            count += 1
    carry_passengers(scene)
    from . import ct_pin

    ct_pin.after_raw_write(scene)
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
    carry_passengers(scene)


# ---------------------------------------------------------------- operators and properties


def _pose_items(self, context):
    names = pose_names(context.scene) if context and context.scene else []
    return [(name, name, "") for name in names] or [("", "(no saved poses)", "")]


def _pose_pick(scene, context):
    """A new From / To pose: recolour the rotation view for the new pair."""
    from . import ct_rotation_view

    ct_rotation_view.refresh(scene)
    from . import ct_movement

    ct_movement.pose_pair_changed(scene)


def _update_blend(scene, context):
    if scene.biomechanics_pose_a and scene.biomechanics_pose_b:
        blend_poses(scene, scene.biomechanics_pose_a, scene.biomechanics_pose_b, scene.biomechanics_pose_blend)
        from . import ct_pin

        ct_pin.after_raw_write(scene)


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


ANIM_TARGET = "Animation target"


def clear_animation():
    for obj in _objects():
        if obj.animation_data is not None:
            obj.animation_data_clear()


def animate(scene, start, target, seconds=8.0, key_every=4):
    """Keyframe every bone, disc and cartilage from pose `start` to pose `target` over `seconds`
    (ease in and out). The scene timeline is set to the animation; the last frame is the target."""
    fps = scene.render.fps / max(scene.render.fps_base, 1e-6)
    frames = max(2, int(round(seconds * fps)))
    clear_animation()
    objects = list(_objects())
    for obj in objects:
        obj.rotation_mode = "QUATERNION"
    steps = list(range(0, frames + 1, key_every))
    if steps[-1] != frames:
        steps.append(frames)
    for frame in steps:
        t = frame / frames
        blend_poses(scene, start, target, t * t * (3.0 - 2.0 * t))
        for obj in objects:
            obj.keyframe_insert("location", frame=frame + 1)
            obj.keyframe_insert("rotation_quaternion", frame=frame + 1)
    scene.frame_start, scene.frame_end = 1, frames + 1
    scene.frame_set(frames + 1)
    return frames + 1


class BIOMECHANICS_OT_animate_to_pose(bpy.types.Operator):
    """Animate from the chosen start pose (Scan by default) to the pose on screen: press play to watch"""

    bl_idname = "biomechanics.animate_to_pose"
    bl_label = "Animate from Scan"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        scene = context.scene
        start = scene.biomechanics_anim_start or "Scan"
        if start not in pose_names(scene):
            self.report({"ERROR"}, f"no saved pose '{start}'")
            return {"CANCELLED"}
        _stop_solver()
        clear_animation()  # the pose on screen is what the bones show now, not the old animation
        save_pose(scene, ANIM_TARGET)
        last = animate(scene, start, ANIM_TARGET, scene.biomechanics_anim_seconds)
        self.report({"INFO"}, f"{start} -> pose on screen over {scene.biomechanics_anim_seconds:.0f} s (frames 1-{last}); press play")
        return {"FINISHED"}


class BIOMECHANICS_OT_clear_animation(bpy.types.Operator):
    """Remove the pose animation; the bones stay where they are"""

    bl_idname = "biomechanics.clear_pose_animation"
    bl_label = "Clear Animation"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        clear_animation()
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
    anim = box.column(align=True)
    anim.label(text="Animation", icon="PLAY")
    row = anim.row(align=True)
    row.prop(scene, "biomechanics_anim_start", text="From")
    row.prop(scene, "biomechanics_anim_seconds", text="Seconds")
    row = anim.row(align=True)
    row.operator(BIOMECHANICS_OT_animate_to_pose.bl_idname, text=f"Animate from {scene.biomechanics_anim_start or 'Scan'} to this pose", icon="ANIM")
    row.operator(BIOMECHANICS_OT_clear_animation.bl_idname, text="", icon="X")
    from . import ct_pin

    ct_pin.draw(anim, scene)
    from . import ct_motion_heat

    ct_motion_heat.draw(anim, scene)
    from . import ct_strain_view

    ct_strain_view.draw(box, scene)
    from . import ct_fabric, ct_rotation_view

    ct_fabric.draw(box, scene)
    ct_rotation_view.draw(box, scene)
    from . import ct_movement

    ct_movement.draw(box, scene)
    from . import ct_density_stress

    ct_density_stress.draw(box, scene)


CLASSES = (BIOMECHANICS_OT_save_pose, BIOMECHANICS_OT_load_pose, BIOMECHANICS_OT_delete_pose,
           BIOMECHANICS_OT_animate_to_pose, BIOMECHANICS_OT_clear_animation)
PROPERTIES = ("biomechanics_pose_name", "biomechanics_pose_a", "biomechanics_pose_b", "biomechanics_pose_blend",
              "biomechanics_anim_start", "biomechanics_anim_seconds")


def register():
    from . import ct_strain_view

    ct_strain_view.register()
    from . import ct_fabric, ct_rotation_view

    ct_fabric.register()
    ct_rotation_view.register()
    from . import ct_movement

    ct_movement.register()
    from . import ct_pin

    ct_pin.register()
    from . import ct_motion_heat

    ct_motion_heat.register()
    from . import ct_density_stress

    ct_density_stress.register()
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    scene = bpy.types.Scene
    scene.biomechanics_pose_name = bpy.props.StringProperty(name="Pose Name", default="My pose")
    scene.biomechanics_anim_start = bpy.props.StringProperty(name="Start pose", default="Scan", description="Saved pose the animation starts from")
    scene.biomechanics_anim_seconds = bpy.props.FloatProperty(name="Seconds", default=8.0, min=1.0, max=60.0, description="Length of the animation")
    scene.biomechanics_pose_a = bpy.props.EnumProperty(name="From", items=_pose_items, update=_pose_pick)
    scene.biomechanics_pose_b = bpy.props.EnumProperty(name="To", items=_pose_items, update=_pose_pick)
    scene.biomechanics_pose_blend = bpy.props.FloatProperty(
        name="Blend", description="0 shows the first pose, 1 the second; in between blends them",
        min=0.0, max=1.0, default=0.0, update=_update_blend,
    )


def unregister():
    from . import ct_strain_view

    ct_strain_view.unregister()
    from . import ct_fabric, ct_rotation_view

    ct_fabric.unregister()
    ct_rotation_view.unregister()
    from . import ct_movement

    ct_movement.unregister()
    from . import ct_pin

    ct_pin.unregister()
    from . import ct_motion_heat

    ct_motion_heat.unregister()
    from . import ct_density_stress

    if getattr(bpy.context.scene, 'biomechanics_density_stress', False):
        ct_density_stress.hide(bpy.context.scene)
    ct_density_stress.unregister()
    for name in PROPERTIES:
        if hasattr(bpy.types.Scene, name):
            delattr(bpy.types.Scene, name)
    for cls in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass
