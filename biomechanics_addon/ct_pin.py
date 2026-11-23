"""Pin a point: click a spot on any bone and it stays put in space while the skeleton moves.

The whole skeleton is re-expressed relative to that spot. Each frame the rig is moved rigidly so
the pinned spot lands back where it was when you clicked it:

  Spot only   the skeleton is shifted (no turn): the pinned bone still turns about the spot
  Spot + turn the pinned bone is held completely still and the rest of the body moves around it

It is a change of viewpoint, nothing else: the solver, the poses and the keyframes keep their own
coordinates ("raw"), and only what is on screen is corrected. It follows the keyframed animation
(every frame change) and the live solver (every pose it writes, 60 Hz), and it also applies to
Load Pose and the Compare slider.

The correction C that is on screen now is remembered (``_applied``) so the raw matrix of any object
is ``C^-1 @ matrix_world``. Saving a pose stores the raw matrices. The pin and C are kept on the
scene so a saved .blend reopens with the same view.
"""

import json
import math

import bpy  # pyright: ignore[reportMissingImports]
import gpu  # pyright: ignore[reportMissingImports]
import numpy as np
from bpy.app.handlers import persistent  # pyright: ignore[reportMissingImports]
from gpu_extras.batch import batch_for_shader  # pyright: ignore[reportMissingImports]
from mathutils import Matrix  # pyright: ignore[reportMissingImports]

STORE = "biomechanics_pin"
IDENTITY = np.eye(4)

# {"bone", "local" (point in the bone's object space), "point" (world, where it stays),
#  "frame" (the bone's world matrix when it was pinned, 16 floats)}
_pin = None
_applied = IDENTITY.copy()
_draw_handle = None
_busy = False
_stats = {"ms": 0.0}


def _np(matrix):
    return np.array([list(row) for row in matrix], dtype=np.float64)


def _bl(array):
    return Matrix(array.tolist())


def _objects():
    from . import ct_rig

    return ct_rig.neutral_objects()


def _save_state(scene):
    scene[STORE] = json.dumps({"pin": _pin, "applied": _applied.ravel().tolist()})


def _load_state(scene):
    global _pin, _applied
    try:
        data = json.loads(scene.get(STORE, "{}"))
    except (TypeError, ValueError):
        data = {}
    _pin = data.get("pin")
    applied = data.get("applied")
    _applied = np.array(applied, dtype=np.float64).reshape(4, 4) if applied else IDENTITY.copy()


def active(scene=None):
    scene = scene or bpy.context.scene
    return _pin is not None and bool(getattr(scene, "biomechanics_pin_on", False))


def pin_info():
    return _pin


def applied():
    return _applied


def raw_matrix(obj):
    """The object's matrix without the on-screen correction (what poses and the solver use)."""
    if np.allclose(_applied, IDENTITY):
        return obj.matrix_world.copy()
    return _bl(np.linalg.inv(_applied) @ _np(obj.matrix_world))


def correction(raw_bone, scene=None):
    """C that puts the pinned spot of a bone at raw matrix `raw_bone` back where it was pinned."""
    scene = scene or bpy.context.scene
    if not active(scene):
        return IDENTITY.copy()
    if getattr(scene, "biomechanics_pin_turn", False):
        frame = np.array(_pin["frame"], dtype=np.float64).reshape(4, 4)
        return frame @ np.linalg.inv(raw_bone)
    now = raw_bone[:3, :3] @ np.array(_pin["local"]) + raw_bone[:3, 3]
    C = np.eye(4)
    C[:3, 3] = np.array(_pin["point"]) - now
    return C


def _reframe(scene, new, animated_are_raw=False):
    """Swap the on-screen correction from `_applied` to `new` on every rig object.

    `animated_are_raw`: the keyframed objects were just evaluated by the animation system, so they
    are raw now; the rest still carry `_applied`."""
    global _applied
    undo = np.linalg.inv(_applied)
    for obj in _objects():
        current = _np(obj.matrix_world)
        animated = animated_are_raw and obj.animation_data is not None and obj.animation_data.action is not None
        raw = current if animated else undo @ current
        obj.matrix_world = _bl(new @ raw)
    _applied = new.copy()
    _save_state(scene)


def _pinned_raw(animated_are_raw=False):
    obj = bpy.data.objects.get(_pin["bone"]) if _pin else None
    if obj is None:
        return None
    current = _np(obj.matrix_world)
    if animated_are_raw and obj.animation_data is not None and obj.animation_data.action is not None:
        return current
    return np.linalg.inv(_applied) @ current


def refresh(scene, animated_are_raw=False):
    """Re-apply the pin to what is on screen now (or take it away when the pin is off)."""
    from . import ct_rig

    if ct_rig.solver_running():
        link = ct_rig.link()
        link.last_seq = None  # the solver's next write uses the new correction
        return
    raw = _pinned_raw(animated_are_raw)
    new = correction(raw, scene) if raw is not None else IDENTITY.copy()
    if animated_are_raw or not np.allclose(new, _applied, atol=1e-9):
        _reframe(scene, new, animated_are_raw)


def after_raw_write(scene):
    """Every rig object was just written raw (Load Pose, the Compare slider): correct them all."""
    global _applied
    _applied = IDENTITY.copy()
    if active(scene):
        refresh(scene)
    else:
        _save_state(scene)


# ---------------------------------------------------------------- the live solver


def solver_started(scene):
    """The solver takes the pose on screen as its own coordinates: the correction is baked in."""
    global _applied
    _applied = IDENTITY.copy()
    _save_state(scene)


def solver_restored(scene):
    """Stop Solver with restore: the bones are back at the solver's (baked) start matrices."""
    solver_started(scene)


def solver_correction(scene, raw_bones):
    """C for the solver's newest pose (raw_bones: name -> numpy raw matrix). Remembers it as applied."""
    global _applied
    if not active(scene):
        new = IDENTITY.copy()
    else:
        raw = raw_bones.get(_pin["bone"])
        if raw is None:
            obj = bpy.data.objects.get(_pin["bone"])
            raw = np.linalg.inv(_applied) @ _np(obj.matrix_world) if obj is not None else None
        new = correction(raw, scene) if raw is not None else IDENTITY.copy()
    _applied = new
    return new


def to_raw(matrix):
    """A matrix seen on screen -> the solver's coordinates (for a bone the user holds)."""
    if np.allclose(_applied, IDENTITY):
        return matrix
    return _bl(np.linalg.inv(_applied) @ _np(matrix))


# ---------------------------------------------------------------- animation


@persistent
def _on_frame_change(scene, _depsgraph=None):
    global _busy
    from . import ct_rig

    if _busy or _pin is None or ct_rig.solver_running():
        return
    if not active(scene) and np.allclose(_applied, IDENTITY):
        return
    import time

    _busy = True
    start = time.perf_counter()
    try:
        refresh(scene, animated_are_raw=True)
    finally:
        _busy = False
    _stats["ms"] = (time.perf_counter() - start) * 1000.0


@persistent
def _on_load(_dummy=None):
    scene = bpy.context.scene
    if scene is not None:
        _load_state(scene)
    _set_marker(_pin is not None and bool(getattr(scene, "biomechanics_pin_on", False)))


# ---------------------------------------------------------------- marker


def _draw_marker():
    if _pin is None or not getattr(bpy.context.scene, "biomechanics_pin_on", False):
        return
    point = np.array(_pin["point"])
    r = 0.012
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.depth_test_set("NONE")
    gpu.state.blend_set("ALPHA")
    gpu.state.line_width_set(3.0)
    try:
        lines = []
        for axis in np.eye(3):
            lines += [tuple(point - axis * r), tuple(point + axis * r)]
        shader.bind()
        shader.uniform_float("color", (1.0, 0.15, 0.85, 1.0))
        batch_for_shader(shader, "LINES", {"pos": lines}).draw(shader)
        for e1, e2 in ((np.array([1.0, 0, 0]), np.array([0, 1.0, 0])), (np.array([0, 1.0, 0]), np.array([0, 0, 1.0])), (np.array([1.0, 0, 0]), np.array([0, 0, 1.0]))):
            ring = [tuple(point + 0.6 * r * (math.cos(a) * e1 + math.sin(a) * e2)) for a in np.linspace(0, 2 * math.pi, 33)]
            batch_for_shader(shader, "LINE_STRIP", {"pos": ring}).draw(shader)
    finally:
        gpu.state.line_width_set(1.0)
        gpu.state.blend_set("NONE")
        gpu.state.depth_test_set("LESS_EQUAL")


def _tag_redraw():
    wm = bpy.context.window_manager
    if wm is None:
        return
    for window in wm.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _set_marker(on):
    global _draw_handle
    if on and _draw_handle is None:
        _draw_handle = bpy.types.SpaceView3D.draw_handler_add(_draw_marker, (), "WINDOW", "POST_VIEW")
    elif not on and _draw_handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_draw_handle, "WINDOW")
        _draw_handle = None
    _tag_redraw()


# ---------------------------------------------------------------- operators and UI


def set_pin(scene, obj, point):
    """Pin world `point` on bone `obj` (both as shown on screen now)."""
    global _pin
    matrix = _np(obj.matrix_world)
    local = np.linalg.inv(matrix) @ np.append(np.asarray(point, dtype=np.float64), 1.0)
    _pin = {"bone": obj.name, "local": local[:3].tolist(), "point": list(map(float, point)), "frame": matrix.ravel().tolist()}
    _save_state(scene)
    if not scene.biomechanics_pin_on:
        scene.biomechanics_pin_on = True  # update hook refreshes and shows the marker
    else:
        refresh(scene)
        _set_marker(True)


def _update_on(scene, _context):
    _set_marker(scene.biomechanics_pin_on and _pin is not None)
    refresh(scene)


def _update_turn(scene, _context):
    if _pin is None:
        return
    # Keep the view continuous: re-anchor the pin to where the bone is shown now.
    obj = bpy.data.objects.get(_pin["bone"])
    if obj is not None:
        matrix = _np(obj.matrix_world)
        _pin["frame"] = matrix.ravel().tolist()
        _pin["point"] = (matrix[:3, :3] @ np.array(_pin["local"]) + matrix[:3, 3]).tolist()
    refresh(scene)


class BIOMECHANICS_OT_pin_point(bpy.types.Operator):
    """Click a spot on any bone: that spot stays fixed in space while the animation or the solver moves the skeleton (Esc or right click cancels)"""

    bl_idname = "biomechanics.pin_point"
    bl_label = "Pin a Point"

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type == "VIEW_3D"

    def invoke(self, context, event):
        from . import ct_rig

        self.allowed = set(ct_rig.bone_objects())
        context.window_manager.modal_handler_add(self)
        context.window.cursor_modal_set("CROSSHAIR")
        context.area.header_text_set("Pin a point: click a spot on a bone  |  Esc / right click: cancel")
        return {"RUNNING_MODAL"}

    def _finish(self, context):
        context.window.cursor_modal_restore()
        context.area.header_text_set(None)

    def modal(self, context, event):
        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            self._finish(context)
            return {"CANCELLED"}
        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            from .ct_rotation_view import _ray_bone

            obj, hit = _ray_bone(context, event, self.allowed)
            if obj is None:
                return {"RUNNING_MODAL"}
            self._finish(context)
            set_pin(context.scene, obj, hit)
            self.report({"INFO"}, f"Pinned a point on {obj.name}")
            return {"FINISHED"}
        return {"PASS_THROUGH"}


class BIOMECHANICS_OT_unpin_point(bpy.types.Operator):
    """Let go of the pinned point: the skeleton goes back to its own place"""

    bl_idname = "biomechanics.unpin_point"
    bl_label = "Unpin"

    def execute(self, context):
        global _pin
        scene = context.scene
        if scene.biomechanics_pin_on:
            scene.biomechanics_pin_on = False
        _pin = None
        _save_state(scene)
        _set_marker(False)
        return {"FINISHED"}


def draw(layout, scene):
    box = layout.box()
    row = box.row(align=True)
    row.operator(BIOMECHANICS_OT_pin_point.bl_idname, text="Pin a Point" if _pin is None else "Pin Another Point", icon="PINNED")
    if _pin is not None:
        row.operator(BIOMECHANICS_OT_unpin_point.bl_idname, text="", icon="X")
        row = box.row(align=True)
        row.prop(scene, "biomechanics_pin_on", text=f"Pinned on {_pin['bone']}", toggle=True)
        row.prop(scene, "biomechanics_pin_turn", text="Hold its turn too", toggle=True)


CLASSES = (BIOMECHANICS_OT_pin_point, BIOMECHANICS_OT_unpin_point)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    scene = bpy.types.Scene
    scene.biomechanics_pin_on = bpy.props.BoolProperty(
        name="Pin", default=False, update=_update_on,
        description="Keep the pinned spot fixed in space: the rest of the skeleton moves around it")
    scene.biomechanics_pin_turn = bpy.props.BoolProperty(
        name="Hold its turn too", default=False, update=_update_turn,
        description="Off: only the spot stays put (the bone still turns about it). On: the whole pinned bone stays still and the body turns around it")
    for handlers, fn in ((bpy.app.handlers.frame_change_post, _on_frame_change), (bpy.app.handlers.load_post, _on_load)):
        for handler in list(handlers):
            if getattr(handler, "__name__", "") == fn.__name__ and getattr(handler, "__module__", "") == fn.__module__:
                handlers.remove(handler)
        handlers.append(fn)
    try:
        _on_load()
    except Exception:
        pass


def unregister():
    _set_marker(False)
    for handlers, fn in ((bpy.app.handlers.frame_change_post, _on_frame_change), (bpy.app.handlers.load_post, _on_load)):
        for handler in list(handlers):
            if getattr(handler, "__name__", "") == fn.__name__ and getattr(handler, "__module__", "") == fn.__module__:
                handlers.remove(handler)
    for name in ("biomechanics_pin_on", "biomechanics_pin_turn"):
        if hasattr(bpy.types.Scene, name):
            delattr(bpy.types.Scene, name)
    for cls in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass
