"""Hold-to-contract: press and hold the left mouse on a muscle string to raise that muscle's
activation; right mouse lowers it. The 3D Viewport UX for the CT spine rig.

While the CT solver runs, a left-mouse press over a muscle string starts a modal
operator that ramps the muscle's activation up for as long as the button is held and
keeps the value on release. A right-mouse press over a string ramps it down the same
way; a short right click releases it fully. Every other muscle keeps its own value,
so several can be built up one after another. Clicks that are not over a string pass
through to Blender unchanged (selection, context menu). The panel's Muscle field
follows the muscle last touched, and the viewport header shows the activation.

Strings are picked in screen space: the nearest string polyline within PICK_PIXELS
of the mouse, using the current bone positions (strings follow their bones through
hooks, and the stored spec carries the neutral attachment points). No ray cast
against the 8.9 million-vertex meshes is needed.
"""

import json
import time

import bpy  # pyright: ignore[reportMissingImports]
import gpu  # pyright: ignore[reportMissingImports]
import numpy as np
from bpy_extras import view3d_utils  # pyright: ignore[reportMissingImports]
from gpu_extras.batch import batch_for_shader  # pyright: ignore[reportMissingImports]
from mathutils import Vector  # pyright: ignore[reportMissingImports]

from . import ct_rig

RAMP_UP_PER_SECOND = 0.8
RAMP_DOWN_PER_SECOND = 1.6
QUICK_CLICK_SECONDS = 0.18  # a right click shorter than this releases the muscle fully
TIMER_SECONDS = 1.0 / 30.0
PICK_PIXELS = 14.0

_held = {}  # muscle -> activation currently sent to the worker
_keymaps = []
_hover = {"muscle": None, "points": [], "last_pick": 0.0, "mouse": None}
_draw_handle = None
HOVER_THROTTLE_SECONDS = 0.12
_running = set()  # live hold operators, cancelled when the add-on unloads
HOVER_COLOR = (1.0, 0.55, 0.1, 0.9)
HELD_COLOR = (1.0, 0.15, 0.1, 0.9)


def contract_mode(context):
    """True when clicks should contract muscles: the Play workspace's Contract mode, or any
    scene without the Play/Lab property (older panels)."""
    scene = context.scene if context is not None else None
    return getattr(scene, "biomechanics_play_mode", "CONTRACT") == "CONTRACT"


def hovered_muscle():
    """The muscle under the mouse (hover highlight), or None; for the hint bar."""
    return _hover["muscle"]


def held_activations():
    return dict(_held)


def release_all():
    _held.clear()
    if ct_rig.solver_running():
        ct_rig._link.set_activations({})


# ---------------------------------------------------------------------------
# Picking


_spec_cache = {"key": None, "specs": []}


def _string_specs():
    """[(object, muscle, [(bone, neutral point in Blender units), ...])] for every muscle string.

    Cached on the collection's object set, so a hover pick does not parse 600 JSON specs."""
    collection = bpy.data.collections.get(ct_rig.COLLECTION_MUSCLE_STRINGS)
    if collection is None:
        return []
    key = (len(collection.objects), tuple(sorted(obj.name for obj in collection.objects))[:3], tuple(sorted(obj.name for obj in collection.objects))[-3:])
    if _spec_cache["key"] == key:
        return _spec_cache["specs"]
    _spec_cache["key"] = key
    _spec_cache["specs"] = _parse_string_specs(collection)
    return _spec_cache["specs"]


def _parse_string_specs(collection):
    units = ct_rig._units(bpy.context.scene)
    out = []
    for obj in collection.objects:
        raw = obj.get(ct_rig.STRING_PROPERTY)
        if not raw:
            continue
        try:
            spec = json.loads(raw)
        except (TypeError, ValueError):
            continue
        if spec.get("kind") != "muscle" or not spec.get("muscle"):
            continue
        points = [(bone, np.asarray(point, dtype=np.float64) / units) for bone, point in spec.get("points", [])]  # mm -> Blender units
        out.append((obj, spec["muscle"], points))
    return out


def _current_world_points(points, bones):
    """Neutral attachment points carried along with their bones' current matrices."""
    world = []
    for bone, point in points:
        obj = bones.get(bone)
        if obj is None:
            world.append(Vector(point))
            continue
        current = np.array(obj.matrix_world, dtype=np.float64)
        delta = current @ np.linalg.inv(np.asarray(ct_rig.neutral_matrix(obj), dtype=np.float64))
        moved = delta @ np.array([point[0], point[1], point[2], 1.0])
        world.append(Vector(moved[:3]))
    return world


def _segment_distance(p, a, b):
    """Distance from point p to segment ab, all 2D."""
    ab = b - a
    length2 = ab.dot(ab)
    t = 0.0 if length2 <= 1e-12 else max(0.0, min(1.0, (p - a).dot(ab) / length2))
    return (a + ab * t - p).length


def pick_muscle(context, mouse_x, mouse_y):
    """The muscle whose string passes closest to the mouse, within PICK_PIXELS, else None."""
    return pick_muscle_strings(context, mouse_x, mouse_y)[0]


def pick_muscle_strings(context, mouse_x, mouse_y):
    """(muscle, [polyline world points of every string of that muscle]) under the mouse, or (None, [])."""
    region = context.region
    rv3d = context.region_data
    if region is None or rv3d is None:
        return None, []
    mouse = Vector((mouse_x, mouse_y))
    bones = dict(ct_rig.bone_objects())
    best_muscle, best_distance = None, PICK_PIXELS
    polylines = {}
    for obj, muscle, points in _string_specs():
        if obj.hide_get() or len(points) < 2:
            continue
        world_points = _current_world_points(points, bones)
        polylines.setdefault(muscle, []).append(world_points)
        screen = []
        for world in world_points:
            projected = view3d_utils.location_3d_to_region_2d(region, rv3d, world)
            if projected is None:
                screen = []
                break
            screen.append(projected)
        for a, b in zip(screen, screen[1:]):
            distance = _segment_distance(mouse, a, b)
            if distance < best_distance:
                best_muscle, best_distance = muscle, distance
    return best_muscle, polylines.get(best_muscle, [])


# ---------------------------------------------------------------------------
# Hover highlight (Contract mode only)


class BIOMECHANICS_OT_ct_contract_hover(bpy.types.Operator):
    """Track the muscle under the mouse for the highlight (never blocks the mouse)"""

    bl_idname = "biomechanics.ct_contract_hover"
    bl_label = "Muscle Hover"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type == "VIEW_3D" and ct_rig.solver_running() and contract_mode(context)

    def invoke(self, context, event):
        now = time.monotonic()
        if now - _hover["last_pick"] >= HOVER_THROTTLE_SECONDS:
            _hover["last_pick"] = now
            muscle, polylines = pick_muscle_strings(context, event.mouse_region_x, event.mouse_region_y)
            if muscle != _hover["muscle"] or polylines != _hover["points"]:
                _hover["muscle"] = muscle
                _hover["points"] = polylines
                context.area.tag_redraw()
        return {"PASS_THROUGH"}


def _draw_hover():
    context = bpy.context
    if not contract_mode(context) or not ct_rig.solver_running():
        return
    muscle = _hover["muscle"]
    if muscle is None or not _hover["points"]:
        return
    color = HELD_COLOR if _held.get(muscle, 0.0) > 0.0 else HOVER_COLOR
    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    shader.uniform_float("lineWidth", 4.0)
    shader.uniform_float("viewportSize", (context.region.width, context.region.height))
    shader.uniform_float("color", color)
    gpu.state.blend_set("ALPHA")
    for polyline in _hover["points"]:
        if len(polyline) < 2:
            continue
        batch = batch_for_shader(shader, "LINE_STRIP", {"pos": [tuple(p) for p in polyline]})
        batch.draw(shader)
    gpu.state.blend_set("NONE")


# ---------------------------------------------------------------------------
# The operator


class BIOMECHANICS_OT_ct_contract_hold(bpy.types.Operator):
    """Hold the left mouse on a muscle string to contract it, the right mouse to release it"""

    bl_idname = "biomechanics.ct_contract_hold"
    bl_label = "Contract Muscle (hold)"
    bl_options = {"REGISTER", "INTERNAL"}

    release: bpy.props.BoolProperty(name="Release", default=False, options={"HIDDEN"})  # type: ignore[valid-type]

    _timer = None
    _muscle = None
    _button = None
    _started = 0.0
    _last = 0.0

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type == "VIEW_3D" and ct_rig.solver_running() and contract_mode(context)

    def invoke(self, context, event):
        muscle = pick_muscle(context, event.mouse_region_x, event.mouse_region_y)
        if muscle is None:
            return {"PASS_THROUGH"}
        self._muscle = muscle
        self._button = event.type
        self._started = self._last = time.monotonic()
        _held.setdefault(muscle, 0.0)
        scene = context.scene
        if hasattr(scene, "biomechanics_ct_test_muscle"):
            try:
                scene.biomechanics_ct_test_muscle = muscle
            except (TypeError, ValueError):
                pass
        self._timer = context.window_manager.event_timer_add(TIMER_SECONDS, window=context.window)
        context.window_manager.modal_handler_add(self)
        _running.add(self)
        self._show(context)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if self not in _running or not ct_rig.solver_running():
            return self._finish(context) if self in _running else {"CANCELLED"}
        if event.type == "TIMER":
            now = time.monotonic()
            dt = now - self._last
            self._last = now
            rate = -RAMP_DOWN_PER_SECOND if self.release else RAMP_UP_PER_SECOND
            value = float(np.clip(_held.get(self._muscle, 0.0) + rate * dt, 0.0, 1.0))
            _held[self._muscle] = value
            self._send()
            self._show(context)
            return {"RUNNING_MODAL"}
        if event.type == self._button and event.value == "RELEASE":
            if self.release and time.monotonic() - self._started < QUICK_CLICK_SECONDS:
                _held[self._muscle] = 0.0
                self._send()
            return self._finish(context)
        if event.type == "ESC":
            return self._finish(context)
        return {"RUNNING_MODAL"}

    def _send(self):
        if ct_rig.solver_running():
            ct_rig._link.set_activations({muscle: value for muscle, value in _held.items() if value > 0.0})

    def _show(self, context):
        value = _held.get(self._muscle, 0.0)
        others = sum(1 for muscle, held in _held.items() if held > 0.0 and muscle != self._muscle)
        extra = f"  (+{others} other muscle{'s' if others != 1 else ''} active)" if others else ""
        context.area.header_text_set(f"{self._muscle}: {value:.0%}{extra}   hold LMB to contract, RMB to release")
        context.area.tag_redraw()

    def _finish(self, context):
        _running.discard(self)
        if self._timer is not None:
            try:
                context.window_manager.event_timer_remove(self._timer)
            except (ReferenceError, RuntimeError):
                pass
            self._timer = None
        if _held.get(self._muscle, 0.0) <= 0.0:
            _held.pop(self._muscle, None)
        area = getattr(context, "area", None)
        if area is not None:
            try:
                area.header_text_set(None)
                area.tag_redraw()
            except (ReferenceError, RuntimeError):
                pass
        return {"FINISHED"}

    def modal_cancelled(self, context):
        """Called from unregister: drop the timer so no modal survives an add-on reload."""
        self._finish(context)
        return {"CANCELLED"}


class BIOMECHANICS_OT_ct_release_all(bpy.types.Operator):
    """Set every muscle's activation back to zero"""

    bl_idname = "biomechanics.ct_release_all"
    bl_label = "Release All Muscles"

    @classmethod
    def poll(cls, context):
        return ct_rig.solver_running()

    def execute(self, _context):
        release_all()
        return {"FINISHED"}


CLASSES = (BIOMECHANICS_OT_ct_contract_hold, BIOMECHANICS_OT_ct_release_all, BIOMECHANICS_OT_ct_contract_hover)


def register():
    global _draw_handle
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    _draw_handle = bpy.types.SpaceView3D.draw_handler_add(_draw_hover, (), "WINDOW", "POST_VIEW")
    window_manager = bpy.context.window_manager
    keyconfig = window_manager.keyconfigs.addon if window_manager else None
    if keyconfig is None:
        return
    keymap = keyconfig.keymaps.new(name="3D View", space_type="VIEW_3D")
    press = keymap.keymap_items.new(BIOMECHANICS_OT_ct_contract_hold.bl_idname, "LEFTMOUSE", "PRESS", any=True)
    press.properties.release = False
    release = keymap.keymap_items.new(BIOMECHANICS_OT_ct_contract_hold.bl_idname, "RIGHTMOUSE", "PRESS", any=True)
    release.properties.release = True
    hover = keymap.keymap_items.new(BIOMECHANICS_OT_ct_contract_hover.bl_idname, "MOUSEMOVE", "ANY", any=True)
    _keymaps.extend([(keymap, press), (keymap, release), (keymap, hover)])


def unregister():
    global _draw_handle
    # A hold still running during a reload would keep a timer and a dead class alive.
    for operator in list(_running):
        try:
            operator.modal_cancelled(bpy.context)
        except Exception:  # noqa: BLE001 - unloading must not fail
            pass
    _running.clear()
    for keymap, item in _keymaps:
        try:
            keymap.keymap_items.remove(item)
        except (ReferenceError, RuntimeError):
            pass
    _keymaps.clear()
    _held.clear()
    _hover.update({"muscle": None, "points": []})
    if _draw_handle is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(_draw_handle, "WINDOW")
        except (ReferenceError, RuntimeError, ValueError):
            pass
        _draw_handle = None
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
