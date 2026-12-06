"""Ribs by hand: swing a rib about its joint, re-seat ribs, and ribs that follow a moved vertebra.

A rib is a plain mesh object, so Blender's G and R move it freely. These tools keep the
costovertebral joint where it is:

  Swing Rib (modal)      rotates the active rib about its head. F = free (default): drag in any
                         direction and the rib turns like a trackball, all three directions;
                         H = only about the rib's hinge axis (head -> tubercle, the natural swing),
                         T = twist about the rib's own length (head -> tip), V = view axis,
                         X / Y / Z = world axes; Shift = fine;
                         left click / Enter keeps, right click / Esc puts it back. The rib's
                         cartilage piece rides along.
  Re-seat Ribs           puts the head of every selected rib (all ribs if none selected) back where
                         its vertebra holds it, keeping the rib's swing: the head is treated as
                         rigidly attached to the vertebra it articulates with.
  Ribs to Scan           turns every selected rib (all ribs if none selected) back to how it sat on
                         its own vertebra in the scan, wherever that vertebra is now.
  Ribs follow vertebra   while on, a vertebra you move by hand (G / R) takes its two ribs and
                         their cartilage with it. Off while the solver runs; pose loads are ignored.
  Keep ribs on joint     while on, a rib you rotate with Blender's own R (also R R trackball)
                         turns about its head instead of its origin: the head stays on the
                         vertebra, the rest of the rotation is kept. G cannot pull it off either.

Joint points come from the costovertebral ("Radiate") and costotransverse ligament strings, so
Draw Strings must have run. Nothing here changes the solver or the saved poses.
"""

import math
import re

import blf  # pyright: ignore[reportMissingImports]
import bpy  # pyright: ignore[reportMissingImports]
import gpu  # pyright: ignore[reportMissingImports]
from gpu_extras.batch import batch_for_shader  # pyright: ignore[reportMissingImports]
import numpy as np
from bpy.app.handlers import persistent  # pyright: ignore[reportMissingImports]
from mathutils import Matrix, Vector  # pyright: ignore[reportMissingImports]

from . import ct_rig, rib_alignment

RIB_RE = re.compile(r"^rib_(left|right)_(\d+)$")


def _delta(obj):
    neutral = np.asarray(ct_rig.neutral_matrix(obj), dtype=np.float64)
    return np.array(obj.matrix_world, dtype=np.float64) @ np.linalg.inv(neutral)


def joint_points(scene):
    """{rib: {"vertebra", "head", "tubercle"}} with neutral-world rib-side points of the joint strings."""
    out = {}
    for spec in ct_rig.string_specs(scene):
        if spec.get("kind") != "ligament":
            continue
        label = spec.get("label", "")
        key = "head" if label.startswith("Radiate") else "tubercle" if label.startswith("Costotransverse") else None
        if key is None:
            continue
        rib = next((b for b, _p in spec["points"] if RIB_RE.match(b)), None)
        vert = next((b for b, _p in spec["points"] if b.startswith("vertebrae_")), None)
        if rib is None:
            continue
        entry = out.setdefault(rib, {"vertebra": None, "head": [], "tubercle": []})
        own = f"vertebrae_T{RIB_RE.match(rib).group(2)}" if RIB_RE.match(rib) else None
        if vert == own or entry["vertebra"] is None:
            entry["vertebra"] = vert  # the rib's own vertebra (ribs 2-9 also tie to the one above)
        for b, p in spec["points"]:
            if b == rib:
                entry[key].append(np.asarray(p, dtype=np.float64))
    for rib, entry in out.items():
        for key in ("head", "tubercle"):
            entry[key] = np.mean(entry[key], axis=0) if entry[key] else None
    return out


def _cartilage_of(rib):
    m = RIB_RE.match(rib)
    return bpy.data.objects.get(f"costal_cartilage_{m.group(1)}_{m.group(2)}") if m else None


def _apply(obj, T):
    obj.matrix_world = Matrix((T @ np.array(obj.matrix_world, dtype=np.float64)).tolist())


def is_rib(obj):
    return obj is not None and obj.type == "MESH" and RIB_RE.match(obj.name) is not None


# ---------------------------------------------------------------- collision guard

GUARD_POINTS = 700
GUARD_SLACK_MM = 0.5  # how much deeper than at the start a rib may press into a neighbour


class RibGuard:
    """Fast overlap test for one rib against its neighbours (vertebrae, ribs above and below,
    sternum, shoulder blade) with their precomputed distance fields. Overlap that is already
    there when the rib is grabbed (the joint contacts) is allowed; anything deeper is not."""

    def __init__(self, scene, rib):
        m = RIB_RE.match(rib.name)
        side, level = m.group(1), int(m.group(2))
        names = [f"vertebrae_T{n}" for n in (level - 1, level, level + 1)]
        names += [f"rib_{side}_{n}" for n in (level - 1, level + 1)] + ["sternum", f"scapula_{side}", f"clavicula_{side}"]
        self.neighbours = []
        for name in names:
            obj = bpy.data.objects.get(name)
            field = ct_rig.bone_field(obj, scene, compute=False) if obj is not None else None
            if field is not None:
                self.neighbours.append((obj, field))
        vertices, _triangles = ct_rig.proxy_geometry(rib, scene)
        step = max(1, len(vertices) // GUARD_POINTS)
        self.points = np.asarray(vertices[::step], dtype=np.float64)
        self.units = ct_rig._units(scene)
        self.baseline = self.depths(np.array(rib.matrix_world, dtype=np.float64))

    def depths(self, rib_matrix):
        """{neighbour: deepest overlap in mm (0 = clear)} for the rib at this world matrix."""
        world = self.points @ rib_matrix[:3, :3].T + rib_matrix[:3, 3]
        out = {}
        for obj, field in self.neighbours:
            inv = np.linalg.inv(np.array(obj.matrix_world, dtype=np.float64))
            local = world @ inv[:3, :3].T + inv[:3, 3]
            out[obj.name] = max(0.0, -float(field.sample(local).min())) * self.units
        return out

    def blocked(self, rib_matrix):
        """Name and depth of the neighbour this pose pushes into, or None."""
        for name, depth in self.depths(rib_matrix).items():
            if depth > self.baseline.get(name, 0.0) + GUARD_SLACK_MM:
                return name, depth
        return None


# ---------------------------------------------------------------- overlay (axis buttons, see-through ribs)

MODES = (("FREE", "Free", "F"), ("HINGE", "Hinge", "H"), ("TWIST", "Twist", "T"), ("VIEW", "View", "V"), ("X", "X", "X"), ("Y", "Y", "Y"), ("Z", "Z", "Z"))
COLOR_ACTIVE = (1.0, 0.55, 0.1, 0.9)  # the rib you turn
COLOR_PARTNER = (0.2, 0.85, 1.0, 0.9)  # the same rib on the other side
COLOR_GHOST = (1.0, 0.95, 0.2, 0.7)  # that rib mirrored onto your side: the target shape
COLOR_SCAN = (0.85, 0.85, 0.85, 0.55)  # this rib as it sat on its vertebra in the scan


def _edge_lines(obj, scene, limit=24000):
    """Local edge segment endpoints (2E,3) of the bone's proxy, thinned to about `limit` edges."""
    vertices, triangles = ct_rig.proxy_geometry(obj, scene)
    tri = np.asarray(triangles)
    edges = np.unique(np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1), axis=0)
    edges = edges[:: max(1, len(edges) // limit)]
    return np.asarray(vertices, dtype=np.float64)[edges.ravel()]


def _to_world(local, matrix):
    m = np.array(matrix, dtype=np.float64)
    return local @ m[:3, :3].T + m[:3, 3]


_planes = {}


def _mirror_plane(scene, vertebra, fallback_point):
    """(normal, point) in world of the vertebra's own left-right mirror plane, carried with it
    (fitted on the scan by tools/ct/vertebra_mirror_planes.py); world x through the head if missing."""
    import json
    import os

    path = ct_rig._cache_path(scene, "vertebra_mirror_planes.json")
    if not _planes and os.path.exists(path):
        with open(path) as handle:
            _planes.update(json.load(handle))
    plane = _planes.get(vertebra.name) if vertebra is not None else None
    if plane is None:
        return np.array([1.0, 0.0, 0.0]), np.asarray(fallback_point, dtype=np.float64)
    m = np.array(vertebra.matrix_world, dtype=np.float64)
    normal = rib_alignment.unit(m[:3, :3] @ np.asarray(plane["normal"]))
    point = m[:3, :3] @ np.asarray(plane["point"]) + m[:3, 3]
    return normal, point


def partner_name(rib):
    m = RIB_RE.match(rib)
    return f"rib_{'right' if m.group(1) == 'left' else 'left'}_{m.group(2)}" if m else None


def _draw_lines(points, color):
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    batch = batch_for_shader(shader, "LINES", {"pos": [tuple(p) for p in points]})
    shader.bind()
    shader.uniform_float("color", color)
    batch.draw(shader)


def _draw_rect(x0, y0, x1, y1, color):
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    batch = batch_for_shader(shader, "TRIS", {"pos": [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]}, indices=[(0, 1, 2), (0, 2, 3)])
    shader.bind()
    shader.uniform_float("color", color)
    batch.draw(shader)


# ---------------------------------------------------------------- swing


_running_swings = []  # live Swing Rib runs, so an add-on reload can end them cleanly


def _end_running_swings():
    """Put back the rib of any swing still running and clear its overlay (used on unregister)."""
    for op in list(_running_swings):
        try:
            for o, m in zip(op.objects, op.start_all):
                o.matrix_world = Matrix(m.tolist())
            for handle in (getattr(op, "_draw_view", None), getattr(op, "_draw_pixel", None)):
                if handle is not None:
                    bpy.types.SpaceView3D.draw_handler_remove(handle, "WINDOW")
        except Exception:  # noqa: BLE001 - the operator may already be half gone
            pass
    _running_swings.clear()
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.header_text_set(None)
                area.tag_redraw()


class BIOMECHANICS_OT_ct_swing_rib(bpy.types.Operator):
    """Rotate the active rib about its costovertebral joint: drag in any direction (F free), or H hinge, T twist, V view, X/Y/Z world axes; Shift fine"""

    bl_idname = "biomechanics.ct_swing_rib"
    bl_label = "Swing Rib"
    bl_options = {"REGISTER", "UNDO", "BLOCKING", "GRAB_CURSOR"}

    @classmethod
    def poll(cls, context):
        return ct_rig.is_ct_scene(context.scene) and is_rib(context.active_object) and not ct_rig.solver_running()

    def invoke(self, context, event):
        obj = context.active_object
        points = joint_points(context.scene).get(obj.name)
        if not points or points["head"] is None:
            self.report({"ERROR"}, f"no costovertebral string on {obj.name}: draw the strings first")
            return {"CANCELLED"}
        D = _delta(obj)
        self.head = D[:3, :3] @ points["head"] + D[:3, 3]
        tub = points["tubercle"]
        self.hinge = rib_alignment.unit(D[:3, :3] @ (tub - points["head"])) if tub is not None else np.array([1.0, 0.0, 0.0])
        verts = np.empty(len(obj.data.vertices) * 3)
        obj.data.vertices.foreach_get("co", verts)
        world = verts.reshape(-1, 3) @ np.array(obj.matrix_world)[:3, :3].T + np.array(obj.matrix_world)[:3, 3]
        tip = world[int(np.argmax(np.linalg.norm(world - self.head, axis=1)))]
        self.length_axis = rib_alignment.unit(tip - self.head)
        self.start = np.array(obj.matrix_world, dtype=np.float64)
        self.objects = [obj] + [c for c in (_cartilage_of(obj.name),) if c is not None]
        self.start_all = [np.array(o.matrix_world, dtype=np.float64) for o in self.objects]
        self.guard = RibGuard(context.scene, obj) if context.scene.biomechanics_ribs_guard else None
        self.hit = None
        self.mode = "FREE"
        self.mouse0 = (event.mouse_x, event.mouse_y)
        self.angle = 0.0
        self.free = np.eye(3)
        self.base = np.eye(3)  # turn already made in earlier modes; switching keeps it
        self.buttons = []
        # see-through ribs: the one you turn, its partner on the other side, and the partner
        # mirrored across the body midline (the shape to match)
        scene = context.scene
        self.active_lines = _edge_lines(obj, scene)
        # the scan as reference: this rib where it sat on its vertebra in the scan, carried by the vertebra now
        self.scan_world = None
        self.scan_head_gap = None
        vert_obj = bpy.data.objects.get((points or {}).get("vertebra") or "")
        if vert_obj is not None:
            Dv = _delta(vert_obj)
            neutral = np.asarray(ct_rig.neutral_matrix(obj), dtype=np.float64)
            self.scan_world = _to_world(self.active_lines, Dv @ neutral)
            scan_head = Dv[:3, :3] @ points["head"] + Dv[:3, 3]
            self.scan_head_gap = float(np.linalg.norm(self.head - scan_head) * ct_rig._units(scene))
        partner = bpy.data.objects.get(partner_name(obj.name) or "")
        self.partner_world = self.ghost_world = None
        self.joint_offset = None
        if partner is not None:
            self.partner_world = _to_world(_edge_lines(partner, scene), partner.matrix_world)
            vert = bpy.data.objects.get((points or {}).get("vertebra") or "")
            normal, point = _mirror_plane(scene, vert, self.head)
            ghost = self.partner_world - 2.0 * np.outer((self.partner_world - point) @ normal, normal)
            # anchor the mirrored rib on this rib's own joint: its head goes where this head is
            partner_points = joint_points(scene).get(partner.name)
            if partner_points and partner_points["head"] is not None:
                Dp = _delta(partner)
                partner_head = Dp[:3, :3] @ partner_points["head"] + Dp[:3, 3]
                ghost_head = partner_head - 2.0 * ((partner_head - point) @ normal) * normal
                shift = self.head - ghost_head
                self.joint_offset = float(np.linalg.norm(shift) * ct_rig._units(scene))
                ghost = ghost + shift
            self.ghost_world = ghost
        args = (self, context)
        self._draw_view = bpy.types.SpaceView3D.draw_handler_add(_SwingOverlay.view, args, "WINDOW", "POST_VIEW")
        self._draw_pixel = bpy.types.SpaceView3D.draw_handler_add(_SwingOverlay.pixel, args, "WINDOW", "POST_PIXEL")
        context.window_manager.modal_handler_add(self)
        _running_swings.append(self)
        self._status(context)
        return {"RUNNING_MODAL"}

    def _finish(self, context):
        if self in _running_swings:
            _running_swings.remove(self)
        for handle in (getattr(self, "_draw_view", None), getattr(self, "_draw_pixel", None)):
            if handle is not None:
                bpy.types.SpaceView3D.draw_handler_remove(handle, "WINDOW")
        self._draw_view = self._draw_pixel = None
        context.area.header_text_set(None)
        context.area.tag_redraw()

    def _button_at(self, event):
        x, y = event.mouse_region_x, event.mouse_region_y
        for (x0, y0, x1, y1), mode in self.buttons:
            if x0 <= x <= x1 and y0 <= y <= y1:
                return mode
        return None

    def _delta(self, context):
        """The turn of the current mode (on top of `base`)."""
        return self.free if self.mode == "FREE" else rib_alignment.rotation_about(self._axis(context), self.angle)

    def _total_degrees(self, context):
        R = self._delta(context) @ self.base
        return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))

    def _switch(self, context, event, mode):
        # keep what this mode did, then start the new mode from there
        self.base = self._delta(context) @ self.base
        self.mode = mode
        self.free = np.eye(3)
        self.angle = 0.0
        self.mouse0 = (event.mouse_x, event.mouse_y)
        self._set(context)
        self._status(context)

    def _axis(self, context):
        if self.mode == "HINGE":
            return self.base @ self.hinge  # the rib's own axes turn with it
        if self.mode == "TWIST":
            return self.base @ self.length_axis
        if self.mode == "VIEW":
            v = context.region_data.view_rotation @ Vector((0.0, 0.0, 1.0))
            return np.array(v, dtype=np.float64)
        return {"X": np.array([1.0, 0, 0]), "Y": np.array([0, 1.0, 0]), "Z": np.array([0, 0, 1.0])}[self.mode]

    def _status(self, context):
        if self.mode == "FREE":
            what = f"free, {self._total_degrees(context):.1f} deg in all"
        else:
            what = f"{math.degrees(self.angle):+.1f} deg about {self.mode.lower()} axis, {self._total_degrees(context):.1f} deg in all"
        if self.hit is not None:
            what += f"  BLOCKED by {self.hit[0]} ({self.hit[1]:.1f} mm)"
        context.area.header_text_set(f"Swing {context.active_object.name}: {what}  |  F free  H hinge  T twist  V view  X Y Z  |  Shift fine  |  LMB/Enter keep  RMB/Esc back")

    def _view_axes(self, context):
        rot = context.region_data.view_rotation
        right = np.array(rot @ Vector((1.0, 0.0, 0.0)), dtype=np.float64)
        up = np.array(rot @ Vector((0.0, 1.0, 0.0)), dtype=np.float64)
        return right, up

    def _transform(self, context, R):
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = self.head - R @ self.head
        return T

    def _set(self, context, R=None):
        """Place the rib; with the guard on, a pose that pushes into a neighbour is refused."""
        if R is None:
            R = self._delta(context)
        T = self._transform(context, R @ self.base)
        if self.guard is not None:
            self.hit = self.guard.blocked(T @ self.start_all[0])
            if self.hit is not None:
                return False
        for o, m in zip(self.objects, self.start_all):
            o.matrix_world = Matrix((T @ m).tolist())
        return True

    def modal(self, context, event):
        if event.type == "MOUSEMOVE":
            scale = 0.002 if event.shift else 0.01
            if self.mode == "FREE":
                # trackball: horizontal drag turns about the view's up axis, vertical about its right
                # axis, accumulated, so any 3D orientation is reachable
                dx = (event.mouse_x - event.mouse_prev_x) * scale
                dy = (event.mouse_y - event.mouse_prev_y) * scale
                right, up = self._view_axes(context)
                step = rib_alignment.rotation_about(up, dx) @ rib_alignment.rotation_about(right, -dy)
                if self._set(context, step @ self.free):
                    self.free = step @ self.free
            else:
                wanted = (event.mouse_x - self.mouse0[0]) * scale
                if self._set(context, rib_alignment.rotation_about(self._axis(context), wanted)):
                    self.angle = wanted
            self._status(context)
        elif event.type in {"F", "H", "T", "V", "X", "Y", "Z"} and event.value == "PRESS":
            self._switch(context, event, {"F": "FREE", "H": "HINGE", "T": "TWIST", "V": "VIEW"}.get(event.type, event.type))
        elif event.type == "LEFTMOUSE" and event.value == "PRESS" and self._button_at(event):
            self._switch(context, event, self._button_at(event))  # a click on the axis bar picks the axis
        elif event.type in {"LEFTMOUSE", "RET", "NUMPAD_ENTER"} and event.value == "PRESS":
            self._finish(context)
            return {"FINISHED"}
        elif event.type in {"RIGHTMOUSE", "ESC"} and event.value == "PRESS":
            for o, m in zip(self.objects, self.start_all):
                o.matrix_world = Matrix(m.tolist())
            self._finish(context)
            return {"CANCELLED"}
        context.area.tag_redraw()
        return {"RUNNING_MODAL"}


class _SwingOverlay:
    @staticmethod
    def view(op, context):
        """See-through ribs, drawn on top of everything."""
        try:
            gpu.state.depth_test_set("NONE")
            gpu.state.blend_set("ALPHA")
            gpu.state.line_width_set(1.5)
            if getattr(op, "scan_world", None) is not None:
                _draw_lines(op.scan_world, COLOR_SCAN)
            if op.ghost_world is not None:
                _draw_lines(op.ghost_world, COLOR_GHOST)
            if op.partner_world is not None:
                _draw_lines(op.partner_world, COLOR_PARTNER)
            _draw_lines(_to_world(op.active_lines, op.objects[0].matrix_world), COLOR_ACTIVE)
        finally:
            gpu.state.line_width_set(1.0)
            gpu.state.blend_set("NONE")
            gpu.state.depth_test_set("LESS_EQUAL")

    @staticmethod
    def pixel(op, context):
        """Floating axis bar at the bottom of the viewport; the active axis is lit. Click to pick."""
        region = context.region
        system = bpy.context.preferences.system
        k = system.ui_scale * system.pixel_size  # retina screens draw at twice the pixels
        width, height, gap = int(84 * k), int(30 * k), int(6 * k)
        total = len(MODES) * width + (len(MODES) - 1) * gap
        x = (region.width - total) // 2
        y = int(60 * k)
        gpu.state.blend_set("ALPHA")
        op.buttons = []
        font = 0
        blf.size(font, 13 * k)
        for mode, label, key in MODES:
            active = op.mode == mode
            _draw_rect(x, y, x + width, y + height, (0.95, 0.55, 0.1, 0.95) if active else (0.12, 0.12, 0.12, 0.8))
            text = f"{label}  {key}" if label != key else label
            tw, th = blf.dimensions(font, text)
            blf.color(font, 1, 1, 1, 1)
            blf.position(font, x + (width - tw) / 2, y + (height - th) / 2 + 2, 0)
            blf.draw(font, text)
            op.buttons.append(((x, y, x + width, y + height), mode))
            x += width + gap
        # angle and contact read-out above the bar
        total = op._total_degrees(context)
        if op.mode == "FREE":
            info = f"{op.objects[0].name}: free, {total:.1f} deg in all"
        else:
            info = f"{op.objects[0].name}: {math.degrees(op.angle):+.1f} deg about {op.mode.lower()}, {total:.1f} deg in all"
        if op.hit is not None:
            info += f"   BLOCKED by {op.hit[0]} ({op.hit[1]:.1f} mm)"
        blf.size(font, 15 * k)
        tw, _th = blf.dimensions(font, info)
        blf.color(font, *(1.0, 0.35, 0.3, 1.0) if op.hit is not None else (1, 1, 1, 1))
        blf.position(font, (region.width - tw) / 2, y + height + 12 * k, 0)
        blf.draw(font, info)
        legend = "orange: this rib    grey: as in the scan    blue: the other side    yellow: the other side mirrored on this joint"
        if op.joint_offset is not None:
            legend += f"    joints differ {op.joint_offset:.1f} mm"
        if getattr(op, "scan_head_gap", None) is not None:
            legend += f"    head {op.scan_head_gap:.1f} mm from its scan seat"
        blf.size(font, 12 * k)
        tw, _th = blf.dimensions(font, legend)
        blf.color(font, 0.85, 0.85, 0.85, 1)
        blf.position(font, (region.width - tw) / 2, y - 22 * k, 0)
        blf.draw(font, legend)
        gpu.state.blend_set("NONE")


# ---------------------------------------------------------------- re-seat


def reseat(scene, ribs=None):
    """Translate ribs so each head sits where its vertebra holds it. Returns {rib: shift mm}."""
    points = joint_points(scene)
    bones = dict(ct_rig.bone_objects())
    units = ct_rig._units(scene)
    shifts = {}
    for rib, entry in points.items():
        if ribs is not None and rib not in ribs:
            continue
        obj, vert = bones.get(rib), bones.get(entry["vertebra"] or "")
        if obj is None or vert is None or entry["head"] is None:
            continue
        Dr, Dv = _delta(obj), _delta(vert)
        now = Dr[:3, :3] @ entry["head"] + Dr[:3, 3]
        target = Dv[:3, :3] @ entry["head"] + Dv[:3, 3]
        shift = target - now
        T = np.eye(4)
        T[:3, 3] = shift
        _apply(obj, T)
        cart = _cartilage_of(rib)
        if cart is not None:
            _apply(cart, T)
        shifts[rib] = float(np.linalg.norm(shift) * units)
    bpy.context.view_layer.update()
    return shifts


class BIOMECHANICS_OT_ct_reseat_ribs(bpy.types.Operator):
    """Put the head of each selected rib (all ribs if none selected) back on its vertebra, keeping the rib's swing"""

    bl_idname = "biomechanics.ct_reseat_ribs"
    bl_label = "Re-seat Ribs"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return ct_rig.is_ct_scene(context.scene) and not ct_rig.solver_running()

    def execute(self, context):
        selected = [o.name for o in context.selected_objects if is_rib(o)]
        shifts = reseat(context.scene, selected or None)
        if not shifts:
            self.report({"WARNING"}, "no rib with a costovertebral string found")
            return {"CANCELLED"}
        worst = max(shifts.items(), key=lambda kv: kv[1])
        self.report({"INFO"}, f"re-seated {len(shifts)} ribs; largest move {worst[1]:.1f} mm ({worst[0]})")
        return {"FINISHED"}


# ---------------------------------------------------------------- ribs to scan


def ribs_to_scan(ribs=None):
    """Put each rib (and its cartilage) where it sat on its own vertebra in the scan, carried by
    that vertebra's current pose: rib = (vertebra now) @ inv(vertebra scan) @ (rib scan). Ribs 2-9
    also touch the vertebra above; the rib's own level (rib n on T n) is the reference.
    Vertebrae are not moved. Returns {rib: head of the move in mm}."""
    units = None
    moved = {}
    for obj in bpy.data.objects:
        m = RIB_RE.match(obj.name)
        if m is None or obj.type != "MESH" or (ribs is not None and obj.name not in ribs):
            continue
        vert = bpy.data.objects.get(f"vertebrae_T{m.group(2)}")
        if vert is None:
            continue
        Dv = _delta(vert)
        before = np.array(obj.matrix_world, dtype=np.float64)
        target = Dv @ np.asarray(ct_rig.neutral_matrix(obj), dtype=np.float64)
        obj.matrix_world = Matrix(target.tolist())
        cart = _cartilage_of(obj.name)
        if cart is not None:
            cart.matrix_world = Matrix((Dv @ np.asarray(ct_rig.neutral_matrix(cart), dtype=np.float64)).tolist())
        if units is None:
            units = ct_rig._units(bpy.context.scene)
        moved[obj.name] = float(np.linalg.norm(target[:3, 3] - before[:3, 3]) * units)
    bpy.context.view_layer.update()
    _rib_cache()  # Keep ribs on joint: the new pose is the one to hold, not a jump to undo
    return moved


class BIOMECHANICS_OT_ct_ribs_to_scan(bpy.types.Operator):
    """Turn each selected rib (all ribs if none selected) back to how it sat on its own vertebra in the scan, wherever that vertebra is now; vertebrae stay put"""

    bl_idname = "biomechanics.ct_ribs_to_scan"
    bl_label = "Ribs to Scan"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return ct_rig.is_ct_scene(context.scene) and not ct_rig.solver_running()

    def execute(self, context):
        selected = [o.name for o in context.selected_objects if is_rib(o)]
        moved = ribs_to_scan(selected or None)
        if not moved:
            self.report({"WARNING"}, "no rib with its vertebra found")
            return {"CANCELLED"}
        self.report({"INFO"}, f"{len(moved)} ribs set to their scan pose on their vertebra")
        return {"FINISHED"}


# ---------------------------------------------------------------- symmetric joints


def symmetric_joints(scene, levels=None):
    """Move each left/right rib pair so their heads are mirror images about their vertebra's own
    mirror plane, meeting halfway (each head moves half the mismatch; orientations are kept).
    Returns {level: mismatch mm before}."""
    points = joint_points(scene)
    units = ct_rig._units(scene)
    done = {}
    for level in range(1, 13):
        if levels is not None and level not in levels:
            continue
        left, right = bpy.data.objects.get(f"rib_left_{level}"), bpy.data.objects.get(f"rib_right_{level}")
        pl, pr = points.get(f"rib_left_{level}"), points.get(f"rib_right_{level}")
        if left is None or right is None or not pl or not pr or pl["head"] is None or pr["head"] is None:
            continue
        vert = bpy.data.objects.get(pl["vertebra"] or pr["vertebra"] or "")
        Dl, Dr = _delta(left), _delta(right)
        head_l = Dl[:3, :3] @ pl["head"] + Dl[:3, 3]
        head_r = Dr[:3, :3] @ pr["head"] + Dr[:3, 3]
        normal, point = _mirror_plane(scene, vert, 0.5 * (head_l + head_r))

        def mirror(x):
            return x - 2.0 * ((x - point) @ normal) * normal

        target_l = 0.5 * (head_l + mirror(head_r))
        target_r = mirror(target_l)
        done[level] = float(np.linalg.norm(head_l - mirror(head_r)) * units)
        for obj, head, target in ((left, head_l, target_l), (right, head_r, target_r)):
            T = np.eye(4)
            T[:3, 3] = target - head
            _apply(obj, T)
            cart = _cartilage_of(obj.name)
            if cart is not None:
                _apply(cart, T)
    bpy.context.view_layer.update()
    return done


class BIOMECHANICS_OT_ct_symmetric_rib_joints(bpy.types.Operator):
    """Make the rib-spine joints symmetric: each left/right pair's heads move to mirror positions on their vertebra (halfway each); selected ribs' levels, or all"""

    bl_idname = "biomechanics.ct_symmetric_rib_joints"
    bl_label = "Symmetric Rib Joints"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return ct_rig.is_ct_scene(context.scene) and not ct_rig.solver_running()

    def execute(self, context):
        levels = {int(RIB_RE.match(o.name).group(2)) for o in context.selected_objects if is_rib(o)} or None
        done = symmetric_joints(context.scene, levels)
        if not done:
            self.report({"WARNING"}, "no rib pair with joint strings found")
            return {"CANCELLED"}
        worst = max(done.items(), key=lambda kv: kv[1])
        self.report({"INFO"}, f"{len(done)} rib pairs made symmetric; largest mismatch was {worst[1]:.1f} mm (rib {worst[0]})")
        return {"FINISHED"}


# ---------------------------------------------------------------- follow the vertebra

_last = {}
_busy = False
VERT_RE = re.compile(r"^vertebrae_T(\d+)$")


def _refresh_cache():
    for obj in bpy.data.objects:
        if VERT_RE.match(obj.name):
            _last[obj.name] = np.array(obj.matrix_world, dtype=np.float64)


@persistent
def _follow(scene, depsgraph):
    global _busy
    if _busy or not getattr(scene, "biomechanics_ribs_follow", False) or ct_rig.solver_running():
        return
    moved = [u.id.name for u in depsgraph.updates if isinstance(u.id, bpy.types.Object) and u.is_updated_transform]
    if not moved:
        return
    if len(moved) > 6:  # pose load, solver step or script: not a hand move
        _refresh_cache()
        return
    verts = [n for n in moved if VERT_RE.match(n)]
    if not verts:
        return
    _busy = True
    try:
        for name in verts:
            obj = bpy.data.objects.get(name)
            now = np.array(obj.matrix_world, dtype=np.float64)
            last = _last.get(name)
            _last[name] = now
            if last is None or np.allclose(now, last, atol=1e-9):
                continue
            T = now @ np.linalg.inv(last)
            level = int(VERT_RE.match(name).group(1))
            # its own ribs follow fully; ribs 2-9 one level below hang their heads on this vertebra
            # too (between two vertebrae), so they follow half the move
            followers = [(level, 1.0)] + ([(level + 1, 0.5)] if 2 <= level + 1 <= 9 else [])
            for rib_level, share in followers:
                part = T if share >= 1.0 else _partial(T, share)
                for rib in (f"rib_left_{rib_level}", f"rib_right_{rib_level}"):
                    r = bpy.data.objects.get(rib)
                    if r is not None:
                        _apply(r, part)
                        cart = _cartilage_of(rib)
                        if cart is not None:
                            _apply(cart, part)
    finally:
        _busy = False


_rib_last = {}


def _rib_cache():
    for obj in bpy.data.objects:
        if RIB_RE.match(obj.name):
            _rib_last[obj.name] = np.array(obj.matrix_world, dtype=np.float64)


_joints = {}
_guards = {}


@persistent
def _keep_attached(scene, depsgraph):
    """A rib turned with Blender's R (about its origin) is moved back so its head stays where it
    was: the rotation is kept and the rib stays on its joint (Re-seat Ribs snaps heads exactly)."""
    global _busy
    if _busy or not getattr(scene, "biomechanics_ribs_keep_joint", False) or ct_rig.solver_running():
        return
    moved = [u.id.name for u in depsgraph.updates if isinstance(u.id, bpy.types.Object) and u.is_updated_transform]
    if not moved:
        return
    if len(moved) > 6:
        _rib_cache()
        _guards.clear()
        return
    ribs = [n for n in moved if RIB_RE.match(n)]
    if not ribs:
        return
    if not _joints:
        _joints.update(joint_points(scene))
    _busy = True
    try:
        bones = dict(ct_rig.bone_objects())
        for name in ribs:
            entry = _joints.get(name)
            obj, vert = bpy.data.objects.get(name), bones.get((entry or {}).get("vertebra") or "")
            if entry is None or entry["head"] is None or obj is None or vert is None:
                continue
            now = np.array(obj.matrix_world, dtype=np.float64)
            last = _rib_last.get(name, now)
            Dr = _delta(obj)
            neutral = np.asarray(ct_rig.neutral_matrix(obj), dtype=np.float64)
            D_last = last @ np.linalg.inv(neutral)
            head_now = Dr[:3, :3] @ entry["head"] + Dr[:3, 3]
            target = D_last[:3, :3] @ entry["head"] + D_last[:3, 3]  # where the head was: no jump
            shift = target - head_now
            if np.linalg.norm(shift) > 1e-7:
                T = np.eye(4)
                T[:3, 3] = shift
                _apply(obj, T)
            if getattr(scene, "biomechanics_ribs_guard", False):
                guard = _guards.get(name)
                if guard is None:
                    # baseline taken at the last accepted pose
                    current = obj.matrix_world.copy()
                    obj.matrix_world = Matrix(last.tolist())
                    guard = _guards[name] = RibGuard(scene, obj)
                    obj.matrix_world = current
                hit = guard.blocked(np.array(obj.matrix_world, dtype=np.float64))
                if hit is not None:  # refuse: back to the last pose that was clear
                    obj.matrix_world = Matrix(last.tolist())
                    scene["biomechanics_rib_guard_hit"] = f"{name} stopped by {hit[0]} ({hit[1]:.1f} mm)"
                    continue
            cart = _cartilage_of(name)
            if cart is not None:  # the cartilage rides with the rib's whole change
                final = np.array(obj.matrix_world, dtype=np.float64)
                _apply(cart, final @ np.linalg.inv(last))
            _rib_last[name] = np.array(obj.matrix_world, dtype=np.float64)
    finally:
        _busy = False


def _toggle_keep(self, context):
    _joints.clear()
    _guards.clear()
    if self.biomechanics_ribs_keep_joint:
        _rib_cache()


def _partial(T, share):
    """`share` of the rigid motion T (rotation slerped from identity, translation scaled)."""
    m = Matrix(T.tolist())
    location, rotation, _scale = m.decompose()
    from mathutils import Quaternion  # pyright: ignore[reportMissingImports]

    part = Matrix.Translation(location * share) @ Quaternion().slerp(rotation, share).to_matrix().to_4x4()
    return np.array(part, dtype=np.float64)


def _toggle_follow(self, context):
    if self.biomechanics_ribs_follow:
        _refresh_cache()


# ---------------------------------------------------------------- panel


def draw_rib_tools(layout, context):
    box = layout.box()
    box.label(text="Ribs by hand", icon="ORIENTATION_GIMBAL")
    row = box.row(align=True)
    row.operator("biomechanics.ct_swing_rib", icon="DRIVER_ROTATIONAL_DIFFERENCE")
    row.operator("biomechanics.ct_reseat_ribs", icon="SNAP_ON")
    box.operator("biomechanics.ct_ribs_to_scan", icon="LOOP_BACK")
    box.operator("biomechanics.ct_symmetric_rib_joints", icon="MOD_MIRROR")
    box.prop(context.scene, "biomechanics_ribs_follow")
    box.prop(context.scene, "biomechanics_ribs_keep_joint")
    box.prop(context.scene, "biomechanics_ribs_guard")
    hit = context.scene.get("biomechanics_rib_guard_hit")
    if context.scene.biomechanics_ribs_guard and hit:
        box.label(text=hit, icon="ERROR")
    if context.scene.biomechanics_ribs_keep_joint:
        box.label(text="Select a rib, R (or R R for free) rotates it about its joint", icon="INFO")
    box.operator("biomechanics.ct_align_ribs", icon="MOD_MIRROR")


CLASSES = (BIOMECHANICS_OT_ct_swing_rib, BIOMECHANICS_OT_ct_reseat_ribs, BIOMECHANICS_OT_ct_ribs_to_scan, BIOMECHANICS_OT_ct_symmetric_rib_joints)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.biomechanics_ribs_follow = bpy.props.BoolProperty(
        name="Ribs follow vertebra", default=False, update=_toggle_follow,
        description="A vertebra moved by hand takes its two ribs and their cartilage with it (off while the solver runs)")
    bpy.types.Scene.biomechanics_ribs_keep_joint = bpy.props.BoolProperty(
        name="Keep ribs on joint", default=False, update=_toggle_keep,
        description="A rib rotated with R (or R R) turns about its head: it stays attached to its vertebra")
    bpy.types.Scene.biomechanics_ribs_guard = bpy.props.BoolProperty(
        name="Stop ribs at bone contact", default=True,
        description="While you rotate a rib, refuse any turn that pushes it into its vertebrae, the ribs above and below, the sternum or the shoulder blade")
    for handler in (_follow, _keep_attached):
        if handler not in bpy.app.handlers.depsgraph_update_post:
            bpy.app.handlers.depsgraph_update_post.append(handler)


def unregister():
    _end_running_swings()
    for handler in (_follow, _keep_attached):
        if handler in bpy.app.handlers.depsgraph_update_post:
            bpy.app.handlers.depsgraph_update_post.remove(handler)
    del bpy.types.Scene.biomechanics_ribs_follow
    for prop in ("biomechanics_ribs_keep_joint", "biomechanics_ribs_guard"):
        if hasattr(bpy.types.Scene, prop):
            delattr(bpy.types.Scene, prop)
    for cls in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass  # class replaced by a module reload: nothing left to unregister
