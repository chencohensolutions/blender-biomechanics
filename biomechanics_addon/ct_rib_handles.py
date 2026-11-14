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

import bpy  # pyright: ignore[reportMissingImports]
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
        entry = out.setdefault(rib, {"vertebra": vert, "head": [], "tubercle": []})
        entry["vertebra"] = entry["vertebra"] or vert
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


# ---------------------------------------------------------------- swing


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
        self.mode = "FREE"
        self.mouse0 = (event.mouse_x, event.mouse_y)
        self.angle = 0.0
        self.free = np.eye(3)
        context.window_manager.modal_handler_add(self)
        self._status(context)
        return {"RUNNING_MODAL"}

    def _axis(self, context):
        if self.mode == "HINGE":
            return self.hinge
        if self.mode == "TWIST":
            return self.length_axis
        if self.mode == "VIEW":
            v = context.region_data.view_rotation @ Vector((0.0, 0.0, 1.0))
            return np.array(v, dtype=np.float64)
        return {"X": np.array([1.0, 0, 0]), "Y": np.array([0, 1.0, 0]), "Z": np.array([0, 0, 1.0])}[self.mode]

    def _status(self, context):
        if self.mode == "FREE":
            turned = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(self.free) - 1) / 2))))
            what = f"{turned:.1f} deg, free"
        else:
            what = f"{math.degrees(self.angle):+.1f} deg about {self.mode.lower()} axis"
        context.area.header_text_set(f"Swing {context.active_object.name}: {what}  |  F free  H hinge  T twist  V view  X Y Z  |  Shift fine  |  LMB/Enter keep  RMB/Esc back")

    def _view_axes(self, context):
        rot = context.region_data.view_rotation
        right = np.array(rot @ Vector((1.0, 0.0, 0.0)), dtype=np.float64)
        up = np.array(rot @ Vector((0.0, 1.0, 0.0)), dtype=np.float64)
        return right, up

    def _set(self, context):
        R = self.free if self.mode == "FREE" else rib_alignment.rotation_about(self._axis(context), self.angle)
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = self.head - R @ self.head
        for o, m in zip(self.objects, self.start_all):
            o.matrix_world = Matrix((T @ m).tolist())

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
                self.free = step @ self.free
            else:
                self.angle = (event.mouse_x - self.mouse0[0]) * scale
            self._set(context)
            self._status(context)
        elif event.type in {"F", "H", "T", "V", "X", "Y", "Z"} and event.value == "PRESS":
            self.mode = {"F": "FREE", "H": "HINGE", "T": "TWIST", "V": "VIEW"}.get(event.type, event.type)
            if self.mode != "FREE":
                self.free = np.eye(3)
            self.angle = 0.0
            self.mouse0 = (event.mouse_x, event.mouse_y)
            self._set(context)
            self._status(context)
        elif event.type in {"LEFTMOUSE", "RET", "NUMPAD_ENTER"} and event.value == "PRESS":
            context.area.header_text_set(None)
            return {"FINISHED"}
        elif event.type in {"RIGHTMOUSE", "ESC"} and event.value == "PRESS":
            for o, m in zip(self.objects, self.start_all):
                o.matrix_world = Matrix(m.tolist())
            context.area.header_text_set(None)
            return {"CANCELLED"}
        return {"RUNNING_MODAL"}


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
            level = VERT_RE.match(name).group(1)
            for rib in (f"rib_left_{level}", f"rib_right_{level}"):
                r = bpy.data.objects.get(rib)
                if r is not None:
                    _apply(r, T)
                    cart = _cartilage_of(rib)
                    if cart is not None:
                        _apply(cart, T)
    finally:
        _busy = False


_rib_last = {}


def _rib_cache():
    for obj in bpy.data.objects:
        if RIB_RE.match(obj.name):
            _rib_last[obj.name] = np.array(obj.matrix_world, dtype=np.float64)


_joints = {}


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
            cart = _cartilage_of(name)
            if cart is not None:  # the cartilage rides with the rib's whole change
                final = np.array(obj.matrix_world, dtype=np.float64)
                _apply(cart, final @ np.linalg.inv(last))
            _rib_last[name] = np.array(obj.matrix_world, dtype=np.float64)
    finally:
        _busy = False


def _toggle_keep(self, context):
    _joints.clear()
    if self.biomechanics_ribs_keep_joint:
        _rib_cache()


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
    box.prop(context.scene, "biomechanics_ribs_follow")
    box.prop(context.scene, "biomechanics_ribs_keep_joint")
    if context.scene.biomechanics_ribs_keep_joint:
        box.label(text="Select a rib, R (or R R for free) rotates it about its joint", icon="INFO")
    box.operator("biomechanics.ct_align_ribs", icon="MOD_MIRROR")


CLASSES = (BIOMECHANICS_OT_ct_swing_rib, BIOMECHANICS_OT_ct_reseat_ribs)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.biomechanics_ribs_follow = bpy.props.BoolProperty(
        name="Ribs follow vertebra", default=False, update=_toggle_follow,
        description="A vertebra moved by hand takes its two ribs and their cartilage with it (off while the solver runs)")
    bpy.types.Scene.biomechanics_ribs_keep_joint = bpy.props.BoolProperty(
        name="Keep ribs on joint", default=False, update=_toggle_keep,
        description="A rib rotated with R (or R R) turns about its head: it stays attached to its vertebra")
    for handler in (_follow, _keep_attached):
        if handler not in bpy.app.handlers.depsgraph_update_post:
            bpy.app.handlers.depsgraph_update_post.append(handler)


def unregister():
    for handler in (_follow, _keep_attached):
        if handler in bpy.app.handlers.depsgraph_update_post:
            bpy.app.handlers.depsgraph_update_post.remove(handler)
    del bpy.types.Scene.biomechanics_ribs_follow
    if hasattr(bpy.types.Scene, "biomechanics_ribs_keep_joint"):
        del bpy.types.Scene.biomechanics_ribs_keep_joint
    for cls in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass  # class replaced by a module reload: nothing left to unregister
