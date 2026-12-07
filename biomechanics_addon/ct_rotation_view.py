"""Rotation colours: colour every bone by how far it turns between the two Compare poses.

Two ways to measure:
  Total   the bone's whole turn in space (a vertebra high in the spine shows every bend below it)
  Joint   the turn of the bone relative to the bone it hangs on (vertebra on the one below, rib on
          its vertebra, thigh on the hip ...): where the movement really happens
  Rib below   like Joint, but each rib relative to the rib below it on the same side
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


def parent_of(name, mode="JOINT"):
    """The bone `name` is measured against (None: measured in space). JOINT: the bone it hangs on.
    BELOW: like JOINT, but a rib is measured against the rib below it on the same side (rib 12 on T12)."""
    if mode == "BELOW":
        m = re.match(r"^rib_(left|right)_(\d+)$", name)
        if m:
            below = f"rib_{m.group(1)}_{int(m.group(2)) + 1}"
            return below if below in bpy.data.objects else "vertebrae_T12"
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
        parent = bpy.data.objects.get(parent_of(obj.name, mode) or "") if mode != "TOTAL" else None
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
        parent = bpy.data.objects.get(parent_of(obj.name, mode) or "") if mode != "TOTAL" else None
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

        # selected bones only; with none selected, every bone that turns at least MIN_AXIS_DEG
        selected = {o.name for o in bpy.context.selected_objects}
        chosen = [(obj, D) for obj, D in motions(scene, first, second, scene.biomechanics_rotation_mode)]
        if any(obj.name in selected for obj, _D in chosen):
            chosen = [(obj, D) for obj, D in chosen if obj.name in selected]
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
            self._draw_slide(shader, info["name"])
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
    if getattr(scene, "biomechanics_rotation_colors", False):
        _set_overlay(True)  # after an add-on reload the old draw handler is gone
    refresh(scene)


def draw(layout, scene):
    box = layout.box()
    box.prop(scene, "biomechanics_rotation_colors", toggle=True, icon="ORIENTATION_GIMBAL")
    if not scene.biomechanics_rotation_colors:
        return
    box.prop(scene, "biomechanics_rotation_mode", expand=True)
    box.operator("biomechanics.inspect_rotation", icon="EYEDROPPER")
    box.operator("biomechanics.axis_views", icon="RENDER_STILL")
    box.prop(scene, "biomechanics_rotation_axes")
    if scene.biomechanics_rotation_axes:
        box.label(text="line = rotation axis, white star = centre, arrow = direction (right hand)", icon="INFO")
        box.label(text=f"Selected bones, or every bone turning {MIN_AXIS_DEG:.0f}+ deg. Reselect, then toggle to update")
    column = box.column(align=True)
    column.label(text=f"{scene.biomechanics_pose_a} -> {scene.biomechanics_pose_b}")
    column.label(text="grey 0, blue 5, green 10, yellow 15, red 20+ deg")
    try:
        rows = json.loads(scene.get("biomechanics_rotation_summary", "[]"))
    except ValueError:
        rows = []
    for name, degrees in rows[:8]:
        column.label(text=f"  {name}  {degrees:.1f} deg")


# ---------------------------------------------------------------- hover inspector


def _ray_bone(context, event, allowed):
    """(object, world point) of the first posed bone under the mouse, skipping strings and fabric."""
    from bpy_extras import view3d_utils  # pyright: ignore[reportMissingImports]

    region, rv3d = context.region, context.region_data
    coord = (event.mouse_region_x, event.mouse_region_y)
    origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
    direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord)
    depsgraph = context.evaluated_depsgraph_get()
    for _step in range(12):
        hit, location, _normal, _index, obj, _matrix = context.scene.ray_cast(depsgraph, origin, direction)
        if not hit:
            return None, None
        if obj is not None and obj.name in allowed:
            return obj, np.array(location, dtype=np.float64)
        origin = location + direction * 1e-4
    return None, None


SLIDE_ARROW_SCALE = 10.0


class BIOMECHANICS_OT_inspect_rotation(bpy.types.Operator):
    """Hover over any bone: see the centre of rotation, the axis, the circle that spot travels from the From pose to the To pose, and how far the bone slides on the bone below (Esc or right click ends)"""

    bl_idname = "biomechanics.inspect_rotation"
    bl_label = "Inspect by Hovering"

    @classmethod
    def poll(cls, context):
        scene = context.scene
        return context.area is not None and context.area.type == "VIEW_3D" and bool(scene.biomechanics_pose_a) and bool(scene.biomechanics_pose_b)

    def invoke(self, context, event):
        scene = context.scene
        self.motions = {obj.name: D for obj, D in motions(scene, scene.biomechanics_pose_a, scene.biomechanics_pose_b, scene.biomechanics_rotation_mode)}
        self.info = None
        self.arrows = {}  # bone -> (joint centre, slide vector), both in the bone's own coordinates
        self.slides = {}  # bone -> its joint's slide on the bone below (the Movement breakdown's row)
        try:
            from . import ct_movement

            self.slides = {row["bone"]: row for row in ct_movement.breakdown(scene) or []}
            rig = ct_movement.static(scene)["rig"]
            first, second = ct_movement.pose_matrices(scene.biomechanics_pose_a), ct_movement.pose_matrices(scene.biomechanics_pose_b)
            for name in self.slides:
                parent = rig.parent.get(name)
                if any(bone not in pose for bone in (name, parent) for pose in (first, second)):
                    continue
                to = second[name]
                end = to[:3, :3] @ rig.centre[name] + to[:3, 3]  # the joint centre in the To pose
                carried = second[parent] @ np.linalg.inv(first[parent]) @ first[name]  # had it only ridden on the bone below
                start = carried[:3, :3] @ rig.centre[name] + carried[:3, 3]
                self.arrows[name] = (rig.centre[name], np.linalg.inv(to[:3, :3]) @ (end - start))
        except Exception:  # noqa: BLE001 - no rig for this scene: the inspector still shows the turn
            pass
        self._handle_view = bpy.types.SpaceView3D.draw_handler_add(self._draw_view, (), "WINDOW", "POST_VIEW")
        self._handle_text = bpy.types.SpaceView3D.draw_handler_add(self._draw_text, (context,), "WINDOW", "POST_PIXEL")
        context.window_manager.modal_handler_add(self)
        context.area.header_text_set("Inspect rotation: hover a bone  |  Esc / right click: done  |  navigation works as usual")
        return {"RUNNING_MODAL"}

    def _finish(self, context):
        for handle in (self._handle_view, self._handle_text):
            bpy.types.SpaceView3D.draw_handler_remove(handle, "WINDOW")
        context.area.header_text_set(None)
        context.area.tag_redraw()

    def modal(self, context, event):
        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            self._finish(context)
            return {"FINISHED"}
        if event.type == "MOUSEMOVE":
            obj, hit = _ray_bone(context, event, self.motions)
            self.info = None
            if obj is not None:
                D = self.motions[obj.name]
                axis = screw_axis(D)
                if axis is not None:
                    point, u, degrees = axis
                    centre = point + ((hit - point) @ u) * u  # centre of this spot's circle
                    radius_vec = hit - centre
                    radius = float(np.linalg.norm(radius_vec))
                    slide = float(D[:3, 3] @ u - (point - D[:3, :3] @ point) @ u)  # movement along the axis
                    self.info = dict(name=obj.name, hit=hit, centre=centre, u=u, degrees=degrees, radius=radius, slide=slide, colour=ramp(degrees))
            context.area.tag_redraw()
            return {"PASS_THROUGH"}
        return {"PASS_THROUGH"}

    def _draw_view(self):
        info = self.info
        if not info:
            return
        hit, centre, u, degrees, radius, colour = info["hit"], info["centre"], info["u"], info["degrees"], info["radius"], info["colour"]
        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        gpu.state.depth_test_set("NONE")
        gpu.state.blend_set("ALPHA")
        gpu.state.line_width_set(3.0)
        try:
            e1 = (hit - centre) / max(radius, 1e-9)
            e2 = np.cross(u, e1)
            half = max(radius, 0.01) * 1.5
            axis_line = [tuple(centre - u * half), tuple(centre + u * half)]
            shader.bind()
            shader.uniform_float("color", (1.0, 1.0, 1.0, 0.9))
            batch_for_shader(shader, "LINES", {"pos": axis_line}).draw(shader)
            # the full circle of rotation (faint) and the travelled arc from the From pose to here (bright)
            full = [centre + radius * (math.cos(a) * e1 + math.sin(a) * e2) for a in np.linspace(0, 2 * math.pi, 73)]
            shader.uniform_float("color", (*colour, 0.35))
            batch_for_shader(shader, "LINE_STRIP", {"pos": [tuple(p) for p in full]}).draw(shader)
            theta = math.radians(degrees)
            arc = [centre + radius * (math.cos(-a) * e1 + math.sin(-a) * e2) for a in np.linspace(0, theta, 30)]  # back to the From pose
            shader.uniform_float("color", (*colour, 1.0))
            batch_for_shader(shader, "LINE_STRIP", {"pos": [tuple(p) for p in arc]}).draw(shader)
            # spokes: centre -> start and centre -> now, and an arrowhead at "now"
            spokes = [tuple(centre), tuple(arc[-1]), tuple(centre), tuple(hit)]
            tangent = e2  # direction of travel at the hovered spot (positive turn about u)
            spokes += [tuple(hit), tuple(hit - tangent * radius * 0.15 + e1 * radius * 0.08), tuple(hit), tuple(hit - tangent * radius * 0.15 - e1 * radius * 0.08)]
            batch_for_shader(shader, "LINES", {"pos": spokes}).draw(shader)
            star = []
            r = max(radius * 0.08, 0.002)
            for axis in (e1, e2, u):
                star += [tuple(centre - axis * r), tuple(centre + axis * r)]
            shader.uniform_float("color", (1.0, 1.0, 1.0, 1.0))
            batch_for_shader(shader, "LINES", {"pos": star}).draw(shader)
            self._draw_slide(shader, info["name"])
        finally:
            gpu.state.line_width_set(1.0)
            gpu.state.blend_set("NONE")
            gpu.state.depth_test_set("LESS_EQUAL")

    def _draw_slide(self, shader, name):
        """Yellow arrow from where the joint centre started (carried by the bone below) along its
        slide, SLIDE_ARROW_SCALE times longer than real so a few millimetres can be seen."""
        arrow = self.arrows.get(name)
        obj = bpy.data.objects.get(name)
        if arrow is None or obj is None:
            return
        matrix = _np(obj.matrix_world)  # as on screen now
        slide = matrix[:3, :3] @ arrow[1]
        length = float(np.linalg.norm(slide))
        if length < 1e-7:
            return
        tail = matrix[:3, :3] @ arrow[0] + matrix[:3, 3] - slide
        tip = tail + slide * SLIDE_ARROW_SCALE
        along = slide / length
        side = np.cross(along, [0.0, 0.0, 1.0] if abs(along[2]) < 0.9 else [1.0, 0.0, 0.0])
        side /= np.linalg.norm(side)
        other = np.cross(along, side)
        head = length * SLIDE_ARROW_SCALE * 0.25
        lines = [tuple(tail), tuple(tip)]
        for wing in (side, -side, other, -other):
            lines += [tuple(tip), tuple(tip - along * head + wing * head * 0.45)]
        gpu.state.line_width_set(5.0)
        shader.uniform_float("color", (1.0, 0.9, 0.0, 1.0))
        batch_for_shader(shader, "LINES", {"pos": lines}).draw(shader)

    def _draw_text(self, context):
        import blf  # pyright: ignore[reportMissingImports]

        info = self.info
        if not info:
            return
        system = bpy.context.preferences.system
        k = system.ui_scale * system.pixel_size
        lines = [
            info["name"],
            f"turns {info['degrees']:.1f} deg about this axis",
            f"this spot: {info['radius'] * 1000:.0f} mm from the axis, travels {math.radians(info['degrees']) * info['radius'] * 1000:.0f} mm along the arc",
            f"slide along the axis {info['slide'] * 1000:+.1f} mm",
        ]
        row = self.slides.get(info["name"])
        if row is not None:
            from . import movement_math as mm

            parts = ", ".join(f"{abs(value):.1f} {word}" for _part, value, word in row["slide_mm"] if abs(value) >= 0.05)
            lines.append(f"slides {row['slide_total_mm']:.1f} mm on {mm.short(row['parent'])}" + (f": {parts}" if parts else ""))
            if info["name"] in self.arrows:
                lines.append(f"yellow arrow: the slide, drawn {SLIDE_ARROW_SCALE:.0f}x longer")
        blf.size(0, 14 * k)
        y = 40 * k + len(lines) * 20 * k
        for line in lines:
            blf.color(0, 1, 1, 1, 1)
            blf.position(0, 20 * k, y, 0)
            blf.draw(0, line)
            y -= 20 * k


# ---------------------------------------------------------------- one image per vertebra, looking down its axis

VIEW_DIR = "renders/axis_views"


def _vertebrae():
    return [n for n in SPINE if n.startswith("vertebrae_") and n in bpy.data.objects]


class BIOMECHANICS_OT_axis_views(bpy.types.Operator):
    """Save one picture per vertebra, looking straight down its rotation axis (From pose light grey, To pose coloured, ring and arrow = the turn), for Joint and Total. Files go to renders/axis_views in the repo"""

    bl_idname = "biomechanics.axis_views"
    bl_label = "Axis View per Vertebra"

    @classmethod
    def poll(cls, context):
        scene = context.scene
        return context.area is not None and context.area.type == "VIEW_3D" and bool(scene.biomechanics_pose_a) and bool(scene.biomechanics_pose_b)

    def execute(self, context):
        from pathlib import Path

        scene = context.scene
        first, second = scene.biomechanics_pose_a, scene.biomechanics_pose_b
        root = Path(__file__).resolve().parents[1] / VIEW_DIR
        area = context.area
        space = area.spaces.active
        rv3d = space.region_3d
        render = scene.render
        saved = dict(loc=rv3d.view_location.copy(), rot=rv3d.view_rotation.copy(), dist=rv3d.view_distance,
                     persp=rv3d.view_perspective, color=space.shading.color_type, light=space.shading.light,
                     rx=render.resolution_x, ry=render.resolution_y, rp=render.resolution_percentage,
                     hidden={o.name: _hidden(o) for o in scene.objects})
        temps = []
        count = 0
        try:
            for o in scene.objects:
                try:
                    o.hide_set(True)
                except RuntimeError:
                    pass
            space.shading.color_type = "OBJECT"
            render.resolution_x, render.resolution_y, render.resolution_percentage = 1400, 1050, 100
            for mode in ("JOINT", "TOTAL"):
                out_dir = root / mode.lower()
                out_dir.mkdir(parents=True, exist_ok=True)
                moves = dict((obj.name, D) for obj, D in motions(scene, first, second, mode))
                summary = []
                for name in _vertebrae():
                    obj = bpy.data.objects[name]
                    B = ct_poses_matrix(obj, second)
                    if name not in moves or B is None:
                        continue
                    for t in temps:
                        bpy.data.objects.remove(t, do_unlink=True)
                    temps.clear()
                    row = _axis_scene(scene, obj, moves[name], _np(B), rv3d, temps)
                    label = name.replace("vertebrae_", "")
                    bpy.ops.render.opengl(view_context=True)
                    bpy.data.images["Render Result"].save_render(str(out_dir / f"{label}.png"))
                    summary.append(dict(name=name, label=label, image=f"{label}.png", **row))
                    count += 1
                (out_dir / "summary.json").write_text(json.dumps(dict(first=first, second=second, mode=mode, vertebrae=summary), indent=1))
        finally:
            for t in temps:
                bpy.data.objects.remove(t, do_unlink=True)
            for o in scene.objects:
                h = saved["hidden"].get(o.name)
                if h is not None:
                    try:
                        o.hide_set(h)
                    except RuntimeError:
                        pass
            rv3d.view_location, rv3d.view_rotation, rv3d.view_distance = saved["loc"], saved["rot"], saved["dist"]
            rv3d.view_perspective = saved["persp"]
            space.shading.color_type = saved["color"]
            render.resolution_x, render.resolution_y, render.resolution_percentage = saved["rx"], saved["ry"], saved["rp"]
            area.tag_redraw()
        self.report({"INFO"}, f"Saved {count} axis views to {root}")
        return {"FINISHED"}


def _curve(scene, name, polylines, colour, thickness, temps):
    data = bpy.data.curves.new(name, "CURVE")
    data.dimensions = "3D"
    data.bevel_depth = thickness
    data.bevel_resolution = 2
    for pts in polylines:
        spline = data.splines.new("POLY")
        spline.points.add(len(pts) - 1)
        for p, q in zip(spline.points, pts):
            p.co = (float(q[0]), float(q[1]), float(q[2]), 1.0)
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    obj.color = colour
    temps.append(obj)
    return obj


def _axis_scene(scene, obj, D, B, rv3d, temps):
    """Ghost (From), bone (To), axis, ring with arrow and centre as real objects; view down the axis."""
    from mathutils import Vector

    axis = screw_axis(D)
    A = np.linalg.inv(D) @ B
    corners = np.array([B[:3, :3] @ np.array(c) + B[:3, 3] for c in obj.bound_box])
    centre = corners.mean(0)
    size = float(np.linalg.norm(corners.max(0) - corners.min(0)))
    if axis is None:
        point, u, degrees, slide = centre, np.array([1.0, 0.0, 0.0]), 0.0, 0.0
    else:
        point, u, degrees = axis
        point = point + ((centre - point) @ u) * u
        slide = float(D[:3, 3] @ u)
    colour = (*ramp(degrees), 1.0)
    for tag, M, c in (("from", A, (0.82, 0.82, 0.82, 1.0)), ("to", B, colour)):
        t = bpy.data.objects.new(f"_axisview_{tag}", obj.data)
        scene.collection.objects.link(t)
        t.matrix_world = Matrix(M.tolist())
        t.color = c
        if tag == "to":
            t.show_in_front = True
        temps.append(t)
    offset_vec = (centre - point) - ((centre - point) @ u) * u
    offset = float(np.linalg.norm(offset_vec))
    radius = max(0.25 * size, 0.012)
    helper = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    span = math.radians(300)
    arc = [point + radius * (math.cos(a) * e1 + math.sin(a) * e2) for a in np.linspace(0.0, span, 48)]
    tip = arc[-1]
    tangent = -math.sin(span) * e1 + math.cos(span) * e2
    outward = (tip - point) / radius
    head = [[tip - tangent * radius * 0.4 + outward * radius * 0.22, tip, tip - tangent * radius * 0.4 - outward * radius * 0.22]]
    thick = max(size * 0.006, 0.0006)
    _curve(scene, "_axisview_ring", [arc] + head, (1.0, 1.0, 1.0, 1.0), thick, temps).show_in_front = True
    s = radius * 0.3
    _curve(scene, "_axisview_centre", [[point - e1 * s, point + e1 * s], [point - e2 * s, point + e2 * s]], (1.0, 0.2, 0.8, 1.0), thick, temps).show_in_front = True
    # the arc this bone's centre travels, from the From pose to the To pose
    r_vec = offset_vec
    if offset > 1e-6 and degrees > 0:
        f1 = r_vec / offset
        f2 = np.cross(u, f1)
        travel = [point + offset * (math.cos(a) * f1 + math.sin(a) * f2) for a in np.linspace(-math.radians(degrees), 0.0, 24)]
        _curve(scene, "_axisview_path", [travel, [point, centre]], (1.0, 0.85, 0.1, 1.0), thick * 0.7, temps).show_in_front = True
    up = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([0.0, -1.0, 0.0])
    x = np.cross(up, u)
    x /= np.linalg.norm(x)
    y = np.cross(u, x)
    rv3d.view_perspective = "ORTHO"
    rv3d.view_rotation = Matrix([[x[0], y[0], u[0]], [x[1], y[1], u[1]], [x[2], y[2], u[2]]]).to_quaternion()
    mid = (centre + (point + ((centre - point) @ u) * u)) / 2.0 if offset > size else centre
    rv3d.view_location = Vector(mid.tolist())
    rv3d.view_distance = max(size * 1.4, offset * 1.6 + radius * 2.0)
    return dict(degrees=round(degrees, 2), axis=[round(float(v), 4) for v in u], axis_offset_mm=round(offset * 1000, 1), slide_mm=round(slide * 1000, 2))


def _hidden(obj):
    try:
        return obj.hide_get()
    except RuntimeError:
        return None


def ct_poses_matrix(obj, name):
    from . import ct_poses

    return ct_poses._matrix(obj, name)


def register():
    bpy.utils.register_class(BIOMECHANICS_OT_inspect_rotation)
    bpy.utils.register_class(BIOMECHANICS_OT_axis_views)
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
               ("BELOW", "Rib below", "Like Joint, but each rib against the rib below it on the same side (rib 12 against T12)"),
               ("TOTAL", "Total", "Whole turn in space: includes every bend below the bone")))


def unregister():
    _set_overlay(False)
    try:
        bpy.utils.unregister_class(BIOMECHANICS_OT_inspect_rotation)
    except RuntimeError:
        pass
    try:
        bpy.utils.unregister_class(BIOMECHANICS_OT_axis_views)
    except RuntimeError:
        pass
    for prop in ("biomechanics_rotation_colors", "biomechanics_rotation_mode", "biomechanics_rotation_axes"):
        if hasattr(bpy.types.Scene, prop):
            delattr(bpy.types.Scene, prop)
