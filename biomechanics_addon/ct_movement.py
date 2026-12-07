"""Movement box: read the move between the two Compare poses in body language.

Rotation Colours shows how far each bone turns. This box (in the Poses box of the Play tab) adds:

  Breakdown      colour every bone by one part of its joint's turn, with a sign: bend, side-bend or
                 twist for the spine (pump handle, bucket handle, flare for ribs), the joint's slide,
                 or the share of the joint's normal range. The click-selected bone's numbers are listed.
  Key joints     Rank Key Joints finds the few joints that do most of the work; the slider then
                 shows the skeleton with only the first N of them moved.
  Mixer          sliders that play one ingredient at a time: body region by direction.
  Joint Gap Map  colour facing bone surfaces (and the discs) by how much the gap opens or closes.
  Solver tests   run tools/movement in the repo's .venv on the two Compare poses: Leaders and
                 followers (hold one group of bones on the target, the solver settles the rest) and
                 the Muscle recipe (the contractions that get closest). Load Solver Poses adds the
                 settled poses to the saved poses; Apply Muscle Recipe sends the recipe to the rig.
  Movement Report  one page with all the numbers (joint chart, key joints, posture measures, what the
                 targets agree on, muscles, and the solver tests when they were run); opens in the browser.

The maths is in movement_math.py (bpy-free); the page in movement_report.py. Nothing here changes
the saved poses or the solver. The mixer and the key-joint slider move the bones on screen like
the Compare slider does (and stop the solver first, keeping its pose).
"""

import datetime
import json
import os
import subprocess
from pathlib import Path

import bpy  # pyright: ignore[reportMissingImports]
import numpy as np
from mathutils import Matrix  # pyright: ignore[reportMissingImports]

from . import movement_math as mm
from . import movement_report

POINTS_PER_BONE = 1500
ATTRIBUTE = "Gap change"
GREY = (0.82, 0.82, 0.82)
WARM = (0.90, 0.22, 0.12)  # forward / to the left / up; a gap that closes
COOL = (0.13, 0.42, 0.92)  # back / to the right / down; a gap that opens
YELLOW = (1.0, 0.85, 0.1)

PARTS = (
    ("BEND", "Bend", "Spine: bend forward (red) or back (blue). Ribs: pump handle up (red) or down (blue)"),
    ("SIDE", "Side-bend", "Spine: side-bend to the left (red) or right (blue). Ribs: bucket handle up (red) or down (blue)"),
    ("TWIST", "Twist", "Spine: twist to the left (red) or right (blue). Ribs: flare out (red) or in (blue)"),
    ("SLIDE", "Slide", "How far the joint itself slides, in mm (grey to red)"),
    ("RANGE", "Range", "The largest share of the joint's normal range that any part asks for (yellow half, red all of it and more)"),
)
MIX_COLUMNS = ("bend", "side", "twist", "slide")

_static = {}  # what does not change with the pose: bones' scan matrices, sample points, frames, strings
_state = {"rows": None, "key": None, "gaps": None, "saved_colors": {}, "busy": False, "message": ""}
_solver = {"process": None, "log": None, "message": "", "pair": None}
SOLVER_POSE_PREFIX = "Solver: "


# ---------------------------------------------------------------- gathering the scene


def _np(matrix):
    return np.array([list(row) for row in matrix], dtype=np.float64)


def _mesh_points(obj, limit=None):
    count = len(obj.data.vertices)
    co = np.empty(count * 3, dtype=np.float32)
    obj.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    if limit and count > limit:
        co = co[:: max(1, count // limit)]
    return co.astype(np.float64)


def _load_lefts(scene):
    from . import ct_rig

    lefts = {}
    path = ct_rig._cache_path(scene, "vertebra_mirror_planes.json")
    if os.path.exists(path):
        with open(path) as handle:
            lefts.update({name: plane["normal"] for name, plane in json.load(handle).items()})
    path = ct_rig._cache_path(scene, "anatomical_frames.json")
    if os.path.exists(path):
        with open(path) as handle:
            lefts.update({name: frame["left"] for name, frame in json.load(handle).items()})
    return lefts


def _disc_frames(scene, neutral):
    """Disc centres (the joint centre of the vertebra above) and each vertebra's own up from its discs."""
    from . import ct_rig

    joint_points, normals = {}, {}
    for disc in ct_rig.collection_meshes(ct_rig.names.COLLECTION_DISCS).values():
        m = mm.DISC_RE.match(disc.name)
        if not m or len(disc.data.vertices) < 20:
            continue
        upper = "vertebrae_" + m.group(1)
        lower = "sacrum" if m.group(2) == "S1" else "vertebrae_" + m.group(2)
        if upper not in neutral or lower not in neutral:
            continue
        world = mm.apply(np.asarray(ct_rig.neutral_matrix(disc), dtype=np.float64), _mesh_points(disc, 4000))
        centre = world.mean(0)
        _u, _s, vt = np.linalg.svd(world - centre, full_matrices=False)
        normal = vt[2]  # the thin direction of the disc
        joint_points[upper] = centre
        for bone in (upper, lower):
            normals.setdefault(bone, []).append(normal)
    ups = {}
    for bone, found in normals.items():
        first = found[0]
        total = sum(n if n @ first >= 0 else -n for n in found)
        ups[bone] = total / np.linalg.norm(total)
    return joint_points, ups


def static(scene, refresh=False):
    """Scan matrices, sample points, frames, joint points and strings (cached until Refresh)."""
    from . import ct_poses, ct_rib_handles, ct_rig

    key = (bpy.data.filepath, len(ct_poses._objects()), ct_rig.string_counts().get(ct_rig.COLLECTION_MUSCLE_STRINGS, 0))
    if not refresh and _static.get("key") == key:
        return _static
    bones = ct_rig.bone_objects()
    neutral, points = {}, {}
    for obj in ct_poses._objects():
        neutral[obj.name] = np.asarray(ct_rig.neutral_matrix(obj), dtype=np.float64)
    for name, obj in bones.items():
        if mm.is_passenger(name) or obj.get(ct_rig.FOLLOWS_PROPERTY):
            continue  # an estimated extension is welded to its scanned bone
        try:
            vertices, _triangles = ct_rig.proxy_geometry(obj, scene)
        except Exception:  # noqa: BLE001 - a bone without a usable mesh is left out
            continue
        if len(vertices):
            points[name] = np.asarray(vertices[:: max(1, len(vertices) // POINTS_PER_BONE)], dtype=np.float64)
    joint_points, ups = _disc_frames(scene, neutral)
    rib_joints = {}
    try:
        for rib, entry in ct_rib_handles.joint_points(scene).items():
            rib_joints[rib] = {"head": entry.get("head"), "tubercle": entry.get("tubercle")}
            if entry.get("head") is not None:
                joint_points[rib] = entry["head"]
    except Exception:  # noqa: BLE001 - strings not drawn yet: rib joints are guessed from the shapes
        pass
    strings = []
    for spec in ct_rig.string_specs(scene):
        label = spec.get("label") or spec.get("muscle") or "string"
        strings.append({"name": label, "kind": spec.get("kind", "ligament"), "muscle": spec.get("muscle") or label, "points": spec["points"]})
    units = ct_rig._units(scene)
    rig = mm.build_rig({n: neutral[n] for n in points if n in neutral}, points, lefts=_load_lefts(scene), joint_points=joint_points,
                       rib_joints=rib_joints, mm=units, ups=ups)
    _static.clear()
    _static.update(key=key, neutral=neutral, points=points, joint_points=joint_points, ups=ups, rib_joints=rib_joints,
                   strings=strings, lefts=_load_lefts(scene), rig=rig, mm=units)
    return _static


def pose_matrices(name):
    """{object name: 4x4} of a saved pose (bones, discs and cartilage)."""
    from . import ct_poses

    out = {}
    for obj in ct_poses._objects():
        m = ct_poses._matrix(obj, name)
        if m is not None:
            out[obj.name] = _np(m)
    return out


def compare_poses(scene):
    """(from name, to name, from pose, to pose) of the Compare picks, or None when they are not two poses."""
    first, second = getattr(scene, "biomechanics_pose_a", ""), getattr(scene, "biomechanics_pose_b", "")
    if not first or not second or first == second:
        return None
    return first, second, pose_matrices(first), pose_matrices(second)


def export_data(scene):
    """Everything movement_math needs, as plain arrays (also what Export Movement Data writes)."""
    from . import ct_poses

    s = static(scene)
    return {"mm": s["mm"], "neutral": s["neutral"], "points": s["points"], "lefts": s["lefts"], "ups": s["ups"], "joint_points": s["joint_points"],
            "rib_joints": s["rib_joints"], "strings": s["strings"], "poses": {name: pose_matrices(name) for name in ct_poses.pose_names(scene)},
            "source": bpy.data.filepath, "saved": datetime.datetime.now().strftime("%Y-%m-%d %H:%M")}


def export_path(scene):
    from . import ct_rig

    return ct_rig._cache_path(scene, "movement_export.npz")


# ---------------------------------------------------------------- writing a pose to the screen


def write_pose(scene, pose):
    """Put the bones where `pose` says (like the Compare slider); discs and cartilage ride along."""
    from . import ct_pin, ct_poses, ct_rig

    ct_poses._stop_solver()
    for name, matrix in pose.items():
        obj = bpy.data.objects.get(name)
        if obj is not None:
            obj.matrix_world = Matrix(np.asarray(matrix).tolist())
    for name, obj in ct_rig.bone_objects().items():
        leader = obj.get(ct_rig.FOLLOWS_PROPERTY)
        if leader and leader in pose:
            delta = np.asarray(pose[leader]) @ np.linalg.inv(np.asarray(ct_rig.neutral_matrix(bpy.data.objects[leader]), dtype=np.float64))
            obj.matrix_world = Matrix((delta @ np.asarray(ct_rig.neutral_matrix(obj), dtype=np.float64)).tolist())
    ct_poses.carry_passengers(scene)
    ct_pin.after_raw_write(scene)


# ---------------------------------------------------------------- 1. breakdown colours


def _lerp(a, b, t):
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))


def _diverging(value, full):
    t = min(abs(value) / full, 1.0) ** 0.8 if full > 0 else 0.0
    return _lerp(GREY, WARM if value >= 0 else COOL, t)


def _range_color(share):
    if share <= 0.5:
        return _lerp(GREY, YELLOW, share / 0.5)
    return _lerp(YELLOW, WARM, min((share - 0.5) / 0.5, 1.0))


def _row_value(row, part):
    """(signed value for the colour, text) of one breakdown row for the chosen part."""
    if part == "SLIDE":
        return row["slide_total_mm"], f'{row["slide_total_mm"]:.1f} mm'
    if part == "RANGE":
        shares = [s for s in row["share"] if s is not None]
        top = max(shares) if shares else 0.0
        return top, f"{top * 100:.0f}%"
    name, value, word = row["parts"][("BEND", "SIDE", "TWIST").index(part)]
    return value, f"{mm.PART_TITLES[name]} {word} {abs(value):.1f}"


def breakdown(scene):
    picked = compare_poses(scene)
    if picked is None:
        return None
    _first, _second, a, b = picked
    return mm.decompose(static(scene)["rig"], a, b)


def refresh(scene):
    """Recolour the bones for the Compare pair (only while the breakdown view is on)."""
    if not getattr(scene, "biomechanics_move_breakdown", False):
        return None
    rows = breakdown(scene)
    if rows is None:
        _state["rows"] = None
        return None
    from . import ct_poses

    part = scene.biomechanics_move_part
    colours = {}
    for row in rows:
        value, _text = _row_value(row, part)
        if part == "SLIDE":
            colours[row["bone"]] = _lerp(GREY, WARM, min(value / max(scene.biomechanics_move_full_mm, 1e-6), 1.0))
        elif part == "RANGE":
            colours[row["bone"]] = _range_color(value)
        else:
            colours[row["bone"]] = _diverging(value, scene.biomechanics_move_full_deg)
    for obj in ct_poses._objects():
        _state["saved_colors"].setdefault(obj.name, tuple(obj.color))
        obj.color = (*colours.get(obj.name, GREY), 1.0)
    _state["rows"] = rows
    _tag_redraw()
    return rows


def _restore_colors():
    for name, color in _state["saved_colors"].items():
        obj = bpy.data.objects.get(name)
        if obj is not None:
            obj.color = color
    _state["saved_colors"].clear()


def _tag_redraw():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _update_breakdown(scene, _context):
    from . import ct_strain_view

    if scene.biomechanics_move_breakdown:
        if getattr(scene, "biomechanics_rotation_colors", False):
            scene.biomechanics_rotation_colors = False  # one bone-colour view at a time
        if getattr(scene, "biomechanics_move_gaps", False):
            scene.biomechanics_move_gaps = False
        for space in ct_strain_view._shading_spaces():
            space.shading.type = "SOLID"
            space.shading.color_type = "OBJECT"
        refresh(scene)
    else:
        _restore_colors()
        _state["rows"] = None
        for space in ct_strain_view._shading_spaces():
            if space.shading.color_type == "OBJECT":
                space.shading.color_type = "MATERIAL"


def _update_part(scene, _context):
    refresh(scene)


def pose_pair_changed(scene):
    """A new From / To pick: recolour, and forget results that belong to the old pair."""
    _state["key"] = None
    _state["gaps"] = None
    refresh(scene)


# ---------------------------------------------------------------- 3. key joints


class BIOMECHANICS_OT_move_key_rank(bpy.types.Operator):
    """Find the few joints that do most of the work: starting at the From pose, give one joint at a time its full change, always the one that brings the trunk closest to the To pose"""

    bl_idname = "biomechanics.move_key_rank"
    bl_label = "Rank Key Joints"

    def execute(self, context):
        scene = context.scene
        picked = compare_poses(scene)
        if picked is None:
            self.report({"ERROR"}, "Pick two different poses under Compare first")
            return {"CANCELLED"}
        first, second, a, b = picked
        result = mm.key_joints(static(scene)["rig"], a, b)
        result["pair"] = (first, second)
        _state["key"] = result
        scene.biomechanics_move_key_count = 0
        rows = result["rows"]
        count, share = mm.key_summary(rows)
        self.report({"INFO"}, f"{count} joints cover {share * 100:.0f}% of the move from {first} to {second}")
        return {"FINISHED"}


def _update_key_count(scene, _context):
    key = _state.get("key")
    picked = compare_poses(scene)
    if not key or picked is None or key.get("pair") != picked[:2]:
        return
    _first, _second, a, b = picked
    on = set()
    for row in key["rows"][: scene.biomechanics_move_key_count]:
        on.update(row.get("bones") or [row["bone"]])
    rig = static(scene)["rig"]
    write_pose(scene, mm.mix(rig, a, b, lambda bone: (1.0, 1.0, 1.0, 1.0) if bone in on else (0.0, 0.0, 0.0, 0.0), root_gain=0.0))


# ---------------------------------------------------------------- 2. mixer


def _mix_prop(region_index, column_index):
    return f"biomechanics_mix_{region_index}_{column_index}"


def _apply_mix(scene):
    if not getattr(scene, "biomechanics_mix_on", False) or _state["busy"]:
        return
    picked = compare_poses(scene)
    if picked is None:
        return
    _first, _second, a, b = picked
    rig = static(scene)["rig"]
    table = {region: tuple(getattr(scene, _mix_prop(i, c)) for c in range(4)) for i, region in enumerate(mm.REGIONS)}
    write_pose(scene, mm.mix(rig, a, b, lambda bone: table[mm.region_of(bone)], root_gain=scene.biomechanics_mix_pelvis))


def _update_mix(scene, _context):
    _apply_mix(scene)


def _update_mix_on(scene, _context):
    if scene.biomechanics_mix_on:
        _apply_mix(scene)


def _set_all(scene, value, only=None):
    """Every mixer slider to `value`; `only` = (region index, column index or None) is set to 1 instead."""
    _state["busy"] = True
    try:
        for i in range(len(mm.REGIONS)):
            for c in range(4):
                target = value
                if only is not None and only[0] == i and (only[1] is None or only[1] == c):
                    target = 1.0
                setattr(scene, _mix_prop(i, c), target)
        scene.biomechanics_mix_pelvis = value if only is None else 0.0
    finally:
        _state["busy"] = False
    _apply_mix(scene)


class BIOMECHANICS_OT_mix_set(bpy.types.Operator):
    """Set every mixer slider at once"""

    bl_idname = "biomechanics.mix_set"
    bl_label = "Set Mixer"

    value: bpy.props.FloatProperty(default=0.0)

    def execute(self, context):
        context.scene.biomechanics_mix_on = True
        _set_all(context.scene, self.value)
        return {"FINISHED"}


class BIOMECHANICS_OT_mix_solo(bpy.types.Operator):
    """Solo: only this ingredient at full, everything else as in the From pose"""

    bl_idname = "biomechanics.mix_solo"
    bl_label = "Solo"

    region: bpy.props.IntProperty(default=0)
    column: bpy.props.IntProperty(default=-1)  # -1: the whole row

    def execute(self, context):
        context.scene.biomechanics_mix_on = True
        _set_all(context.scene, 0.0, only=(self.region, None if self.column < 0 else self.column))
        return {"FINISHED"}


# ---------------------------------------------------------------- 8. joint gap map


def _neighbours(scene, names):
    """{bone: {neighbour: reach in scene units}}: bones in contact at the scan, the spine's and the ribs' neighbours."""
    from . import ct_rig

    units = ct_rig._units(scene)
    near = scene.biomechanics_move_gap_reach / units
    wide = scene.biomechanics_move_gap_rib_reach / units
    table = {}

    def add(a, b, reach):
        if a in names and b in names and a != b:
            table.setdefault(a, {})[b] = max(reach, table.get(a, {}).get(b, 0.0))
            table.setdefault(b, {})[a] = max(reach, table.get(b, {}).get(a, 0.0))

    for a, b, _gap in ct_rig.contact_pairs(scene):
        add(a, b, near)
    column = [n for n in mm.SPINE if n in names]
    for lo, hi in zip(column[:-1], column[1:]):
        add(lo, hi, near)
    for side in ("left", "right"):
        for level in range(1, 13):
            rib = f"rib_{side}_{level}"
            add(rib, f"vertebrae_T{level}", near)
            add(rib, f"vertebrae_T{level - 1}", near)
            if scene.biomechanics_move_gap_ribs:
                add(rib, f"rib_{side}_{level + 1}", wide)
    return table


def measure_gaps(scene, full_mesh=True):
    """Per bone: (local points, gap change in scene units (NaN away from any neighbour)); plus the
    table of disc spaces and joints. full_mesh=False measures on the decimated proxies (for the report)."""
    from . import ct_rig

    picked = compare_poses(scene)
    if picked is None:
        return None
    first, second, a, b = picked
    s = static(scene)
    rig = s["rig"]
    bones = {name: obj for name, obj in ct_rig.bone_objects().items() if name in a and name in b}
    fields = {}
    for name, obj in bones.items():
        field = ct_rig.bone_field(obj, scene, compute=False)
        if field is not None:
            fields[name] = field
    table = _neighbours(scene, set(fields))
    out, pairs = {}, []
    for name, obj in bones.items():
        linked = [(other, reach) for other, reach in table.get(name, {}).items() if other in fields]
        if not linked:
            continue
        points = _mesh_points(obj) if full_mesh else s["points"].get(name)
        if points is None or not len(points):
            continue
        change, _gap, which = mm.gap_change(points, a[name], b[name], [(fields[o], a[o], b[o], reach) for o, reach in linked], 0.0)
        out[name] = (points, change)
        for index, (other, _reach) in enumerate(linked):
            mine = np.where(which == index, change, np.nan)
            if name in rig.frame and np.isfinite(mine).sum() >= 8:
                sides = mm.gap_sides(rig, name, points, mine)
                if sides is not None:
                    pairs.append({"bone": name, "other": other, **{k: (v * rig.mm if isinstance(v, float) else v) for k, v in sides.items()}})
    # a disc: how much the space between its two vertebrae changes, painted on the disc itself
    discs = {}
    for disc in ct_rig.collection_meshes(ct_rig.names.COLLECTION_DISCS).values():
        m = mm.DISC_RE.match(disc.name)
        if not m or disc.name not in a or disc.name not in b:
            continue
        upper, lower = "vertebrae_" + m.group(1), "sacrum" if m.group(2) == "S1" else "vertebrae_" + m.group(2)
        if upper not in fields or lower not in fields:
            continue
        points = _mesh_points(disc, None if full_mesh else 2000)
        thickness = []
        for pose in (a, b):
            world = mm.apply(pose[disc.name], points)
            thickness.append(sum(np.asarray(fields[v].sample(mm.apply(mm.inverse(pose[v]), world)), dtype=np.float64) for v in (upper, lower)))
        discs[disc.name] = (points, thickness[1] - thickness[0])
    return {"pair": (first, second), "bones": out, "discs": discs, "pairs": pairs}


def _paint(obj, colours):
    mesh = obj.data
    attr = mesh.color_attributes.get(ATTRIBUTE)
    if attr is None or attr.domain != "POINT" or attr.data_type != "FLOAT_COLOR":
        if attr is not None:
            mesh.color_attributes.remove(attr)
        attr = mesh.color_attributes.new(ATTRIBUTE, "FLOAT_COLOR", "POINT")
    attr.data.foreach_set("color", colours.ravel())
    mesh.color_attributes.active_color = attr
    mesh.update()


def _gap_colours(change, full):
    """White where nothing faces the point, red where the gap closes, blue where it opens."""
    colours = np.ones((len(change), 4), dtype=np.float32)
    colours[:, :3] = 0.55  # no neighbour within reach: mid grey, so the measured surfaces stand out
    ok = np.isfinite(change)
    t = np.clip(np.abs(change[ok]) / full, 0.0, 1.0) ** 0.8
    target = np.where((change[ok] < 0)[:, None], np.array(WARM, dtype=np.float32), np.array(COOL, dtype=np.float32))
    colours[ok, :3] = 0.95 + (target - 0.95) * t[:, None]
    return colours


def show_gaps(scene):
    from . import ct_poses, ct_rig, ct_strain_view

    result = measure_gaps(scene, full_mesh=True)
    if result is None:
        _state["gaps"] = None
        return None
    full = scene.biomechanics_move_gap_full / ct_rig._units(scene)
    measured = {**result["bones"], **result["discs"]}
    for obj in ct_poses._objects():
        entry = measured.get(obj.name)
        if entry is not None and len(entry[1]) == len(obj.data.vertices):
            _paint(obj, _gap_colours(entry[1], full))
        else:
            _paint(obj, _gap_colours(np.full(len(obj.data.vertices), np.nan), full))
    for space in ct_strain_view._shading_spaces():
        space.shading.type = "SOLID"
        space.shading.color_type = "VERTEX"
    result["summary"] = gap_summary(result)
    _state["gaps"] = {"pair": result["pair"], "summary": result["summary"]}
    return result


def gap_summary(result):
    """Rows for the panel and the report: one per joint, with the wedge of a disc space."""
    rows = {}
    for pair in result["pairs"]:
        a, b = pair["bone"], pair["other"]
        key = tuple(sorted((a, b)))
        # keep the side seen from the upper bone of a spine pair (its left / right are the body's)
        better = key not in rows or (a in mm.SPINE and b in mm.SPINE and mm.SPINE.index(a) > mm.SPINE.index(b))
        if better:
            rows[key] = {"bone": a, "other": b, "label": f"{mm.short(a)} / {mm.short(b)}", **{k: pair[k] for k in ("all", "left", "right", "front", "back", "most_open", "most_closed", "points")}}
    return sorted(rows.values(), key=lambda r: -max(abs(r["most_open"]), abs(r["most_closed"])))


def _update_gaps(scene, _context):
    from . import ct_strain_view

    if scene.biomechanics_move_gaps:
        if getattr(scene, "biomechanics_move_breakdown", False):
            scene.biomechanics_move_breakdown = False
        if getattr(scene, "biomechanics_motion_heat", False):
            scene.biomechanics_motion_heat = False
        if show_gaps(scene) is None:
            _state["message"] = "Pick two different poses under Compare first"
    else:
        _state["gaps"] = None
        for space in ct_strain_view._shading_spaces():
            if space.shading.color_type == "VERTEX":
                space.shading.color_type = "MATERIAL"


class BIOMECHANICS_OT_move_gaps_refresh(bpy.types.Operator):
    """Measure the gaps again (after new Compare picks or new settings)"""

    bl_idname = "biomechanics.move_gaps_refresh"
    bl_label = "Measure Again"

    def execute(self, context):
        if show_gaps(context.scene) is None:
            self.report({"ERROR"}, "Pick two different poses under Compare first")
            return {"CANCELLED"}
        return {"FINISHED"}


# ---------------------------------------------------------------- report and export


def extra_results(scene, first, second):
    """Leaders-and-followers and muscle-fit results written by tools/movement, when they match this pair."""
    from . import ct_rig

    extra = {}
    for key, filename in (("followers", "movement_followers.json"), ("fit", "movement_fit.json")):
        path = ct_rig._cache_path(scene, filename)
        if not os.path.exists(path):
            continue
        try:
            with open(path) as handle:
                document = json.load(handle)
        except (OSError, ValueError):
            continue
        if document.get("from") == first and document.get("to") == second:
            extra[key] = document[key]
    return extra


def build_report(scene):
    """(html path, result) for the Compare pair; also writes the export and the result as JSON."""
    from . import ct_rig

    picked = compare_poses(scene)
    if picked is None:
        raise ValueError("Pick two different poses under Compare first")
    first, second, _a, _b = picked
    data = export_data(scene)
    mm.save_export(export_path(scene), data)
    rig = static(scene)["rig"]
    result = mm.analyse(rig, data, first, second)
    gaps = measure_gaps(scene, full_mesh=False)
    if gaps is not None:
        result["gaps"] = gap_summary(gaps)
    result.update(extra_results(scene, first, second))
    result = mm.plain(result)
    with open(ct_rig._cache_path(scene, "movement_report.json"), "w") as handle:
        json.dump(result, handle)
    path = ct_rig._cache_path(scene, "movement_report.html")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(movement_report.build_html(result))
    return path, result


class BIOMECHANICS_OT_move_report(bpy.types.Operator):
    """Write the movement report for the two Compare poses (joint chart, key joints, posture numbers, what the targets agree on, muscles, joint gaps) and open it in the browser"""

    bl_idname = "biomechanics.move_report"
    bl_label = "Movement Report"

    def execute(self, context):
        try:
            path, _result = build_report(context.scene)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        bpy.ops.wm.url_open(url=Path(path).as_uri())
        self.report({"INFO"}, f"Report written to {path}")
        return {"FINISHED"}


class BIOMECHANICS_OT_move_refresh(bpy.types.Operator):
    """Read the bones, frames and strings again (after strings were rebuilt or bones changed)"""

    bl_idname = "biomechanics.move_refresh"
    bl_label = "Reread Rig"

    def execute(self, context):
        static(context.scene, refresh=True)
        pose_pair_changed(context.scene)
        return {"FINISHED"}


# ---------------------------------------------------------------- 4 and 5b: the solver tests


def _solver_documents(scene):
    """{'followers': document, 'fit': document} as tools/movement wrote them (any pose pair)."""
    from . import ct_rig

    out = {}
    for key, filename in (("followers", "movement_followers.json"), ("fit", "movement_fit.json")):
        path = ct_rig._cache_path(scene, filename)
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as handle:
                    out[key] = json.load(handle)
            except (OSError, ValueError):
                pass
    return out


def solver_tests_running():
    process = _solver["process"]
    return process is not None and process.poll() is None


def _solver_poll():
    process = _solver["process"]
    if process is None:
        return None
    code = process.poll()
    if code is None:
        return 1.0
    if _solver["log"] is not None:
        _solver["log"].close()
    _solver["process"] = _solver["log"] = None
    _solver["message"] = "Solver tests finished" if code == 0 else f"Solver tests stopped with an error (see movement_solver.log, code {code})"
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            area.tag_redraw()
    return None


class BIOMECHANICS_OT_move_solver_run(bpy.types.Operator):
    """Run Leaders and followers and the Muscle recipe for the two Compare poses in the solver (in the background, a few minutes); the results appear here and in the Movement Report"""

    bl_idname = "biomechanics.move_solver_run"
    bl_label = "Run Solver Tests"

    def execute(self, context):
        from . import ct_rig

        scene = context.scene
        if solver_tests_running():
            self.report({"WARNING"}, "The solver tests are still running")
            return {"CANCELLED"}
        picked = compare_poses(scene)
        if picked is None:
            self.report({"ERROR"}, "Pick two different poses under Compare first")
            return {"CANCELLED"}
        first, second, _a, _b = picked
        mm.save_export(export_path(scene), export_data(scene))
        script = ct_rig.REPOSITORY / "tools" / "movement" / "solver_tests.py"
        cache = os.path.dirname(export_path(scene))
        log_path = os.path.join(cache, "movement_solver.log")
        _solver["log"] = open(log_path, "w", encoding="utf-8")
        command = [ct_rig.solver_python(scene), str(script), "--cache", cache, "--from", first, "--to", second]
        _solver["process"] = subprocess.Popen(command, stdout=_solver["log"], stderr=subprocess.STDOUT, cwd=str(ct_rig.REPOSITORY))
        _solver["pair"] = (first, second)
        _solver["message"] = f"Running for {first} -> {second} ..."
        if not bpy.app.timers.is_registered(_solver_poll):
            bpy.app.timers.register(_solver_poll, first_interval=1.0)
        self.report({"INFO"}, f"Solver tests started; progress in {log_path}")
        return {"FINISHED"}


def load_solver_poses(scene):
    """Save the poses the solver tests settled in as saved poses named 'Solver: ...'; returns their names.

    The names do not carry the target pose, so a new run for another target replaces them.
    """
    from . import ct_poses, ct_rig

    keep = {obj.name: obj.matrix_world.copy() for obj in ct_rig.neutral_objects()}
    added = []
    for filename in ("movement_followers.npz", "movement_fit.npz"):
        path = ct_rig._cache_path(scene, filename)
        if not os.path.exists(path):
            continue
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            for k, title in enumerate(meta["poses"]):
                stack = z[f"pose_{k}"]
                write_pose(scene, {bone: stack[i] for i, bone in enumerate(meta["bones"])})
                # custom property names hold 63 characters, the pose prefix takes 18 of them
                name = (SOLVER_POSE_PREFIX + title + (" held" if filename == "movement_followers.npz" else ""))[:45]
                ct_poses.save_pose(scene, name)
                added.append(name)
    for name, matrix in keep.items():
        obj = bpy.data.objects.get(name)
        if obj is not None:
            obj.matrix_world = matrix
    from . import ct_pin

    ct_pin.after_raw_write(scene)
    return added


class BIOMECHANICS_OT_move_solver_load(bpy.types.Operator):
    """Add the poses the solver tests settled in to the saved poses (named 'Solver: ...'), so they can be loaded, compared and measured like any other pose"""

    bl_idname = "biomechanics.move_solver_load"
    bl_label = "Load Solver Poses"

    def execute(self, context):
        added = load_solver_poses(context.scene)
        if not added:
            self.report({"ERROR"}, "No solver results yet: Run Solver Tests first")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Saved {len(added)} poses: {', '.join(added)}")
        return {"FINISHED"}


class BIOMECHANICS_OT_move_recipe_apply(bpy.types.Operator):
    """Send the fitted muscle recipe to the running rig: every muscle of the recipe contracts to its level (Release All lets go again)"""

    bl_idname = "biomechanics.move_recipe_apply"
    bl_label = "Apply Muscle Recipe"

    def execute(self, context):
        from . import ct_contract, ct_rig

        fit = _solver_documents(context.scene).get("fit")
        if not fit:
            self.report({"ERROR"}, "No muscle recipe yet: Run Solver Tests first")
            return {"CANCELLED"}
        if not ct_rig.solver_running():
            self.report({"ERROR"}, "Start the rig's solver first (the recipe is held by the live muscles)")
            return {"CANCELLED"}
        recipe = {row["muscle"]: float(row["level"]) for row in fit["fit"]["muscles"]}
        ct_contract._held.clear()
        ct_contract._held.update(recipe)
        ct_rig.link().set_activations(recipe)
        self.report({"INFO"}, f"{len(recipe)} muscles contracted for {fit['to']}")
        return {"FINISHED"}


def _draw_solver(box, scene):
    row = box.row(align=True)
    row.operator(BIOMECHANICS_OT_move_solver_run.bl_idname, icon="PLAY")
    row.enabled = not solver_tests_running()
    if _solver["message"]:
        box.label(text=_solver["message"], icon="TIME" if solver_tests_running() else "INFO")
    documents = _solver_documents(scene)
    if not documents:
        box.label(text="Not run yet. Takes a few minutes; Blender stays usable.")
        return
    followers = documents.get("followers")
    if followers:
        column = box.column(align=True)
        column.label(text=f"Leaders and followers: {followers['from']} -> {followers['to']}  ({followers.get('made', '')})")
        for test in followers["followers"]:
            column.label(text=f"Held: {test['title']}", icon="PINNED")
            for g in test["groups"]:
                column.label(text=f"      {g['group']}: {g['arrived'] * 100:.0f}% arrived, {g['left_mm']:.1f} of {g['needed_mm']:.1f} mm left")
    fit = documents.get("fit")
    if fit:
        column = box.column(align=True)
        result = fit["fit"]
        column.label(text=f"Muscle recipe: {fit['from']} -> {fit['to']}  ({fit.get('made', '')})")
        column.label(text=f"      {max(result.get('share', 0.0), 0.0) * 100:.0f}% of the way: {result.get('needed_mm', 0.0):.1f} mm before, {result.get('left_mm', 0.0):.1f} mm after")
        for muscle in result["muscles"][:8]:
            column.label(text=f"      {muscle['muscle'].replace('_', ' ')}: {muscle['level'] * 100:.0f}%")
        if len(result["muscles"]) > 8:
            column.label(text=f"      and {len(result['muscles']) - 8} more (see the report)")
        box.operator(BIOMECHANICS_OT_move_recipe_apply.bl_idname, icon="FORCE_HARMONIC")
    box.operator(BIOMECHANICS_OT_move_solver_load.bl_idname, icon="IMPORT")


# ---------------------------------------------------------------- panel


def _fold(layout, scene, prop, text, icon):
    row = layout.row(align=True)
    opened = getattr(scene, prop)
    row.prop(scene, prop, text=text, icon="TRIA_DOWN" if opened else "TRIA_RIGHT", emboss=False)
    row.label(text="", icon=icon)
    return opened


def spine_shifts(scene):
    """mm.spine_shifts for the Compare pair, None without one."""
    picked = compare_poses(scene)
    if picked is None:
        return None
    _first, _second, a, b = picked
    return mm.spine_shifts(static(scene)["rig"], a, b)


def _draw_spine_shifts(box, scene):
    """Every vertebra, top down: how far its joint slides on the vertebra below, by direction."""
    key = (getattr(scene, "biomechanics_pose_a", ""), getattr(scene, "biomechanics_pose_b", ""), id(_state.get("rows")))
    if _state.get("shift_key") != key:
        _state["shift_key"], _state["shifts"] = key, spine_shifts(scene)
    shifts = _state.get("shifts")
    if not shifts:
        return
    if not _fold(box, scene, "biomechanics_move_show_shifts", "Every vertebra's slide (mm)", "EMPTY_ARROWS"):
        return

    column = box.column(align=True)
    column.label(text="  the disc centre moving against the vertebra below")
    grid = column.grid_flow(row_major=True, columns=5, even_columns=False, align=True)
    for head in ("", "total", "left / right", "fwd / back", "up / down"):
        grid.label(text=head)
    for row in reversed(shifts):
        grid.label(text=mm.short(row["bone"]))
        grid.label(text=f"{row['slide_total_mm']:.1f}")
        for _part, value, word in row["slide_mm"]:
            grid.label(text=f"{abs(value):.1f} {word}" if abs(value) >= 0.05 else "-")


def _draw_breakdown(box, scene):
    box.prop(scene, "biomechanics_move_breakdown", toggle=True, icon="ORIENTATION_LOCAL")
    if not scene.biomechanics_move_breakdown:
        return
    box.prop(scene, "biomechanics_move_part", expand=True)
    part = scene.biomechanics_move_part
    column = box.column(align=True)
    if part == "SLIDE":
        column.prop(scene, "biomechanics_move_full_mm")
        column.label(text="grey 0, red = that many mm and more")
    elif part == "RANGE":
        column.label(text="grey 0, yellow half, red all of the joint's normal range")
    else:
        column.prop(scene, "biomechanics_move_full_deg")
        words = {"BEND": ("forward / rib front up", "back / rib front down"), "SIDE": ("to the left / rib side up", "to the right / rib side down"),
                 "TWIST": ("to the left / rib flares out", "to the right / rib flares in")}[part]
        column.label(text=f"red: {words[0]}")
        column.label(text=f"blue: {words[1]}")
    rows = _state.get("rows")
    if not rows:
        column.label(text="Pick two different poses under Compare", icon="INFO")
        return
    if part == "SLIDE":
        _draw_spine_shifts(box, scene)
    ranked = sorted(rows, key=lambda r: -abs(_row_value(r, part)[0]))
    column.label(text="Most:")
    for row in ranked[:8]:
        column.label(text=f"  {row['label']}  {_row_value(row, part)[1]}")
    active = bpy.context.view_layer.objects.active
    row = next((r for r in rows if active is not None and r["bone"] == active.name), None)
    if row is not None:
        detail = box.column(align=True)
        detail.label(text=row["label"], icon="RESTRICT_SELECT_OFF")
        for (name, value, word), share in zip(row["parts"], row["share"]):
            text = f"  {mm.PART_TITLES[name]} {word} {abs(value):.1f} deg"
            if share is not None:
                text += f"  ({share * 100:.0f}% of range)"
            detail.label(text=text)
        slides = ", ".join(f"{abs(v):.1f} {word}" for _n, v, word in row["slide_mm"] if abs(v) >= 0.2)
        detail.label(text=f"  slides {row['slide_total_mm']:.1f} mm" + (f" ({slides})" if slides else ""))
        if row.get("hinge_deg") is not None:
            detail.label(text=f"  on its hinge {abs(row['hinge_deg']):.1f} of {row['degrees']:.1f} deg")


def _draw_key(box, scene):
    box.operator(BIOMECHANICS_OT_move_key_rank.bl_idname, icon="SORTSIZE")
    key = _state.get("key")
    if not key:
        return
    rows = key["rows"]
    box.prop(scene, "biomechanics_move_key_count", slider=True)
    column = box.column(align=True)
    column.label(text=f"{key['pair'][0]} -> {key['pair'][1]}: {key['start_mm']:.1f} mm off at the start")
    shown = scene.biomechanics_move_key_count
    block = rows[-1] if rows[-1].get("members") else None
    single = rows[:-1] if block else rows
    for i, row in enumerate(single[:12]):
        column.label(text=f"{i + 1}. {row['label']}  {row['explained'] * 100:.0f}%", icon="CHECKMARK" if i < shown else "DOT")
    if len(single) > 12:
        column.label(text=f"... {len(single) - 12} more in the report, up to {single[-1]['explained'] * 100:.0f}%")
    if block:
        column.label(text=f"{len(rows)}. {block['label']}  {block['explained'] * 100:.0f}%", icon="CHECKMARK" if shown >= len(rows) else "DOT")
        column.label(text="Their turns cancel each other out: alone each one makes it worse", icon="INFO")


def _draw_mixer(box, scene):
    row = box.row(align=True)
    row.prop(scene, "biomechanics_mix_on", toggle=True, icon="MODIFIER")
    row.operator(BIOMECHANICS_OT_mix_set.bl_idname, text="From").value = 0.0
    row.operator(BIOMECHANICS_OT_mix_set.bl_idname, text="To").value = 1.0
    if not scene.biomechanics_mix_on:
        return
    grid = box.column(align=True)
    head = grid.row(align=True)
    head.label(text="")
    for title in ("bend", "side", "twist", "slide"):
        head.label(text=title)
    head.label(text="", icon="BLANK1")
    for i, region in enumerate(mm.REGIONS):
        if region.startswith("ribs") and region.endswith("left"):
            head = grid.row(align=True)
            head.label(text="")
            for title in ("pump", "bucket", "flare", "slide"):
                head.label(text=title)
            head.label(text="", icon="BLANK1")
        row = grid.row(align=True)
        row.label(text=region)
        for c in range(4):
            row.prop(scene, _mix_prop(i, c), text="", slider=True)
        solo = row.operator(BIOMECHANICS_OT_mix_solo.bl_idname, text="", icon="SOLO_ON")
        solo.region, solo.column = i, -1
    box.prop(scene, "biomechanics_mix_pelvis", slider=True)
    box.label(text="0 = as in From, 1 = as in To. The star solos a row.", icon="INFO")


def _draw_gaps(box, scene):
    row = box.row(align=True)
    row.prop(scene, "biomechanics_move_gaps", toggle=True, icon="MOD_SHRINKWRAP")
    if not scene.biomechanics_move_gaps:
        return
    row.operator(BIOMECHANICS_OT_move_gaps_refresh.bl_idname, text="", icon="FILE_REFRESH")
    column = box.column(align=True)
    column.prop(scene, "biomechanics_move_gap_full")
    column.prop(scene, "biomechanics_move_gap_reach")
    column.prop(scene, "biomechanics_move_gap_ribs")
    if scene.biomechanics_move_gap_ribs:
        column.prop(scene, "biomechanics_move_gap_rib_reach")
    column.label(text="red closes, blue opens, white unchanged, grey not facing a bone")
    gaps = _state.get("gaps")
    if gaps:
        column.label(text="Changes most (closes / opens mm):")
        for row in gaps["summary"][:8]:
            column.label(text=f"  {row['label']}  {row['most_closed']:+.1f} / {row['most_open']:+.1f}")


def draw(layout, scene):
    box = layout.box()
    box.label(text="Movement", icon="TRACKING")
    picked = getattr(scene, "biomechanics_pose_a", ""), getattr(scene, "biomechanics_pose_b", "")
    box.label(text=f"{picked[0] or '?'} -> {picked[1] or '?'}  (the Compare picks)")
    row = box.row(align=True)
    row.scale_y = 1.3
    row.operator(BIOMECHANICS_OT_move_report.bl_idname, icon="TEXT")
    row.operator(BIOMECHANICS_OT_move_refresh.bl_idname, text="", icon="FILE_REFRESH")
    if _fold(box, scene, "biomechanics_move_show_breakdown", "Breakdown", "ORIENTATION_LOCAL"):
        _draw_breakdown(box.box(), scene)
    if _fold(box, scene, "biomechanics_move_show_key", "Key joints", "SORTSIZE"):
        _draw_key(box.box(), scene)
    if _fold(box, scene, "biomechanics_move_show_mixer", "Mixer", "MODIFIER"):
        _draw_mixer(box.box(), scene)
    if _fold(box, scene, "biomechanics_move_show_gaps", "Joint gaps", "MOD_SHRINKWRAP"):
        _draw_gaps(box.box(), scene)
    if _fold(box, scene, "biomechanics_move_show_solver", "Solver tests", "PHYSICS"):
        _draw_solver(box.box(), scene)


# ---------------------------------------------------------------- registration


CLASSES = (BIOMECHANICS_OT_move_key_rank, BIOMECHANICS_OT_mix_set, BIOMECHANICS_OT_mix_solo, BIOMECHANICS_OT_move_gaps_refresh,
           BIOMECHANICS_OT_move_report, BIOMECHANICS_OT_move_refresh, BIOMECHANICS_OT_move_solver_run, BIOMECHANICS_OT_move_solver_load,
           BIOMECHANICS_OT_move_recipe_apply)
_PROPERTIES = []


def _add(name, prop):
    setattr(bpy.types.Scene, name, prop)
    _PROPERTIES.append(name)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    _add("biomechanics_move_breakdown", bpy.props.BoolProperty(
        name="Breakdown Colours", default=False, update=_update_breakdown,
        description="Colour every bone by one part of its joint's turn between the two Compare poses, with a sign"))
    _add("biomechanics_move_part", bpy.props.EnumProperty(name="Part", items=PARTS, default="BEND", update=_update_part))
    _add("biomechanics_move_full_deg", bpy.props.FloatProperty(name="Full colour at (deg)", default=8.0, min=1.0, max=45.0, update=_update_part))
    _add("biomechanics_move_full_mm", bpy.props.FloatProperty(name="Full colour at (mm)", default=5.0, min=0.5, max=50.0, update=_update_part))
    _add("biomechanics_move_key_count", bpy.props.IntProperty(
        name="Key joints moved", default=0, min=0, max=60, update=_update_key_count,
        description="Show the skeleton with only the first N key joints moved to the To pose; everything else as in the From pose"))
    _add("biomechanics_mix_on", bpy.props.BoolProperty(
        name="Mixer", default=False, update=_update_mix_on,
        description="Build the pose on screen from chosen ingredients of the move between the two Compare poses"))
    _add("biomechanics_mix_pelvis", bpy.props.FloatProperty(
        name="Pelvis in space", default=0.0, min=0.0, max=1.0, update=_update_mix,
        description="How much of the pelvis's own move in space to apply (0 keeps the pelvis where it is in the From pose)"))
    for i, region in enumerate(mm.REGIONS):
        for c, column in enumerate(MIX_COLUMNS):
            _add(_mix_prop(i, c), bpy.props.FloatProperty(
                name=f"{region} {column}", default=0.0, min=0.0, max=1.5, soft_max=1.0, update=_update_mix,
                description=f"How much of the {region} joints' {column} to apply (0 = From pose, 1 = To pose)"))
    _add("biomechanics_move_gaps", bpy.props.BoolProperty(
        name="Joint Gap Map", default=False, update=_update_gaps,
        description="Colour facing bone surfaces and the discs by how much the gap opens or closes between the two Compare poses"))
    _add("biomechanics_move_gap_full", bpy.props.FloatProperty(name="Full colour at (mm)", default=3.0, min=0.2, max=30.0))
    _add("biomechanics_move_gap_reach", bpy.props.FloatProperty(name="Joint reach (mm)", default=10.0, min=1.0, max=40.0, description="Surfaces closer than this to a neighbouring bone in the From pose are measured"))
    _add("biomechanics_move_gap_ribs", bpy.props.BoolProperty(name="Spaces between ribs", default=True, description="Also measure the space from each rib to the next rib"))
    _add("biomechanics_move_gap_rib_reach", bpy.props.FloatProperty(name="Rib space reach (mm)", default=30.0, min=5.0, max=60.0))
    for name, default in (("biomechanics_move_show_breakdown", True), ("biomechanics_move_show_key", False), ("biomechanics_move_show_mixer", False), ("biomechanics_move_show_gaps", False),
                          ("biomechanics_move_show_solver", False), ("biomechanics_move_show_shifts", True)):
        _add(name, bpy.props.BoolProperty(default=default))


def unregister():
    if bpy.app.timers.is_registered(_solver_poll):
        bpy.app.timers.unregister(_solver_poll)
    if solver_tests_running():
        _solver["process"].terminate()
    scene = getattr(bpy.context, "scene", None)
    try:
        if scene is not None and getattr(scene, "biomechanics_move_breakdown", False):
            _restore_colors()
    except Exception:  # noqa: BLE001 - unloading must not fail on a half-closed file
        pass
    for name in _PROPERTIES:
        if hasattr(bpy.types.Scene, name):
            delattr(bpy.types.Scene, name)
    _PROPERTIES.clear()
    for cls in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass
    _static.clear()
    _state.update(rows=None, key=None, gaps=None, busy=False, message="")
