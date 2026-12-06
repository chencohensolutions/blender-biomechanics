"""Blender side of the automatic rib alignment: operator "Align Ribs Automatically".

Works on whatever pose the bones are in. Gathers each rib's proxy vertices, its head and
tubercle attachment points (from the costovertebral and costotransverse ligament strings),
the vertebra centres, the sternum and its cartilage attachments, runs the two-stage
minimisation in `rib_alignment`, rotates every rib about its own head, moves the sternum
and the cartilage pieces along, and reports the mirror measures before and after. The
result can then be saved as a pose with the Poses box. Nothing is written to disk.
"""

import bpy  # pyright: ignore[reportMissingImports]
import numpy as np
from mathutils import Matrix  # pyright: ignore[reportMissingImports]

from . import ct_rig, rib_alignment


def _world_delta(obj):
    """Current world matrix relative to the stored neutral: current = delta @ neutral."""
    neutral = np.asarray(ct_rig.neutral_matrix(obj), dtype=np.float64)
    current = np.array(obj.matrix_world, dtype=np.float64)
    return current @ np.linalg.inv(neutral)


def _points_now(obj, points_neutral_world):
    D = _world_delta(obj)
    return np.asarray(points_neutral_world) @ D[:3, :3].T + D[:3, 3]


def gather_cage(scene):
    """Build a rib_alignment.RibCage from the scene's current bone matrices."""
    units = ct_rig._units(scene)  # mm per Blender unit
    bones = dict(ct_rig.bone_objects())
    specs = ct_rig.string_specs(scene)
    head, tubercle, sternum_attach, closures = {}, {}, {}, []
    for spec in specs:
        label = spec.get("label", "")
        kind = spec.get("kind")
        if kind == "ligament":
            for bone, point in spec["points"]:
                if not bone.startswith("rib_"):
                    continue
                if label.startswith("Radiate"):
                    head.setdefault(bone, []).append(point)
                elif label.startswith("Costotransverse"):
                    tubercle.setdefault(bone, []).append(point)
        if "cartilage" in label.lower() or kind == "cartilage":
            pts = [(bone, np.asarray(point)) for bone, point in spec["points"]]
            ribs_in = [(b, p) for b, p in pts if b.startswith("rib_")]
            stern = [p for b, p in pts if b == "sternum"]
            if ribs_in and stern:
                sternum_attach[ribs_in[0][0]] = stern[0]
                closures.append((ribs_in[0][0], ribs_in[0][1], "sternum", stern[0]))
            elif len(ribs_in) >= 2:
                closures.append((ribs_in[0][0], ribs_in[0][1], ribs_in[1][0], ribs_in[1][1]))
    ribs = {}
    for name, obj in bones.items():
        if not name.startswith("rib_"):
            continue
        vertices, _tri = ct_rig.proxy_geometry(obj, scene)
        neutral = np.asarray(ct_rig.neutral_matrix(obj), dtype=np.float64)
        world_neutral = np.asarray(vertices) @ neutral[:3, :3].T + neutral[:3, 3]
        points = _points_now(obj, world_neutral)
        level = int(name.rsplit("_", 1)[1])
        vert = f"vertebrae_T{level}"
        if vert not in bones:
            continue
        head_pt = _points_now(obj, np.mean(head[name], axis=0)[None])[0] if name in head else points[np.argmax(points @ _posterior(bones))]
        tub_pt = _points_now(obj, np.mean(tubercle[name], axis=0)[None])[0] if name in tubercle else head_pt + np.array([0.02 if "right" in name else -0.02, 0, 0])
        ribs[name] = {"points": points, "head": head_pt, "tubercle": tub_pt, "vertebra": vert, "end": _costal_end(points, head_pt)}
    vertebrae = {n: _centre_now(bones[n], scene) for n in bones if n.startswith("vertebrae_")}
    sternum = None
    if "sternum" in bones:
        attach_now = {rib: _points_now(bones["sternum"], pt[None])[0] for rib, pt in sternum_attach.items()}
        sternum = {"attach": attach_now}
    closures_now = []
    for a, pa, b, pb in closures:
        if a not in ribs or (b != "sternum" and b not in ribs) or (b == "sternum" and "sternum" not in bones):
            continue
        closures_now.append((a, _points_now(bones[a], pa[None])[0], b, _points_now(bones[b], pb[None])[0]))
    hips = [_centre_now(bones[n], scene) for n in ("hip_left", "hip_right")]
    return rib_alignment.RibCage(ribs, vertebrae, sternum, hips[0], hips[1], 1.0 / units, closures=closures_now), bones


def _centre_now(obj, scene):
    """Geometric centre of the bone's proxy in the current pose (object origins are not bone centres)."""
    vertices, _tri = ct_rig.proxy_geometry(obj, scene)
    neutral = np.asarray(ct_rig.neutral_matrix(obj), dtype=np.float64)
    centre = np.asarray(vertices).mean(axis=0) @ neutral[:3, :3].T + neutral[:3, 3]
    return _points_now(obj, centre[None])[0]


def _posterior(bones):
    lateral = _centre_now(bones["hip_right"], bpy.context.scene) - _centre_now(bones["hip_left"], bpy.context.scene)
    lateral /= np.linalg.norm(lateral)
    return -np.cross(lateral, np.array([0.0, 0.0, 1.0]))


def _costal_end(points, head):
    """The rib's anterior end: the vertex farthest from the head along the rib."""
    return points[np.argmax(np.linalg.norm(points - head, axis=1))]


REFERENCE_POSE = "Aligned neutral + ribs"


def reference_lines(scene, pose_name):
    """Per-rib centrelines (relative to the head, pelvis frame) measured in a saved pose, or None."""
    from . import ct_poses

    if pose_name not in ct_poses.pose_names(scene):
        return None
    ct_poses.save_pose(scene, "__rib_align_current")
    try:
        ct_poses.load_pose(scene, pose_name)
        bpy.context.view_layer.update()
        cage, _bones = gather_cage(scene)
        return cage.relative_lines()
    finally:
        ct_poses.load_pose(scene, "__rib_align_current")
        ct_poses.delete_pose(scene, "__rib_align_current")
        bpy.context.view_layer.update()


def apply_alignment(scene, report=None, starts=5, reference_pose=REFERENCE_POSE, tubercle_slack_mm=None, max_turn_deg=None):
    """Run the minimisation and move the bones. Returns a dict of tables and the rotations."""
    reference = reference_lines(scene, reference_pose) if reference_pose else None
    cage, bones = gather_cage(scene)
    cage.reference = reference
    cage.tubercle_slack_mm = tubercle_slack_mm
    cage.max_turn_deg = max_turn_deg
    out = {"mirror_before": rib_alignment.mirror_table(cage), "even_before": rib_alignment.evenness_table(cage)}
    rot, summary = rib_alignment.align_cage(cage, starts=starts, report=report)
    sternum_T = rib_alignment.fit_sternum(cage, rot)
    for name, rotvec in rot.items():
        T = rib_alignment.rib_transform(cage, name, rotvec)
        obj = bones[name]
        obj.matrix_world = Matrix((T @ np.array(obj.matrix_world, dtype=np.float64)).tolist())
        side, level = name.replace("rib_", "").rsplit("_", 1)
        cart = bones.get(f"costal_cartilage_{side}_{level}")
        if cart is not None:
            cart.matrix_world = Matrix((T @ np.array(cart.matrix_world, dtype=np.float64)).tolist())
    if "sternum" in bones:
        obj = bones["sternum"]
        obj.matrix_world = Matrix((sternum_T @ np.array(obj.matrix_world, dtype=np.float64)).tolist())
    bpy.context.view_layer.update()
    out["mirror_after"] = rib_alignment.mirror_table(cage, rot)
    out["even_after"] = rib_alignment.evenness_table(cage, rot)
    out["still_off"] = rib_alignment.still_off(out["mirror_after"], out["even_after"])
    out["summary"] = summary
    out["rotations_deg"] = {n: float(np.degrees(np.linalg.norm(v))) for n, v in rot.items()}
    return out


def format_mirror(rows):
    lines = ["level | lateral view, left mirrored vs right: raw RMS mm | offset mm | tilt deg | shape RMS mm | head offset mm (anterior, up)"]
    for level, raw, offset, tilt, head, shape, ha, hu in rows:
        lines.append(f"  T{level:2d} | {raw:6.1f} | {offset:6.1f} | {tilt:6.1f} | {shape:6.1f} | {head:5.1f} ({ha:+5.1f}, {hu:+5.1f})")
    return "\n".join(lines)


def format_even(rows):
    lines = ["level | declination L / R deg (diff) | gap to rib above L / R mm (diff) | tubercle slide L / R mm"]
    for level, dl, dr, gl, gr, sl, sr in rows:
        lines.append(f"  T{level:2d} | {dl:6.1f} / {dr:6.1f} ({dl - dr:+5.1f}) | {gl:5.1f} / {gr:5.1f} ({gl - gr:+5.1f}) | {sl:4.1f} / {sr:4.1f}")
    return "\n".join(lines)


def format_report(out):
    parts = [
        "MIRROR BEFORE\n" + format_mirror(out["mirror_before"]),
        "MIRROR AFTER\n" + format_mirror(out["mirror_after"]),
        "EVENNESS BEFORE\n" + format_even(out["even_before"]),
        "EVENNESS AFTER\n" + format_even(out["even_after"]),
        "still off: " + (", ".join(f"T{l} (offset {o:.1f} mm, rotation {r:.1f} deg, gap diff {g:+.1f} mm)" for l, o, r, g in out["still_off"]) or "none"),
        "rotations deg: " + ", ".join(f"{k.replace('rib_', '')}:{v:.1f}" for k, v in out["rotations_deg"].items()),
    ]
    return "\n".join(parts)


class BIOMECHANICS_OT_ct_align_ribs(bpy.types.Operator):
    """Even out the rib cage in the current pose: every rib rotates about its head so each left/right pair mirrors and the pairs space evenly; sternum follows"""

    bl_idname = "biomechanics.ct_align_ribs"
    bl_label = "Align Ribs Automatically"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return ct_rig.is_ct_scene(context.scene) and not ct_rig.solver_running()

    reference_pose: bpy.props.StringProperty(name="Reference pose", default=REFERENCE_POSE, description="Saved pose whose rib cage shape is the target (empty: only even out the current cage)")  # type: ignore[valid-type]

    def execute(self, context):
        messages = []
        out = apply_alignment(context.scene, report=messages.append, reference_pose=self.reference_pose)
        worst_before = max(r[2] for r in out["mirror_before"])
        worst_after = max(r[2] for r in out["mirror_after"])
        off = ", ".join(f"T{l}" for l, _o, _r, _g in out["still_off"]) or "none"
        self.report({"INFO"}, f"ribs aligned: worst mirrored offset {worst_before:.1f} -> {worst_after:.1f} mm; still off: {off}")
        print(format_report(out))
        return {"FINISHED"}


CLASSES = (BIOMECHANICS_OT_ct_align_ribs,)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass  # class replaced by a module reload: nothing left to unregister


# ---------------------------------------------------------------- vertebral derotation


def derotate_thoracic(scene, max_deg=15.0, levels=range(1, 13)):
    """Untwist each thoracic vertebra so its two rib heads become mirror images in the lateral view.

    For level k the vertebra is rotated about its own centre: about the body's up axis by the
    angle that removes the anterior offset between the mirrored left head and the right head
    (axial derotation), and about the anterior axis by the angle that removes their height
    offset (coronal tilt). The ribs keep their orientation and follow their head point (the
    tubercle then sits a few mm off the transverse process, which the alignment's seating
    term and the costotransverse strings absorb). Returns rows
    (level, axial deg, tilt deg, head offset before mm, after mm).
    """
    cage, bones = gather_cage(scene)
    rows = []
    for level in levels:
        L, R, V = f"rib_left_{level}", f"rib_right_{level}", f"vertebrae_T{level}"
        if L not in cage.index or R not in cage.index or V not in bones:
            continue
        li, ri = cage.index[L], cage.index[R]
        centre = cage.vertebrae[V]
        hl = (cage.head[li] - centre) @ cage.frame  # (lateral, anterior, up)
        hr = (cage.head[ri] - centre) @ cage.frame
        width = abs(hl[0]) + abs(hr[0])
        if width < 1e-6:
            continue
        before = np.array([hl[1] - hr[1], hl[2] - hr[2]])  # mirrored-left minus right, sagittal
        axial = np.clip(np.arctan2(before[0], width), -np.radians(max_deg), np.radians(max_deg))
        tilt = np.clip(np.arctan2(before[1], width), -np.radians(max_deg), np.radians(max_deg))
        # left head is at negative lateral: rotating about +up by `axial` moves it anteriorly by |l| * axial
        # and the right head posteriorly, closing an anterior offset of the left head when axial < 0
        R_axial = rib_alignment.rotation_about(cage.up, -axial)
        R_tilt = rib_alignment.rotation_about(cage.anterior, tilt)
        Rm = R_tilt @ R_axial
        T = np.eye(4)
        T[:3, :3] = Rm
        T[:3, 3] = centre - Rm @ centre
        bones[V].matrix_world = Matrix((T @ np.array(bones[V].matrix_world, dtype=np.float64)).tolist())
        # the ribs keep their orientation (the vertebra turns underneath them): each rib and its
        # cartilage follow the displacement of the rib head only
        for rib, side in ((L, "left"), (R, "right")):
            head = cage.ribs[rib]["head"]
            shift = (Rm @ (head - centre) + centre) - head
            S = np.eye(4)
            S[:3, 3] = shift
            for name in (rib, f"costal_cartilage_{side}_{level}"):
                obj = bones.get(name)
                if obj is not None:
                    obj.matrix_world = Matrix((S @ np.array(obj.matrix_world, dtype=np.float64)).tolist())
        hl2 = (Rm @ (cage.head[li] - centre)) @ cage.frame
        hr2 = (Rm @ (cage.head[ri] - centre)) @ cage.frame
        after = np.array([hl2[1] - hr2[1], hl2[2] - hr2[2]])
        mm = 1.0 / cage.units_per_mm
        rows.append((level, float(np.degrees(-axial)), float(np.degrees(tilt)), float(np.linalg.norm(before) * mm), float(np.linalg.norm(after) * mm)))
    bpy.context.view_layer.update()
    return rows


def format_derotation(rows):
    lines = ["level | axial derotation deg (+ = left side forward) | coronal tilt deg | rib-head sagittal offset before -> after mm"]
    for level, axial, tilt, before, after in rows:
        lines.append(f"  T{level:2d} | {axial:+6.1f} | {tilt:+6.1f} | {before:5.1f} -> {after:4.1f}")
    return "\n".join(lines)


def string_strains(scene, kinds=("ligament", "disc"), bone_prefixes=("vertebrae_", "rib_", "sternum"), min_rest_mm=8.0):
    """Current strain of every ligament / disc string beyond its slack: [(label, strain, length mm)].
    Strings shorter than min_rest_mm at rest are skipped (a millimetre on a 3 mm string is not a strain figure)."""
    units = ct_rig._units(scene)
    bones = dict(ct_rig.bone_objects())
    deltas = {}
    out = []
    for spec in ct_rig.string_specs(scene):
        if spec.get("kind") not in kinds or len(spec["points"]) < 2:
            continue
        pts_now, pts_neutral = [], []
        ok = True
        for bone, point in spec["points"]:
            obj = bones.get(bone)
            if obj is None:
                ok = False
                break
            if bone not in deltas:
                deltas[bone] = _world_delta(obj)
            D = deltas[bone]
            pts_now.append(D[:3, :3] @ np.asarray(point) + D[:3, 3])
            pts_neutral.append(np.asarray(point))
        if not ok or not any(b.startswith(bone_prefixes) for b, _p in spec["points"]):
            continue
        length = sum(np.linalg.norm(b - a) for a, b in zip(pts_now, pts_now[1:]))
        rest = sum(np.linalg.norm(b - a) for a, b in zip(pts_neutral, pts_neutral[1:])) * (1.0 + float(spec.get("slack", 0.0)))
        if rest < min_rest_mm / units:
            continue
        strain = length / rest - 1.0
        if spec.get("mode") == "tension":
            strain = max(0.0, strain)
        out.append((spec.get("label", "?"), float(strain), float(length * units)))
    return sorted(out, key=lambda r: -abs(r[1]))


def format_strains(rows, top=8):
    worst = rows[:top]
    over = sum(1 for _l, s, _m in rows if abs(s) > 0.10)
    lines = [f"strings over 10 % strain: {over} of {len(rows)}; worst:"]
    for label, strain, length in worst:
        lines.append(f"  {strain * 100:+6.1f} %  {label}  ({length:.1f} mm)")
    return "\n".join(lines)
