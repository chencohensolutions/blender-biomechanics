#!/usr/bin/env python
"""Place the bones the CT scan does not contain, from the fitted Z-Anatomy atlas.

  .venv/bin/python tools/ct/estimate_bones.py --fit FIT/atlas_fit.json --atlas-meshes ATLAS/meshes \
      --ct-meshes RUN/nni_fused/meshes --out biomechanics_cache/estimated_bones

`register_atlas.py` fits the atlas onto every CT bone (a global similarity, then a
per-bone ICP). The bones outside the scan's field of view get their placement from the
nearest well-fitted CT bone of the same chain, so they continue it instead of floating
at the global fit:

  legs   (femur extension below the scan cut, patella, tibia, fibula, foot)  <- femur fit
  arms   (humerus extension beyond the scan cut, radius, ulna, hand)          <- humerus fit, turned
         about the humeral head so the humerus follows the scanned fragment (the scan has the
         arms raised; the more elongated fragment gives the direction, mirrored for the other
         side; elbows straight)
  neck and head (C1-C5, skull, mandible, hyoid)                               <- C7 fit

A chain transform keeps the anchor bone's per-bone rotation (scale removed), uses the
global fit's scale, and is translated so the anchor bone's joint end lands where the
per-bone fit puts it (femoral head, humeral head, C7 centroid). Composite bones (skull,
hands, feet) are the union of their atlas parts. Real CT data is never modified: the
femur extension is the atlas femur below the lowest CT femur vertex (+ OVERLAP_MM), a
separate mesh.

Outputs in --out:
  <name>.npz      vertices (N, 3) float64 in CT world metres, faces (M, 3) int32
  estimated_bones.json   {name: {"atlas_parts", "anchor", "matrix_atlas_to_ct" (4x4, row-major),
                         "scale", "vertices", "faces"}} plus the method notes
"""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

OVERLAP_MM = 4.0
HEAD_FRACTION = 0.08  # top fraction of a long bone's vertices that forms its proximal head

HAND_WORDS = ("of hand", "metacarpal", "Capitate", "Hamate", "Lunate", "Pisiform", "Scaphoid", "Trapezium", "Trapezoid", "Triquetrum")
FOOT_WORDS = ("of foot", "metatarsal", "Calcaneus", "Cuboid", "cuneiform", "Navicular", "Talus", "Sesamoid bones of foot")
SKULL_PARTS = (
    "Frontal bone", "Occipital bone", "Parietal bone.l", "Parietal bone.r", "Temporal bone.l", "Temporal bone.r",
    "Sphenoid bone", "Ethmoid bone", "Maxilla.l", "Maxilla.r", "Zygomatic bone.l", "Zygomatic bone.r", "Nasal bone.l",
    "Nasal bone.r", "Lacrimal bone.l", "Lacrimal bone.r", "Palatine bone.l", "Palatine bone.r", "Vomer",
    "Inferior nasal concha bone.l", "Inferior nasal concha bone.r", "Anterior cells of ethmoid bone.l",
    "Anterior cells of ethmoid bone.r", "Middle cells of ethmoid bone.l", "Middle cells of ethmoid bone.r",
    "Posterior cells of ethmoid bone.l", "Posterior cells of ethmoid bone.r",
)


def side_suffix(side):
    return ".l" if side == "left" else ".r"


def estimated_parts(names):
    """{estimated bone: (atlas parts, anchor CT bone, anchor kind)}."""
    parts = {}
    for side in ("left", "right"):
        s = side_suffix(side)
        parts[f"femur_{side}_extension"] = ([f"Femur{s}"], f"femur_{side}", "head")
        parts[f"patella_{side}"] = ([f"Patella{s}"], f"femur_{side}", "head")
        parts[f"tibia_{side}"] = ([f"Tibia{s}"], f"femur_{side}", "head")
        parts[f"fibula_{side}"] = ([f"Fibula{s}"], f"femur_{side}", "head")
        parts[f"foot_{side}"] = (
            [n for n in names if n.endswith(s) and any(w in n for w in FOOT_WORDS)], f"femur_{side}", "head"
        )
        parts[f"humerus_{side}_extension"] = ([f"Humerus{s}"], f"humerus_{side}", "head")
        parts[f"radius_{side}"] = ([f"Radius{s}"], f"humerus_{side}", "head")
        parts[f"ulna_{side}"] = ([f"Ulna{s}"], f"humerus_{side}", "head")
        parts[f"hand_{side}"] = (
            [n for n in names if n.endswith(s) and any(w in n for w in HAND_WORDS) and "foot" not in n], f"humerus_{side}", "head"
        )
    # The scan cuts C6 to a fragment (4 % of the vertebra): its estimated completion rides on it.
    parts["vertebrae_C6_extension"] = (["Vertebra C6"], "vertebrae_C7", "centroid")
    parts["vertebrae_C1"] = (["Atlas (C1)"], "vertebrae_C7", "centroid")
    parts["vertebrae_C2"] = (["Axis (C2)"], "vertebrae_C7", "centroid")
    for level in (3, 4, 5):
        parts[f"vertebrae_C{level}"] = ([f"Vertebra C{level}"], "vertebrae_C7", "centroid")
    upper_teeth = [n for n in names if n.startswith("Upper ") and ("tooth" in n or "incisor" in n or "canine" in n or "premolar" in n)]
    lower_teeth = [n for n in names if n.startswith("Lower ") and ("tooth" in n or "incisor" in n or "canine" in n or "premolar" in n)]
    parts["skull"] = ([n for n in SKULL_PARTS if n in names] + upper_teeth, "vertebrae_C7", "centroid")
    parts["mandible"] = (["Mandible"] + lower_teeth, "vertebrae_C7", "centroid")
    parts["hyoid"] = (["Hyoid bone"], "vertebrae_C7", "centroid")
    return parts


ANCHOR_ATLAS = {"femur": "Femur", "humerus": "Humerus", "vertebrae": None}


def rotation_only(matrix):
    """Nearest rotation to the 3x3 part of a similarity (polar decomposition)."""
    u, _s, vt = np.linalg.svd(matrix[:3, :3])
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return r


def chain_transform(global_matrix, bone_matrix, anchor_point):
    """Per-bone rotation, global scale, translated so anchor_point lands where the per-bone fit puts it."""
    scale = np.cbrt(abs(np.linalg.det(global_matrix[:3, :3])))
    linear = scale * rotation_only(bone_matrix)
    target = bone_matrix[:3, :3] @ anchor_point + bone_matrix[:3, 3]
    matrix = np.eye(4)
    matrix[:3, :3] = linear
    matrix[:3, 3] = target - linear @ anchor_point
    return matrix, scale


def align_rotation(source, target):
    """Smallest rotation turning unit vector `source` onto `target`."""
    source = source / np.linalg.norm(source)
    target = target / np.linalg.norm(target)
    axis = np.cross(source, target)
    sine, cosine = np.linalg.norm(axis), float(source @ target)
    if sine < 1e-9:
        if cosine > 0:
            return np.eye(3)
        perpendicular = np.cross(source, [1.0, 0.0, 0.0] if abs(source[0]) < 0.9 else [0.0, 1.0, 0.0])
        axis, sine = perpendicular / np.linalg.norm(perpendicular), 0.0
        cosine = -1.0
    else:
        axis = axis / sine
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + sine * k + (1.0 - cosine) * (k @ k)


def arm_directions(ct_meshes):
    """Upper-arm direction (head -> elbow, CT frame) per side from the scanned humerus fragments.

    The scan cuts both humeri a few cm from the head with the arms raised; the more elongated
    fragment gives the direction (principal axis, pointing away from the trunk, i.e. up), and
    the other side is its mirror image across the midline (x).
    """
    best = None
    for side in ("left", "right"):
        vertices = trimesh.load(Path(ct_meshes) / f"humerus_{side}.ply", process=False).vertices
        _u, singular, vt = np.linalg.svd(vertices - vertices.mean(axis=0), full_matrices=False)
        axis = vt[0] if vt[0][2] > 0 else -vt[0]
        elongation = singular[0] / singular[1]
        if best is None or elongation > best[2]:
            best = (side, axis, elongation)
    side, axis, _elongation = best
    mirrored = axis * np.array([-1.0, 1.0, 1.0])
    return {side: axis, ("right" if side == "left" else "left"): mirrored}, side


def rotvec_matrix(rotvec):
    angle = np.linalg.norm(rotvec)
    if angle < 1e-12:
        return np.eye(3)
    axis = rotvec / angle
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)


def surface_fit(atlas_mesh, ct_vertices, starts, view, pivot, loss_mm=2.0, samples=6000, scale_range=(0.8, 1.35)):
    """Similarity placement of a partly scanned atlas bone that best matches the scanned fragment.

    Minimises, with a robust (soft L1) loss: every scanned surface point's distance to the
    atlas surface, plus the distance to the scanned surface of every atlas point that lies
    inside the scan's field of view (view = (low corner, high corner) of the scanned box). Atlas points outside the view
    are free, since the scan saw nothing there. The atlas moves rigidly about `pivot` and is
    scaled about it within scale_range (the atlas body is not this patient's size); each
    start (a 4x4 atlas -> CT matrix) is refined and the lowest cost wins.
    Returns (matrix, report) with distances in mm and the scale found.
    """
    from scipy.optimize import least_squares
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(0)
    atlas_points = trimesh.sample.sample_surface(atlas_mesh, samples, seed=1)[0]
    ct_tree = cKDTree(ct_vertices)
    ct_samples = ct_vertices[rng.choice(len(ct_vertices), min(samples, len(ct_vertices)), replace=False)]
    view_low, view_high = np.asarray(view[0], dtype=np.float64), np.asarray(view[1], dtype=np.float64)

    def place(params, start):
        rotation = rotvec_matrix(params[:3])
        scale = np.exp(params[6])
        moved = atlas_points @ start[:3, :3].T + start[:3, 3]
        return scale * (moved - pivot) @ rotation.T + pivot + params[3:6]

    def in_view(points):
        return np.all((points > view_low + 0.001) & (points < view_high - 0.001), axis=1)

    def residuals(params, start):
        moved = place(params, start)
        to_atlas = cKDTree(moved).query(ct_samples)[0]
        to_ct = ct_tree.query(moved)[0] * in_view(moved)  # fixed length: points outside the view count zero
        return np.concatenate((to_atlas, to_ct)) * 1000.0  # mm

    bounds = ([-np.inf] * 6 + [np.log(scale_range[0])], [np.inf] * 6 + [np.log(scale_range[1])])
    best = None
    for start in starts:
        result = least_squares(residuals, np.zeros(7), args=(start,), loss="soft_l1", f_scale=loss_mm,
                               x_scale=[0.2, 0.2, 0.2, 0.01, 0.01, 0.01, 0.05], bounds=bounds)
        if best is None or result.cost < best[0].cost:
            best = (result, start)
    result, start = best
    rotation = rotvec_matrix(result.x[:3])
    scale = float(np.exp(result.x[6]))
    adjust = np.eye(4)
    adjust[:3, :3] = scale * rotation
    adjust[:3, 3] = pivot - scale * rotation @ pivot + result.x[3:6]
    moved = place(result.x, start)
    to_atlas = cKDTree(moved).query(ct_samples)[0] * 1000.0
    inside = moved[in_view(moved)]
    to_ct = ct_tree.query(inside)[0] * 1000.0 if len(inside) else np.zeros(1)
    report = {
        "scan_to_atlas_mean_mm": float(to_atlas.mean()),
        "scan_to_atlas_p95_mm": float(np.percentile(to_atlas, 95)),
        "atlas_in_view_to_scan_mean_mm": float(to_ct.mean()),
        "atlas_in_view_to_scan_p95_mm": float(np.percentile(to_ct, 95)),
        "scale": scale,
        "starts": len(starts),
    }
    return adjust @ start, report


def boundary_plane(ct_vertices, view, tolerance=0.0015):
    """(axis, plane coordinate, outward sign) of the scan-box face the fragment is cut by the most."""
    low, high = np.asarray(view[0]), np.asarray(view[1])
    best = None
    for axis in range(3):
        for value, outward in ((low[axis], -1.0), (high[axis], 1.0)):
            count = int(np.sum(np.abs(ct_vertices[:, axis] - value) < tolerance))
            if best is None or count > best[0]:
                best = (count, axis, float(value), outward)
    return best[1], best[2], best[3]


def blend_seam(mesh, ct_vertices, axis, plane, outward, band_mm=3.0, falloff_mm=45.0):
    """Bend the atlas extension near the scan boundary so its cut ring lies on the scanned cut ring.

    Atlas vertices within band_mm of the boundary plane get the vector (within the plane) to
    the nearest scanned vertex on the plane; every extension vertex takes the displacement of
    the nearest band vertex (nearest in the plane's directions), faded smoothly to zero
    falloff_mm away from the plane, so the shaft keeps its atlas shape and meets the scanned
    cross-section.
    """
    from scipy.spatial import cKDTree

    in_plane = [index for index in range(3) if index != axis]
    vertices = np.array(mesh.vertices, dtype=np.float64)
    distance = (vertices[:, axis] - plane) * outward  # >= 0 outside the view
    ring = ct_vertices[np.abs(ct_vertices[:, axis] - plane) < 0.004]
    band = np.flatnonzero(distance < band_mm / 1000.0)
    if len(ring) < 10 or len(band) < 5:
        return mesh, 0.0
    target = ring[cKDTree(ring[:, in_plane]).query(vertices[band][:, in_plane])[1]]
    displacement = target - vertices[band]
    displacement[:, axis] = 0.0  # move within the plane: match the cross-section, keep the cut
    nearest = cKDTree(vertices[band][:, in_plane]).query(vertices[:, in_plane])[1]
    weight = np.clip(1.0 - distance / (falloff_mm / 1000.0), 0.0, 1.0)
    weight = weight * weight * (3.0 - 2.0 * weight)
    vertices += displacement[nearest] * weight[:, None]
    blended = trimesh.Trimesh(vertices, mesh.faces, process=False)
    return blended, float(np.linalg.norm(displacement, axis=1).mean() * 1000.0)


def load_atlas(atlas_dir, index, name):
    return trimesh.load(atlas_dir / index[name], process=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--atlas-meshes", required=True)
    parser.add_argument("--ct-meshes", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--legs", choices=("surface", "fit"), default="surface",
                        help="surface: fit the atlas femur (with scale) to the scanned femur before placing the leg (default)")
    parser.add_argument("--arms", choices=("surface", "raised", "fit"), default="surface",
                        help="surface: raised, then the atlas humerus fitted to the scanned fragment by robust least squares "
                        "(default); raised: orient the arms along the scanned humerus fragments (the scan has the arms up); "
                        "fit: keep the humerus per-bone fit orientation")
    args = parser.parse_args()
    fit = json.loads(Path(args.fit).read_text())
    atlas_dir = Path(args.atlas_meshes)
    index = json.loads((atlas_dir / "index.json").read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    global_matrix = np.array(fit["matrix_atlas_to_ct"])

    anchors = {}

    def anchor(ct_bone, kind):
        key = (ct_bone, kind)
        if key in anchors:
            return anchors[key]
        bone = fit["bones"][ct_bone]
        bone_matrix = np.array(bone["matrix_atlas_to_ct"])
        atlas_name = bone["atlas"][0]
        vertices = load_atlas(atlas_dir, index, atlas_name).vertices
        if kind == "head":
            cut = np.quantile(vertices[:, 2], 1.0 - HEAD_FRACTION)
            point = vertices[vertices[:, 2] >= cut].mean(axis=0)
        else:
            point = vertices.mean(axis=0)
        anchors[key] = chain_transform(global_matrix, bone_matrix, point) + (bone.get("mode"), bone.get("atlas_coverage"))
        return anchors[key]

    arm_frames = {}
    directions, measured_side = arm_directions(args.ct_meshes) if args.arms in ("raised", "surface") else ({}, None)

    def raised_arm(humerus, matrix):
        """Turn the arm chain about the humeral head so the humerus follows the scanned direction."""
        vertices = load_atlas(atlas_dir, index, fit["bones"][humerus]["atlas"][0]).vertices
        top = np.quantile(vertices[:, 2], 1.0 - HEAD_FRACTION)
        bottom = np.quantile(vertices[:, 2], HEAD_FRACTION)
        head = vertices[vertices[:, 2] >= top].mean(axis=0)
        elbow = vertices[vertices[:, 2] <= bottom].mean(axis=0)
        head_ct = matrix[:3, :3] @ head + matrix[:3, 3]
        elbow_ct = matrix[:3, :3] @ elbow + matrix[:3, 3]
        side = humerus.split("_")[1]
        rotation = align_rotation(elbow_ct - head_ct, directions[side])
        turned = np.eye(4)
        turned[:3, :3] = rotation
        turned[:3, 3] = head_ct - rotation @ head_ct
        arm_frames[humerus] = (head_ct, directions[side] / np.linalg.norm(directions[side]))
        return turned @ matrix

    surface_fits = {}
    scan_top = max(trimesh.load(path, process=False).vertices[:, 2].max() for path in Path(args.ct_meshes).glob("*.ply"))

    scanned_meshes = [trimesh.load(path, process=False).vertices for path in Path(args.ct_meshes).glob("*.ply")]
    view = (np.min([v.min(axis=0) for v in scanned_meshes], axis=0), np.max([v.max(axis=0) for v in scanned_meshes], axis=0))
    print(f"scanned box (mm): {np.round(view[0] * 1000)} .. {np.round(view[1] * 1000)}")

    def surface_partial(bone, matrix, pivot, direction, tilts_deg=(15,), rolls_deg=(0, 90, 180, 270)):
        """Fit the atlas bone (similarity) to its scanned fragment; cached per bone."""
        if bone in surface_fits:
            return surface_fits[bone][0]
        atlas_mesh = load_atlas(atlas_dir, index, fit["bones"][bone]["atlas"][0])
        ct_vertices = trimesh.load(Path(args.ct_meshes) / f"{bone}.ply", process=False).vertices
        perpendicular = np.cross(direction, [1.0, 0.0, 0.0])
        perpendicular /= np.linalg.norm(perpendicular)
        other = np.cross(direction, perpendicular)
        starts = []
        tilts = [(perpendicular, 0.0)] + [(axis, sign * np.radians(angle)) for angle in tilts_deg for axis in (perpendicular, other) for sign in (-1, 1)]
        for tilt_axis, tilt in tilts:
            for roll in np.radians(list(rolls_deg)):
                turn = rotvec_matrix(tilt_axis * tilt) @ rotvec_matrix(direction * roll)
                start = np.eye(4)
                start[:3, :3] = turn
                start[:3, 3] = pivot - turn @ pivot
                starts.append(start @ matrix)
        refined, report = surface_fit(atlas_mesh, ct_vertices, starts, view, pivot)
        surface_fits[bone] = (refined, report)
        print(f"{bone}: scan -> atlas {report['scan_to_atlas_mean_mm']:.2f} / {report['scan_to_atlas_p95_mm']:.2f} mm, "
              f"atlas in view -> scan {report['atlas_in_view_to_scan_mean_mm']:.2f} / {report['atlas_in_view_to_scan_p95_mm']:.2f} mm "
              f"(mean / p95), scale {report['scale']:.3f} vs atlas fit, {report['starts']} starts")
        return refined

    def surface_arm(humerus, matrix):
        head, direction = arm_frames[humerus]
        # the fragment says little about the arm's direction, so search widely around it
        return surface_partial(humerus, matrix, head, direction, tilts_deg=(20, 40, 65), rolls_deg=(0, 120, 240))

    def surface_leg(femur, matrix):
        vertices = load_atlas(atlas_dir, index, fit["bones"][femur]["atlas"][0]).vertices
        head = vertices[vertices[:, 2] >= np.quantile(vertices[:, 2], 1.0 - HEAD_FRACTION)].mean(axis=0)
        knee = vertices[vertices[:, 2] <= np.quantile(vertices[:, 2], HEAD_FRACTION)].mean(axis=0)
        head_ct = matrix[:3, :3] @ head + matrix[:3, 3]
        knee_ct = matrix[:3, :3] @ knee + matrix[:3, 3]
        direction = (knee_ct - head_ct) / np.linalg.norm(knee_ct - head_ct)
        return surface_partial(femur, matrix, head_ct, direction)

    summary = {
        "about": "Bones outside the CT field of view, placed from the Z-Anatomy atlas (CC BY-SA 4.0). "
        "Each chain keeps its anchor CT bone's per-bone rotation, the global scale, and the anchor's joint end.",
        "fit": str(args.fit),
        "bones": {},
    }
    for name, (parts, anchor_bone, kind) in estimated_parts(list(index)).items():
        parts = [part for part in parts if part in index]
        if not parts or anchor_bone not in fit["bones"]:
            print(f"skip {name}: parts {len(parts)}, anchor {anchor_bone}")
            continue
        matrix, scale, mode, coverage = anchor(anchor_bone, kind)
        if anchor_bone.startswith("femur_") and args.legs == "surface":
            matrix = surface_leg(anchor_bone, matrix)
        if anchor_bone.startswith("humerus_") and args.arms in ("raised", "surface"):
            matrix = raised_arm(anchor_bone, matrix)
            if args.arms == "surface":
                matrix = surface_arm(anchor_bone, matrix)
        meshes = [load_atlas(atlas_dir, index, part) for part in parts]
        mesh = trimesh.util.concatenate(meshes)
        mesh.apply_transform(matrix)
        if name.endswith("_extension") and not name.startswith("vertebrae_"):
            scanned = trimesh.load(Path(args.ct_meshes) / f"{anchor_bone}.ply", process=False)
            if anchor_bone in surface_fits:
                # Clean planar cut at the scan boundary (top for raised arms, bottom for legs),
                # then bend the shaft so its ring meets the scanned cut ring.
                # The scan cuts the bone at one face of its box (the femurs at the bottom, the
                # raised arms at the sides): cut the atlas there and keep the outside part.
                axis, plane, outward = boundary_plane(scanned.vertices, view)
                normal = np.zeros(3)
                normal[axis] = outward
                origin = np.zeros(3)
                origin[axis] = plane
                vertices_cut, faces_cut = trimesh.intersections.slice_faces_plane(mesh.vertices, mesh.faces, plane_normal=normal, plane_origin=origin)[:2]
                mesh = trimesh.Trimesh(vertices_cut, faces_cut, process=False)
                mesh.remove_unreferenced_vertices()
                mesh, seam_mm = blend_seam(mesh, scanned.vertices, axis, plane, outward)
                surface_fits[anchor_bone][1]["seam_shift_mm"] = seam_mm
                surface_fits[anchor_bone][1]["cut"] = {"axis": "xyz"[axis], "plane_mm": round(plane * 1000.0, 1), "outward": outward}
            elif anchor_bone in arm_frames:
                # raised arm: keep the atlas humerus beyond the far end of the scanned fragment
                head, direction = arm_frames[anchor_bone]
                cut = (scanned.vertices - head) @ direction
                keep = (mesh.vertices - head) @ direction > cut.max() - OVERLAP_MM / 1000.0
                mesh = trimesh.Trimesh(mesh.vertices, mesh.faces[keep[mesh.faces].all(axis=1)], process=False)
                mesh.remove_unreferenced_vertices()
            else:
                cut = scanned.vertices[:, 2].min() + OVERLAP_MM / 1000.0
                keep = mesh.vertices[:, 2] < cut
                mesh = trimesh.Trimesh(mesh.vertices, mesh.faces[keep[mesh.faces].all(axis=1)], process=False)
                mesh.remove_unreferenced_vertices()
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int32)
        np.savez_compressed(out / f"{name}.npz", vertices=vertices, faces=faces)
        summary["bones"][name] = {
            "atlas_parts": parts,
            "anchor": anchor_bone,
            "anchor_point": kind,
            "anchor_fit_mode": mode,
            "anchor_coverage": coverage,
            "matrix_atlas_to_ct": matrix.tolist(),
            "scale": scale,
            "vertices": int(len(vertices)),
            "faces": int(len(faces)),
        }
        print(f"{name:26s} {len(parts):3d} parts  {len(vertices):7d} verts  anchor {anchor_bone} ({mode}, coverage {coverage:.2f})")
    if surface_fits:
        summary["arm_surface_fits"] = {bone: report for bone, (_matrix, report) in surface_fits.items()}
    if directions:
        summary["arm_directions"] = {side: np.round(direction, 4).tolist() for side, direction in directions.items()}
        summary["arm_direction_measured_on"] = measured_side
    (out / "estimated_bones.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
