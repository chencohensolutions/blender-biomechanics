#!/usr/bin/env python
"""Place the bones the CT scan does not contain, from the fitted Z-Anatomy atlas.

  .venv/bin/python tools/ct/estimate_bones.py --fit FIT/atlas_fit.json --atlas-meshes ATLAS/meshes \
      --ct-meshes RUN/nni_fused/meshes --out biomechanics_cache/estimated_bones

`register_atlas.py` fits the atlas onto every CT bone (a global similarity, then a
per-bone ICP). The bones outside the scan's field of view get their placement from the
nearest well-fitted CT bone of the same chain, so they continue it instead of floating
at the global fit:

  legs   (femur extension below the scan cut, patella, tibia, fibula, foot)  <- femur fit
  arms   (humerus extension below the scan cut, radius, ulna, hand)           <- humerus fit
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


def load_atlas(atlas_dir, index, name):
    return trimesh.load(atlas_dir / index[name], process=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--atlas-meshes", required=True)
    parser.add_argument("--ct-meshes", required=True)
    parser.add_argument("--out", required=True)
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
        meshes = [load_atlas(atlas_dir, index, part) for part in parts]
        mesh = trimesh.util.concatenate(meshes)
        mesh.apply_transform(matrix)
        if name.endswith("_extension") and not name.startswith("vertebrae_"):
            scanned = trimesh.load(Path(args.ct_meshes) / f"{anchor_bone}.ply", process=False)
            cut = scanned.vertices[:, 2].min() + OVERLAP_MM / 1000.0
            keep = mesh.vertices[:, 2] < cut
            faces = mesh.faces[keep[mesh.faces].all(axis=1)]
            mesh = trimesh.Trimesh(mesh.vertices, faces, process=False)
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
    (out / "estimated_bones.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
