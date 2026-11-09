#!/usr/bin/env python
"""Map Z-Anatomy muscle attachments and ligaments onto the CT scene's bones (CT world frame).

  .venv/bin/python tools/ct/map_atlas_strings.py --attachments biomechanics_cache/atlas_attachments.json \
      --fit FIT/atlas_fit.json --estimated biomechanics_cache/estimated_bones/estimated_bones.json \
      --atlas-meshes ATLAS/meshes --out biomechanics_cache/atlas_strings_ct.json

Every attachment region (export_atlas_attachments.py) and every ligament end is assigned
to the atlas bone nearest to it in the atlas frame, and that bone tells which scene bone
it belongs to and which transform carries it into the CT frame: the per-bone fit for a
scanned bone, the chain transform for an estimated one (estimate_bones.py). The add-on
then snaps the points onto the bone surfaces and draws the strings (Build Strings).

Selection
- Muscles: every atlas muscle with an end on an estimated bone or on the sacrum, hips,
  femurs, clavicles, scapulae, or humeri, except those already derived from the CT muscle
  meshes (CT_DERIVED). Origins and insertions are paired as atlas_import.pair_regions does
  (index-matched, fanned from a single end, else nearest).
- Ligaments: the two ends of each ligament mesh along its longest axis (mean of the
  outer 10 % on each side), kept when they land on two different scene bones and at least
  one end is outside the spine, ribs, and sternum (those come from ligament_atlas.py).

Output: {"muscles": [{"muscle", "side", "group", "origin": {...}, "insertion": {...}}],
"ligaments": [{"name", "side", "ends": [{...}, {...}]}]}, each end {"bone", "point" (CT
metres), "atlas_bone", "atlas_distance_mm"}.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

CT_DERIVED = (
    "gluteus maximus", "gluteus medius", "gluteus minimus", "iliacus", "iliopsoas", "psoas", "pectoralis major",
    "sternocostal head of pectoralis", "abdominal part of pectoralis", "rectus abdominis", "serratus anterior",
    "latissimus", "trapezius", "external abdominal oblique", "internal abdominal oblique", "erector spinae",
    "iliocostalis", "longissimus", "spinalis", "multifidus", "rotatores", "semispinalis", "quadratus lumborum",
    "sternocleidomastoid", "levator scapulae", "scalenus",
)
NEW_REGION = (
    "sacrum", "hip_left", "hip_right", "femur_left", "femur_right", "clavicula_left", "clavicula_right",
    "scapula_left", "scapula_right", "humerus_left", "humerus_right",
)
# Ligaments the add-on already builds from ligament_atlas.py (spine, ribs, pelvis, hip).
COVERED_LIGAMENTS = (
    "longitudinal", "supraspinous", "interspinous", "ligamenta flava", "intertransverse", "nuchal", "intervertebral disc",
    "costotransverse", "radiate ligament of head of rib", "intra-articular ligament of head of rib", "iliolumbar",
    "intercostal membrane", "sacro-iliac", "sacrotuberous", "sacrospinous", "iliofemoral", "pubofemoral",
    "ischiofemoral", "head of femur", "pubic", "interpubic",
)
# Muscles whose parts carry one end and the whole muscle the other.
ALIASES = {
    "rectus femoris": "quadriceps femoris", "vastus lateralis": "quadriceps femoris", "vastus medialis": "quadriceps femoris",
    "vastus intermedius": "quadriceps femoris", "lateral head of gastrocnemius": "triceps surae",
    "medial head of gastrocnemius": "triceps surae", "soleus": "triceps surae",
}
AXIAL = re.compile(r"^(vertebrae_[CTL]\d+|rib_(left|right)_\d+|sternum)$")
MIRROR_TRY_MM = 8.0
SIDE_SUFFIX = re.compile(r"\.(l|r)$")


def core_name(name):
    """'Long head of biceps brachii' and 'Biceps brachii muscle' -> 'biceps brachii'."""
    core = re.sub(r"\(.*?\)", "", name.lower()).replace(" muscle", "").strip()
    core = ALIASES.get(core, core)
    core = re.sub(r"^(\w+ ){1,2}(head|part|belly) of ", "", core)
    core = re.sub(r"^(\w+ )?(head|part|belly) of ", "", core)
    return ALIASES.get(core, core).strip()


def snake(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--attachments", required=True)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--estimated", required=True)
    parser.add_argument("--atlas-meshes", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    attachments = json.loads(Path(args.attachments).read_text())
    fit = json.loads(Path(args.fit).read_text())
    estimated = json.loads(Path(args.estimated).read_text())["bones"]
    atlas_dir = Path(args.atlas_meshes)
    index = json.loads((atlas_dir / "index.json").read_text())

    # atlas part -> (scene bone, atlas -> CT matrix)
    owner = {}
    for ct_bone, bone in fit["bones"].items():
        for part in bone["atlas"]:
            owner[part] = (ct_bone, np.array(bone["matrix_atlas_to_ct"]))
    for name, bone in estimated.items():
        for part in bone["atlas_parts"]:
            if name.endswith("_extension") and part in owner:
                continue  # the scanned bone keeps the part; the extension is welded to it
            owner[part] = (name, np.array(bone["matrix_atlas_to_ct"]))
    points, labels = [], []
    for part, (scene_bone, _matrix) in owner.items():
        if part not in index:
            continue
        vertices = trimesh.load(atlas_dir / index[part], process=False).vertices
        points.append(vertices)
        labels.extend([part] * len(vertices))
    all_points = np.concatenate(points)
    labels = np.array(labels)
    part_side = np.array(["L" if label.endswith(".l") else ("R" if label.endswith(".r") else "M") for label in labels])
    # A left muscle's region may only land on left or midline bones (and the reverse): with the
    # arms raised, a left region near the head was otherwise matched to a right bone.
    trees = {}
    for side in ("L", "R", "M"):
        mask = np.ones(len(labels), dtype=bool) if side == "M" else (part_side == side) | (part_side == "M")
        trees[side] = (cKDTree(all_points[mask]), labels[mask])
    estimated_names = set(estimated)
    extension_of = {name: name[: -len("_extension")] for name in estimated if name.endswith("_extension")}

    def place(atlas_points, side="M"):
        """Scene bone and CT point of an atlas point set, by the nearest atlas bone of that side.

        A few Z-Anatomy regions carry the wrong side suffix (the left biceps short head sits on the
        right coracoid): when a sided region is far from every bone of its side, its mirror image
        across the atlas midline (x -> -x) is tried and the closer placement kept.
        """
        placed = place_once(atlas_points, side)
        if side != "M" and placed["atlas_distance_mm"] > MIRROR_TRY_MM:
            mirrored = np.asarray(atlas_points, dtype=np.float64) * np.array([-1.0, 1.0, 1.0])
            alternative = place_once(mirrored, side)
            if alternative["atlas_distance_mm"] < placed["atlas_distance_mm"]:
                alternative["mirrored"] = True
                return alternative
        return placed

    def place_once(atlas_points, side="M"):
        atlas_points = np.asarray(atlas_points, dtype=np.float64)
        center = atlas_points.mean(axis=0)
        tree, side_labels = trees.get(side, trees["M"])
        distances, nearest = tree.query(atlas_points, k=1)
        parts, counts = np.unique(side_labels[nearest], return_counts=True)
        part = parts[int(np.argmax(counts))]
        scene_bone, matrix = owner[part]
        point = matrix[:3, :3] @ center + matrix[:3, 3]
        # a point on a scanned bone's estimated extension rides on the extension body
        return {
            "bone": scene_bone,
            "point": point.tolist(),
            "atlas_bone": str(part),
            "atlas_distance_mm": round(float(np.median(distances)) * 1000.0, 1),
        }

    def interesting(bones):
        return any(bone in estimated_names or bone in NEW_REGION or bone in extension_of for bone in bones)

    regions = {}
    for region in attachments["regions"]:
        # Parts and heads join their muscle, so an origin on a head meets the shared insertion.
        regions.setdefault((core_name(region["muscle"]), region["side"]), {"o": [], "e": []})[region["kind"]].append(region)
    tendon_ligaments = []
    muscles, skipped = [], {"ct_derived": 0, "not_new_region": 0, "one_end": 0, "same_bone": 0}
    for (muscle, side), ends in sorted(regions.items()):
        lowered = muscle.lower()
        if any(word in lowered for word in CT_DERIVED):
            skipped["ct_derived"] += 1
            continue
        origins = sorted(ends["o"], key=lambda region: region["index"])
        insertions = sorted(ends["e"], key=lambda region: region["index"])
        if not origins or not insertions:
            skipped["one_end"] += 1
            continue
        if len(origins) == len(insertions):
            pairs = list(zip(origins, insertions))
        elif len(origins) == 1:
            pairs = [(origins[0], insertion) for insertion in insertions]
        elif len(insertions) == 1:
            pairs = [(origin, insertions[0]) for origin in origins]
        else:
            centers = [np.mean(region["points"], axis=0) for region in insertions]
            pairs = [(origin, insertions[int(np.argmin([np.linalg.norm(np.mean(origin["points"], axis=0) - c) for c in centers]))]) for origin in origins]
        placed = [(place(origin["points"], side), place(insertion["points"], side), origin, insertion) for origin, insertion in pairs]
        if not interesting([end["bone"] for o, i, _a, _b in placed for end in (o, i)]):
            skipped["not_new_region"] += 1
            continue
        group = f"{snake(muscle)}_{'left' if side == 'L' else 'right'}"
        for origin_end, insertion_end, origin, insertion in placed:
            if origin_end["bone"] == insertion_end["bone"]:
                skipped["same_bone"] += 1
                continue
            if "ligament" in muscle or "tendon" in muscle:
                # e.g. the patellar ligament carries attachment regions like a muscle; it is passive
                tendon_ligaments.append({"name": f"{muscle} ({side})", "side": side, "ends": [origin_end, insertion_end]})
                continue
            muscles.append(
                {
                    "muscle": muscle,
                    "side": side,
                    "group": group,
                    "origin": {**origin_end, "region": f"o{origin['index']}"},
                    "insertion": {**insertion_end, "region": f"e{insertion['index']}"},
                }
            )

    ligaments, ligament_skipped = [], {"same_bone": 0, "axial_only": 0}
    ligament_skipped["covered"] = 0
    for ligament in attachments["ligaments"]:
        if any(word in ligament["name"].lower() for word in COVERED_LIGAMENTS):
            ligament_skipped["covered"] += 1
            continue
        points = np.asarray(ligament["points"], dtype=np.float64)
        if len(points) < 6:
            continue
        center = points.mean(axis=0)
        _u, _s, vt = np.linalg.svd(points - center, full_matrices=False)
        along = (points - center) @ vt[0]
        low, high = np.quantile(along, [0.1, 0.9])
        name_side = SIDE_SUFFIX.search(ligament["name"])
        ligament_side = name_side.group(1).upper() if name_side else "M"
        ends = [place(points[along <= low], ligament_side), place(points[along >= high], ligament_side)]
        if ends[0]["bone"] == ends[1]["bone"]:
            ligament_skipped["same_bone"] += 1
            continue
        if all(AXIAL.match(end["bone"]) for end in ends):
            ligament_skipped["axial_only"] += 1
            continue
        match = SIDE_SUFFIX.search(ligament["name"])
        ligaments.append({"name": ligament["name"], "side": (match.group(1).upper() if match else "M"), "ends": ends})

    ligaments.extend(tendon_ligaments)
    # Every attachment region carried into the CT frame, including the muscles derived from CT
    # meshes: their tendon ends are not in the scan, and the add-on takes those ends from here.
    regions_ct = []
    for region in attachments["regions"]:
        placed_region = place(region["points"], region["side"])
        regions_ct.append({
            "muscle": region["muscle"],
            "core": core_name(region["muscle"]),
            "kind": region["kind"],
            "index": region["index"],
            "side": region["side"],
            **placed_region,
        })
    out = {
        "regions": regions_ct,
        "about": "Z-Anatomy (CC BY-SA 4.0) muscle attachments and ligaments carried into the CT frame by the bone each lands on.",
        "muscles": muscles,
        "ligaments": ligaments,
        "skipped": {"muscles": skipped, "ligaments": ligament_skipped},
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    groups = sorted({entry["group"] for entry in muscles})
    print(f"{len(muscles)} muscle strings in {len(groups)} groups, {len(ligaments)} ligaments; skipped {skipped} {ligament_skipped}")


if __name__ == "__main__":
    main()
