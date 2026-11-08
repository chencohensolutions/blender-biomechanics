#!/usr/bin/env python
"""Export Z-Anatomy muscle attachment regions and ligament meshes as points (headless Blender).

  blender -b --python tools/ct/export_atlas_attachments.py -- \
      --skeleton SkeletalSystem100.fbx --joints Joints100.fbx --out attachments.json

Z-Anatomy marks each muscle's bony attachments with small meshes named
`<Muscle>.o<n><side>` (origin) and `<Muscle>.e<n><side>` (insertion) in the skeleton
file, and models ligaments, membranes and capsules as meshes in the joints file. The
FBX only loads in Blender, so this step runs there and writes plain points that the
add-on (`ct_rig`, Import Atlas Strings) maps onto the CT scene with the per-bone atlas
fits.

Output JSON (metres, atlas frame = Blender axes after a default FBX import, the same
frame as export_atlas_meshes.py):
  {"regions": [{"muscle", "kind": "o"|"e", "index", "side": "L"|"R", "points": [[x,y,z]...]}],
   "ligaments": [{"name", "points": [[x,y,z]...]}]}
Points are the evaluated mesh vertices in world space, thinned to at most --max-points.
"""
import argparse
import json
import re
import sys

import bpy
import numpy as np

REGION = re.compile(r"^(?P<name>.+?)\.(?P<kind>[oe])(?P<index>\d*)(?P<side>[lr])$")
LIGAMENT_WORDS = ("ligament", "membrane", "capsule", "retinaculum", "disc", "meniscus", "labrum", "symphysis")
NUMERIC_SUFFIX_RE = re.compile(r"\.\d{3,}$")


def import_fbx(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=path)
    return [obj for obj in bpy.data.objects if obj not in before]


def world_points(obj, depsgraph, max_points):
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        coords = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
        mesh.vertices.foreach_get("co", coords)
        coords = coords.reshape(-1, 3)
        matrix = np.array(obj.matrix_world, dtype=np.float64)
        coords = coords @ matrix[:3, :3].T + matrix[:3, 3]
    finally:
        evaluated.to_mesh_clear()
    if len(coords) > max_points:
        coords = coords[np.linspace(0, len(coords) - 1, max_points).astype(int)]
    return np.round(coords, 6).tolist()


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--skeleton", required=True)
    parser.add_argument("--joints", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-points", type=int, default=400)
    args = parser.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    skeleton = import_fbx(args.skeleton)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    regions = []
    for obj in skeleton:
        if obj.type != "MESH" or NUMERIC_SUFFIX_RE.search(obj.name):
            continue
        match = REGION.match(obj.name)
        if not match:
            continue
        regions.append(
            {
                "muscle": match.group("name"),
                "kind": match.group("kind"),
                "index": int(match.group("index") or 0),
                "side": "L" if match.group("side") == "l" else "R",
                "points": world_points(obj, depsgraph, args.max_points),
            }
        )
    joints = import_fbx(args.joints)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    ligaments = []
    for obj in joints:
        if obj.type != "MESH" or NUMERIC_SUFFIX_RE.search(obj.name) or REGION.match(obj.name):
            continue
        lowered = obj.name.lower()
        if not any(word in lowered for word in LIGAMENT_WORDS):
            continue
        ligaments.append({"name": obj.name, "points": world_points(obj, depsgraph, args.max_points)})
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump({"regions": regions, "ligaments": ligaments}, handle)
    print(f"export_atlas_attachments: {len(regions)} regions, {len(ligaments)} ligaments -> {args.out}")


main()
