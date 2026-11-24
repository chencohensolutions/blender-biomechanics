"""Put the printed support pieces (mould.py output) into the running Blender, with matching poses.

    .venv/bin/python tools/ct/supine_supports/show_mould.py OUT_DIR SHORT_NAME [--scale 1]

Collection "printed supports: SHORT_NAME" (replaced if it exists) gets the bed and every STL piece
in scene coordinates; poses "Mould target: SHORT_NAME" and "Mould settled: SHORT_NAME" are added.
Nothing is saved to disk.
"""

import json
import os
import sys

import numpy as np
import trimesh

sys.path.insert(0, "tools/ct")
from blender_bridge import run_code  # noqa: E402

CODE = r'''
import bpy, json, bmesh
data = json.loads(DATA)
name = "printed supports: " + data["short"]
old = bpy.data.collections.get(name)
if old:
    for o in list(old.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.collections.remove(old)
coll = bpy.data.collections.new(name)
bpy.context.scene.collection.children.link(coll)
mat = bpy.data.materials.get("printed support") or bpy.data.materials.new("printed support")
mat.diffuse_color = (0.30, 0.62, 0.85, 1.0)
for p in data["pieces"]:
    me = bpy.data.meshes.new(p["name"])
    me.from_pydata(p["verts"], [], p["faces"])
    bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(me); bm.free()
    me.materials.append(mat)
    ob = bpy.data.objects.new(p["name"], me)
    coll.objects.link(ob)
from biomechanics_addon import ct_poses
names = json.loads(bpy.context.scene.get("biomechanics_pose_names", "[]"))
for pose, mats in (("Mould target: " + data["short"], data["target"]), ("Mould settled: " + data["short"], data["settled"])):
    for bone, m in mats.items():
        ob = bpy.data.objects.get(bone)
        if ob is not None:
            ob[ct_poses.PREFIX + pose] = m
    if pose not in names:
        names.append(pose)
bpy.context.scene["biomechanics_pose_names"] = json.dumps(names)
print("ok", name, len(data["pieces"]))
'''


def main(argv):
    out_dir, short = argv[:2]
    scale = argv[argv.index("--scale") + 1] if "--scale" in argv else "1.0"
    info = json.load(open(os.path.join(out_dir, "mould.json")))
    npz = np.load(os.path.join(out_dir, "mould.npz"))
    bed = 0.300
    pieces = []
    for p in info["pieces"]:
        mesh = trimesh.load(p["stl"])
        v = np.asarray(mesh.vertices) / 1000.0
        scene = np.stack([v[:, 0], bed - v[:, 1], v[:, 2]], axis=1)  # up from the bed -> towards -y
        pieces.append({"name": f"print {p['piece']} | {p['load_kg']:.1f} kg | {p['height_min_mm']:.0f}-{p['height_max_mm']:.0f} mm",
                       "verts": scene.round(5).tolist(), "faces": np.asarray(mesh.faces).tolist()})
    names = [str(n) for n in npz["names"]]

    def mats(arr):
        return {n: [float(x) for x in arr[i].ravel()] for i, n in enumerate(names) if np.all(np.isfinite(arr[i]))}

    data = {"short": short, "pieces": pieces, "target": mats(npz["target"]), "settled": mats(npz[f"mats_{scale}"])}
    print(run_code(CODE.replace("DATA", repr(json.dumps(data)))))


if __name__ == "__main__":
    main(sys.argv[1:])
