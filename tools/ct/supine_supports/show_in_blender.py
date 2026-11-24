"""Put the cushions into the running Blender and add the matching poses (nothing is saved to disk).

    .venv/bin/python tools/ct/supine_supports/show_in_blender.py SUPPORTS.json FORWARD.npz SHORT_NAME [--scale 1] [--load]

Creates collection "supine supports: SHORT_NAME" (replaced if it exists) with the bed and one
block per cushion (name = place, weight carried, height; colour = firmness), and two saved poses:
  "On cushions: SHORT_NAME"  the target pose lying on the bed as the solver placed it
  "Settled: SHORT_NAME"      where the forward check says the body actually comes to rest
With --load the current pose is first saved as "Before cushions view" and the settled pose is
loaded. SHORT_NAME must keep pose names under 63 characters with the add-on's prefix.
"""

import json
import sys

import numpy as np

sys.path.insert(0, "tools/ct")
from blender_bridge import run_code  # noqa: E402

FOOT = {"back": (0.30, 0.08), "head": (0.12, 0.10), "neck": (0.10, 0.06), "leg": (0.10, 0.12), "side": (0.03, 0.10)}
COLORS = {"soft": (0.98, 0.85, 0.55), "medium": (0.96, 0.69, 0.25), "firm": (0.90, 0.49, 0.13), "very": (0.75, 0.30, 0.10), "hard": (0.45, 0.20, 0.08)}

CODE = r'''
import bpy, json
from mathutils import Matrix
data = json.loads(DATA)
coll_name = "supine supports: " + data["short"]
old = bpy.data.collections.get(coll_name)
if old:
    for o in list(old.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.collections.remove(old)
coll = bpy.data.collections.new(coll_name)
bpy.context.scene.collection.children.link(coll)

def material(name, rgb, alpha=1.0):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.diffuse_color = (*rgb, alpha)
    return m

def block(name, center, size, mat):
    me = bpy.data.meshes.new(name)
    hx, hy, hz = (s / 2 for s in size)
    cx, cy, cz = center
    v = [(cx + sx * hx, cy + sy * hy, cz + sz * hz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    me.from_pydata(v, [], f)
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    return ob

bed = data["bed_y"]
block("bed (" + data["short"] + ")", (0.0, bed + 0.01, -0.25), (0.8, 0.02, 2.2), material("support bed", (0.55, 0.6, 0.66), 0.35))
for s in data["blocks"]:
    block(s["name"], s["center"], s["size"], material("support " + s["shade"], tuple(s["rgb"])))
names = json.loads(bpy.context.scene.get("biomechanics_pose_names", "[]"))
from biomechanics_addon import ct_poses
if data["load"]:
    ct_poses.save_pose(bpy.context.scene, "Before cushions view")
    names = json.loads(bpy.context.scene.get("biomechanics_pose_names", "[]"))
for pose, mats in (("On cushions: " + data["short"], data["target"]), ("Settled: " + data["short"], data["settled"])):
    for bone, m in mats.items():
        ob = bpy.data.objects.get(bone)
        if ob is not None:
            ob[ct_poses.PREFIX + pose] = m
    if pose not in names:
        names.append(pose)
bpy.context.scene["biomechanics_pose_names"] = json.dumps(names)
if data["load"]:
    ct_poses.load_pose(bpy.context.scene, "Settled: " + data["short"])
print("ok", coll_name, len(data["blocks"]))
'''


def main(argv):
    sup_path, fw_path, short = argv[:3]
    scale = argv[argv.index("--scale") + 1] if "--scale" in argv else "1.0"
    sol = json.load(open(sup_path))
    fw = np.load(fw_path)
    names = [str(n) for n in fw["names"]]
    bed = sol["bed_y_m"]
    blocks = []
    for s in sol["supports"]:
        w, l = FOOT[s["kind"]]
        p = s["skin_point_m"]
        if s["kind"] == "side":
            dx = -np.sign(s["direction"][0])  # the bolster sits on the side it pushes from
            center = (p[0] + dx * (w / 2), p[1], p[2])
            size = (w, 0.08, l)
        else:
            h = s["height_mm"] / 1000.0
            center = (p[0], bed - h / 2, p[2])
            size = (w, h, l)
        shade = s["firmness"].split()[0]
        blocks.append({"name": f"cushion {s['label']} | {s['force_kg']:.1f} kg | {s['height_mm']:.0f} mm | {shade}",
                       "center": [float(c) for c in center], "size": [float(c) for c in size], "shade": shade, "rgb": COLORS[shade]})

    def mats(arr):
        return {n: [float(v) for v in arr[i].T.ravel()] if False else [float(v) for v in arr[i].ravel()] for i, n in enumerate(names) if np.all(np.isfinite(arr[i]))}

    data = {"short": short, "bed_y": bed, "blocks": blocks, "target": mats(fw["target"]), "settled": mats(fw[f"mats_{scale}"]), "load": "--load" in argv}
    print(run_code(CODE.replace("DATA", repr(json.dumps(data)))))


if __name__ == "__main__":
    main(sys.argv[1:])
