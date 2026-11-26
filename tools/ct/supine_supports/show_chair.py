"""Put the chair back support into the running Blender, upright, with the sitting poses.

    .venv/bin/python tools/ct/supine_supports/show_chair.py OUT_DIR SHORT_NAME [--scale 1.0]

Collection "chair support: SHORT_NAME" (replaced if it exists): the backrest surface (height colours
from its board), a seat plate and a floor plate. Poses "Sitting target: SHORT_NAME" and
"Sitting settled: SHORT_NAME". Everything is turned so the scene's Z is up and the trunk leans back
by the recline angle. Nothing is saved to disk.
"""

import json
import os
import sys

import matplotlib
import numpy as np

sys.path.insert(0, "tools/ct")
from blender_bridge import run_code  # noqa: E402

CODE = r'''
import bpy, json, numpy as np, struct
data = json.loads(open(PATH).read())
short = data["short"]
R = np.array(data["R"])
name = "chair support: " + short
old = bpy.data.collections.get(name)
if old:
    for o in list(old.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.collections.remove(old)
coll = bpy.data.collections.new(name)
bpy.context.scene.collection.children.link(coll)
raw = open(data["stl"], "rb").read()
n = struct.unpack("<I", raw[80:84])[0]
tri = np.frombuffer(raw, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)["v"].reshape(-1, 3)
verts, inv = np.unique(np.round(tri, 3), axis=0, return_inverse=True)
h = verts[:, 1].copy()
body = np.stack([verts[:, 0] / 1000, data["board_y"] - verts[:, 1] / 1000, verts[:, 2] / 1000], axis=1)
world = body @ R.T
me = bpy.data.meshes.new(name)
me.from_pydata(world.tolist(), [], inv.reshape(-1, 3)[:, ::-1].tolist())
me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
lut = np.array(data["lut"])
top = h > 1.0
idx = np.clip(((h - h[top].min()) / (h.max() - h[top].min()) * (len(lut) - 1)).round().astype(int), 0, len(lut) - 1)
col = np.concatenate([lut[idx], np.ones((len(idx), 1))], axis=1)
col[~top] = (0.08, 0.08, 0.10, 1.0)
attr = me.color_attributes.new("Height", "FLOAT_COLOR", "POINT")
attr.data.foreach_set("color", col.ravel())
mat = bpy.data.materials.get("support height") or bpy.data.materials.new("support height")
me.materials.append(mat)
ob = bpy.data.objects.new("chair backrest (" + short + ")", me)
coll.objects.link(ob)
plate = bpy.data.materials.get("chair plate") or bpy.data.materials.new("chair plate")
plate.diffuse_color = (0.45, 0.33, 0.2, 1.0)
for pname, corners in data["plates"].items():
    pm = bpy.data.meshes.new(pname)
    pm.from_pydata(corners, [], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])
    pm.materials.append(plate)
    coll.objects.link(bpy.data.objects.new(pname + " (" + short + ")", pm))
from biomechanics_addon import ct_poses
names = json.loads(bpy.context.scene.get("biomechanics_pose_names", "[]"))
for pose, mats in (("Sitting target: " + short, data["target"]), ("Sitting settled: " + short, data["settled"])):
    for bone, m in mats.items():
        o = bpy.data.objects.get(bone)
        if o is not None:
            o[ct_poses.PREFIX + pose] = m
    if pose not in names:
        names.append(pose)
bpy.context.scene["biomechanics_pose_names"] = json.dumps(names)
print("ok", len(verts))
'''


def box(center, ex, ey, ez, sx, sy, sz):
    return [(center + a * ex * sx / 2 + b * ey * sy / 2 + c * ez * sz / 2).tolist() for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]


def main(argv):
    out_dir, short = argv[:2]
    scale = argv[argv.index("--scale") + 1] if "--scale" in argv else "1.0"
    info = json.load(open(os.path.join(out_dir, "chair.json")))
    d = np.load(os.path.join(out_dir, "mould.npz"))
    a = np.radians(info["recline_deg"])
    c, s = np.cos(-a), np.sin(-a)
    R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])  # body axes -> upright scene (Z up, leaning back to +Y)
    R4 = np.eye(4)
    R4[:3, :3] = R
    names = [str(n) for n in d["names"]]

    def mats(arr):
        return {n: [float(x) for x in (R4 @ arr[i]).ravel()] for i, n in enumerate(names) if np.all(np.isfinite(arr[i]))}

    up, sn = np.array(info["up"]), np.array(info["seat_normal"])
    x = np.array([1.0, 0, 0])
    sdir = np.cross(x, sn)
    sp = np.array(info["seat_point"]) - sn * 0.02 + sdir * 0.05
    fp = np.array(info["floor_point"]) - up * 0.01
    fdir = np.cross(x, up)
    plates = {"seat": [list(R @ np.array(p)) for p in box(sp, x, sdir, sn, 0.46, 0.46, 0.04)],
              "floor": [list(R @ np.array(p)) for p in box(fp + fdir * 0.2, x, fdir, up, 0.6, 1.0, 0.02)]}
    lut = (matplotlib.colormaps["viridis"](np.linspace(0, 1, 256))[:, :3] ** 2.2).tolist()
    data = {"short": short, "R": R.tolist(), "board_y": info["board_y_m"], "stl": os.path.abspath(os.path.join(out_dir, "stl", "continuous.stl")),
            "lut": lut, "plates": plates, "target": mats(d["target"]), "settled": mats(d[f"mats_{scale}"])}
    path = os.path.abspath(os.path.join(out_dir, "chair_blender.json"))
    json.dump(data, open(path, "w"))
    print(run_code(CODE.replace("PATH", repr(path))))


if __name__ == "__main__":
    main(sys.argv[1:])
