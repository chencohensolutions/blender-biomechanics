"""Put the continuous support surface (continuous_surface.py) into the running Blender.

    .venv/bin/python tools/ct/supine_supports/show_continuous.py OUT_DIR SHORT_NAME

Collection "continuous support: SHORT_NAME" (replaced if it exists) gets one smooth-shaded object;
the separate-piece collection "printed supports: SHORT_NAME" is hidden. Nothing is saved to disk.
Blender reads the STL itself (the mesh is too big to send through the socket as text).
"""

import os
import sys

sys.path.insert(0, "tools/ct")
from blender_bridge import run_code  # noqa: E402

CODE = r'''
import bpy, numpy as np, struct
path, short, bed = PATH, SHORT, 0.300
name = "continuous support: " + short
old = bpy.data.collections.get(name)
if old:
    for o in list(old.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.collections.remove(old)
coll = bpy.data.collections.new(name)
bpy.context.scene.collection.children.link(coll)
raw = open(path, "rb").read()
n = struct.unpack("<I", raw[80:84])[0]
tri = np.frombuffer(raw, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)["v"].reshape(-1, 3)
verts, inv = np.unique(np.round(tri, 3), axis=0, return_inverse=True)
scene = np.stack([verts[:, 0] / 1000, bed - verts[:, 1] / 1000, verts[:, 2] / 1000], axis=1)
faces = inv.reshape(-1, 3)[:, ::-1]  # the up -> -y flip mirrors the mesh, so reverse the winding
me = bpy.data.meshes.new(name)
me.from_pydata(scene.tolist(), [], faces.tolist())
me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
mat = bpy.data.materials.get("printed support") or bpy.data.materials.new("printed support")
mat.diffuse_color = (0.30, 0.62, 0.85, 1.0)
me.materials.append(mat)
ob = bpy.data.objects.new("continuous support (" + short + ")", me)
coll.objects.link(ob)
ob["support_bed_y"] = bed  # ct_support_hover reads heights against this
lc = bpy.context.view_layer.layer_collection.children.get("printed supports: " + short)
if lc:
    lc.hide_viewport = True
print("ok", len(verts), len(faces))
'''


def main(argv):
    out_dir, short = argv[:2]
    path = os.path.abspath(os.path.join(out_dir, "continuous.stl") if os.path.exists(os.path.join(out_dir, "continuous.stl")) else os.path.join(out_dir, "stl", "continuous.stl"))
    print(run_code(CODE.replace("PATH", repr(path)).replace("SHORT", repr(short))))


if __name__ == "__main__":
    main(sys.argv[1:])
