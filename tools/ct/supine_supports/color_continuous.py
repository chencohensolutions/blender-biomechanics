"""Height colours and contour lines on the continuous support in Blender.

    .venv/bin/python tools/ct/supine_supports/color_continuous.py OUT_DIR SHORT_NAME [--step-mm 10]

Adds a "Height" colour attribute to "continuous support (SHORT_NAME)" (viridis: purple = low,
yellow = high, measured above the bed), a material that shows it, and an edge object
"contours (SHORT_NAME)" with one line every --step-mm (every fifth line doubled as a thicker
"contours 50 mm" object). Solid viewports are switched to Attribute colour so it shows at once.
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, "tools/ct")
from blender_bridge import run_code  # noqa: E402

CODE = r'''
import bpy, json, numpy as np
data = json.loads(open(PATH).read())
short, bed = data["short"], 0.300
ob = bpy.data.objects["continuous support (" + short + ")"]
me = ob.data
co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
h = (bed - co[:, 1]) * 1000.0
lo, hi = data["lo"], data["hi"]
lut = np.array(data["lut"])
idx = np.clip(((h - lo) / (hi - lo) * (len(lut) - 1)).round().astype(int), 0, len(lut) - 1)
col = np.concatenate([lut[idx], np.ones((len(idx), 1))], axis=1)
col[h < 1.0] = (0.08, 0.08, 0.10, 1.0)  # the flat bottom
attr = me.color_attributes.get("Height") or me.color_attributes.new("Height", "FLOAT_COLOR", "POINT")
attr.data.foreach_set("color", col.ravel())
me.color_attributes.active_color = attr
me.color_attributes.render_color_index = list(me.color_attributes).index(attr)
mat = bpy.data.materials.get("support height") or bpy.data.materials.new("support height")
mat.use_nodes = True
nt = mat.node_tree
bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
node = nt.nodes.get("Height colour") or nt.nodes.new("ShaderNodeVertexColor")
node.name = "Height colour"; node.layer_name = "Height"
nt.links.new(node.outputs["Color"], bsdf.inputs["Base Color"])
me.materials.clear(); me.materials.append(mat)
coll = ob.users_collection[0]
black = bpy.data.materials.get("support contour") or bpy.data.materials.new("support contour")
black.diffuse_color = (0.02, 0.02, 0.02, 1.0)
for key, name, width in (("minor", "contours (" + short + ")", 0.0004), ("major", "contours 50 mm (" + short + ")", 0.0012)):
    old = bpy.data.objects.get(name)
    if old:
        bpy.data.objects.remove(old, do_unlink=True)
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = width
    cu.bevel_resolution = 1
    for line in data[key]:
        sp = cu.splines.new("POLY")
        sp.points.add(len(line) - 1)
        sp.points.foreach_set("co", [v for p in line for v in (p[0], p[1], p[2], 1.0)])
    cu.materials.append(black)
    c = bpy.data.objects.new(name, cu)
    coll.objects.link(c)
for window in bpy.context.window_manager.windows:
    for area in window.screen.areas:
        if area.type == "VIEW_3D":
            for space in area.spaces:
                if space.type == "VIEW_3D" and space.shading.type == "SOLID":
                    space.shading.color_type = "VERTEX"
print("ok", len(data["minor"]), len(data["major"]))
'''


def main(argv):
    out_dir, short = argv[:2]
    step = float(argv[argv.index("--step-mm") + 1]) if "--step-mm" in argv else 10.0
    g = np.load(os.path.join(out_dir, "continuous.npz"))
    gx, gz, H = g["gx"], g["gz"], g["height"] * 1000
    lo, hi = float(np.nanmin(H)), float(np.nanmax(H))
    levels = np.arange(np.ceil(lo / step) * step, hi, step)
    cs = plt.contour(gz, gx, H, levels=levels)
    minor, major = [], []
    for level, segs in zip(cs.levels, cs.allsegs):
        for seg in segs:
            if len(seg) < 3:
                continue
            # scene: x = left, y = bed - height (a hair above the surface), z = along the body
            line = [[round(float(x), 5), round(0.300 - level / 1000 - 0.0006, 5), round(float(z), 5)] for z, x in seg]
            (major if abs(level / 50 - round(level / 50)) < 1e-6 else minor).append(line)
    lut = plt.cm.viridis(np.linspace(0, 1, 256))[:, :3]
    lut = lut ** 2.2  # the viewport shows colour attributes as linear values
    path = os.path.abspath(os.path.join(out_dir, "continuous_colors.json"))
    json.dump({"short": short, "lo": lo, "hi": hi, "lut": lut.tolist(), "minor": minor, "major": major}, open(path, "w"))
    print(run_code(CODE.replace("PATH", repr(path))), "| colours %.0f-%.0f mm, lines every %.0f mm" % (lo, hi, step))


if __name__ == "__main__":
    main(sys.argv[1:])
