"""Paint L3's compression / tension map (from its CT density) onto the vertebrae_L3 object in Blender.

Run in Blender's Scripting tab (or: blender ct_bones.blend --python paint_l3_stress.py).
Reads NPZ below (biomechanics_cache/density_stress/). Adds the colour attribute
"density_stress" (red = most compressed, blue = most stretched, white = neutral) and switches the
viewport to show attribute colours. The values live in the scan pose, so they are matched to the
mesh in its own (scan) coordinates and then follow the bone wherever it is posed.
"""
import os
import bpy
import numpy as np
from mathutils import Matrix
from mathutils.kdtree import KDTree

NPZ = "/Users/hencohen/Developer/blender-biomechanics/biomechanics_cache/density_stress/l3_compression_tension.npz"
OBJECT = "vertebrae_L3"
ATTR = "density_stress"

data = np.load(NPZ)
src = data["vertices_lps_m"]
val = data["vertex_value"]
tree = KDTree(len(src))
for i, p in enumerate(src):
    tree.insert(p, i)
tree.balance()

obj = bpy.data.objects.get(OBJECT) or next(o for o in bpy.data.objects if o.type == "MESH" and OBJECT in o.name)
mesh = obj.data
local = [v.co.copy() for v in mesh.vertices]
# The bone's scan-pose coordinates: either the raw mesh coordinates or world coordinates at the scan pose.
candidates = {"local": Matrix.Identity(4), "world": obj.matrix_world.copy()}
best = min(candidates, key=lambda k: np.mean([tree.find(candidates[k] @ local[i])[2] for i in range(0, len(local), 50)]))
M = candidates[best]
err = np.mean([tree.find(M @ c)[2] for c in local[::50]]) * 1000
print(f"{OBJECT}: matched in {best} coordinates, mean gap {err:.1f} mm (should be < 2 mm; if not, set the Scan pose and run again)")

def colour(x):  # -1 red .. 0 white .. +1 blue
    x = max(-1.0, min(1.0, x))
    if x < 0:
        a = -x
        return (1.0, 1.0 - 0.85 * a, 1.0 - 0.85 * a, 1.0)
    return (1.0 - 0.85 * x, 1.0 - 0.6 * x, 1.0, 1.0)

vals = []
for c in local:
    found = tree.find_n(M @ c, 4)
    vals.append(sum(val[i] for _p, i, _d in found) / len(found))
if ATTR in mesh.color_attributes:
    mesh.color_attributes.remove(mesh.color_attributes[ATTR])
attr = mesh.color_attributes.new(ATTR, "FLOAT_COLOR", "POINT")
for i, x in enumerate(vals):
    attr.data[i].color = colour(x)
mesh.color_attributes.active_color = attr
for area in bpy.context.screen.areas if bpy.context.screen else []:
    if area.type == "VIEW_3D":
        shading = area.spaces.active.shading
        shading.type = "SOLID"
        shading.color_type = "VERTEX"
print(f"painted {len(vals)} vertices; compressed {np.mean(np.array(vals) < -0.1):.0%}, stretched {np.mean(np.array(vals) > 0.1):.0%}")
