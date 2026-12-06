"""Bone load from density: colour every CT bone by where it is habitually compressed or stretched.

Wolff's law in reverse. tools/ct/density_stress/density_stress_all.py reads each bone's CT density,
finds the mix of loads between the bone's rig attachments (joints, ligaments, muscles) that best
explains where the bone is dense (inverse remodelling), and writes per-bone surface values to
biomechanics_cache/density_stress/<bone>.npz: -1 most compressed, +1 most stretched, scan coordinates.

The toggle paints the colour attribute "density_stress" on each bone (red compressed, white neutral,
blue stretched, like the Skeleton Fabric) and shows attribute colours in the viewport. The colours
sit on the mesh, so they move with the bone in any pose. Switching off puts back each bone's previous
active colour attribute and the Material colour view.
"""

import glob
import os

import bpy  # pyright: ignore[reportMissingImports]
import numpy as np

ATTRIBUTE = "density_stress"
FOLDER = "density_stress"
_saved = {}  # object name -> previously active colour attribute name (or None)
_painted = set()


def data_folder(scene):
    from . import ct_rig

    return os.path.join(ct_rig.cache_directory(scene), FOLDER)


def _colours(values):
    t = np.minimum(np.abs(values), 1.0) ** 0.8
    white = np.array((0.92, 0.92, 0.92))
    red = np.array((0.85, 0.05, 0.05))
    blue = np.array((0.05, 0.25, 0.95))
    target = np.where(values[:, None] < 0.0, red, blue)
    rgba = np.ones((len(values), 4))
    rgba[:, :3] = white + (target - white) * t[:, None]
    return rgba.astype(np.float32)


def _scan_vertices(obj):
    """The mesh's vertices in scan coordinates (metres), whatever pose the bone is in now."""
    from . import ct_rig

    mesh = obj.data
    local = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", local)
    local = local.reshape(-1, 3)
    try:
        M = np.asarray(ct_rig.neutral_matrix(obj), dtype=np.float64)
    except Exception:
        M = np.array(obj.matrix_world)
    return local @ M[:3, :3].T + M[:3, 3]


_values = {}  # (object name, vertex count, data file mtime) -> (per-vertex values, median gap in mm)


def _match(obj, path):
    key = (obj.name, len(obj.data.vertices), os.path.getmtime(path))
    if key not in _values:
        from mathutils.kdtree import KDTree  # pyright: ignore[reportMissingImports]

        with np.load(path) as data:
            src = data["vertices_scan_m"].astype(np.float64)
            val = data["value"].astype(np.float64)
        tree = KDTree(len(src))
        for i, p in enumerate(src):
            tree.insert(p, i)
        tree.balance()
        values = np.zeros(len(obj.data.vertices))
        gaps = np.zeros(len(values))
        for v, p in enumerate(_scan_vertices(obj)):
            found = tree.find_n(p, 3)
            w = np.array([1.0 / max(d, 2e-4) for _co, _i, d in found])
            values[v] = float(np.dot(w, [val[i] for _co, i, _d in found]) / w.sum())
            gaps[v] = found[0][2]
        _values[key] = (values, float(np.median(gaps)) * 1000.0)
    return _values[key]


def paint(obj, path):
    values, gap = _match(obj, path)
    mesh = obj.data
    if obj.name not in _saved:
        active = mesh.color_attributes.active_color
        _saved[obj.name] = active.name if active is not None else None
    attr = mesh.color_attributes.get(ATTRIBUTE)
    if attr is None or attr.domain != "POINT" or attr.data_type != "FLOAT_COLOR":
        if attr is not None:
            mesh.color_attributes.remove(attr)
        attr = mesh.color_attributes.new(ATTRIBUTE, "FLOAT_COLOR", "POINT")
    attr.data.foreach_set("color", _colours(values).ravel())
    mesh.color_attributes.active_color = attr
    mesh.update()
    _painted.add(obj.name)
    return gap


def show(scene):
    files = sorted(glob.glob(os.path.join(data_folder(scene), "*.npz")))
    painted, missing, far = 0, [], []
    for path in files:
        name = os.path.splitext(os.path.basename(path))[0]
        obj = bpy.data.objects.get(name)
        if obj is None or obj.type != "MESH":
            missing.append(name)
            continue
        gap = paint(obj, path)
        painted += 1
        if gap > 3.0:
            far.append(f"{name} ({gap:.0f} mm)")
    from . import ct_strain_view

    for space in ct_strain_view._shading_spaces():
        space.shading.type = "SOLID"
        space.shading.color_type = "VERTEX"
    scene["biomechanics_density_stress_report"] = (
        f"{painted} bones painted" + (f", no object for {len(missing)}" if missing else "")
        + (f"; check match: {', '.join(far[:3])}" if far else "") if files else f"no data in {data_folder(scene)}")


def hide(scene):
    for name in list(_painted):
        obj = bpy.data.objects.get(name)
        if obj is None:
            continue
        mesh = obj.data
        previous = _saved.get(name)
        if previous and previous in mesh.color_attributes:
            mesh.color_attributes.active_color = mesh.color_attributes[previous]
    _painted.clear()
    _saved.clear()
    from . import ct_strain_view

    for space in ct_strain_view._shading_spaces():
        space.shading.color_type = "MATERIAL"


def _update(scene, _context):
    if scene.biomechanics_density_stress:
        show(scene)
    else:
        hide(scene)


def draw(layout, scene):
    box = layout.box()
    box.prop(scene, "biomechanics_density_stress", toggle=True, icon="MOD_PHYSICS")
    if scene.biomechanics_density_stress:
        box.label(text="From bone density: red compressed, blue stretched, white neutral")
        report = scene.get("biomechanics_density_stress_report")
        if report:
            box.label(text=str(report), icon="INFO")


def register():
    bpy.types.Scene.biomechanics_density_stress = bpy.props.BoolProperty(
        name="Bone Load from Density", default=False, update=_update,
        description="Colour every CT bone by where its density says it is habitually compressed (red) or stretched (blue)")


def unregister():
    if hasattr(bpy.types.Scene, "biomechanics_density_stress"):
        del bpy.types.Scene.biomechanics_density_stress
