"""Skeleton fabric: a thin skin over the bones that follows them, coloured by stretch.

tools/ct/build_fabric.py makes the envelope at the scan pose (biomechanics_cache/skeleton_fabric.npz:
vertices, faces, skinning bones and weights). Here it becomes the mesh object "skeleton fabric"
in the collection of the same name. update(scene) places every vertex by linear blend skinning
with the bones' current change from neutral (the scan), and paints the colour attribute
"stretch" per vertex from the mean change of its edges against the scan: red = shorter
(the fabric bunches up), blue = stretched, white = unchanged (full colour at 25 %).
"""

import os

import bpy  # pyright: ignore[reportMissingImports]
import numpy as np

NAME = "skeleton fabric"
ATTRIBUTE = "stretch"
_state = {}


def fabric_path(scene):
    from . import ct_rig

    return ct_rig._cache_path(scene, "skeleton_fabric.npz")


def _load(scene):
    path = fabric_path(scene)
    if _state.get("path") == path:
        return _state
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing: run tools/ct/build_fabric.py first")
    with np.load(path) as data:
        _state.update({key: data[key] for key in data.files})
    _state["path"] = path
    edges = np.vstack([_state["faces"][:, [0, 1]], _state["faces"][:, [1, 2]], _state["faces"][:, [2, 0]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    _state["edges"] = edges
    _state["rest_length"] = np.linalg.norm(_state["vertices"][edges[:, 0]] - _state["vertices"][edges[:, 1]], axis=1)
    _state["degree"] = np.bincount(edges.ravel(), minlength=len(_state["vertices"])).astype(np.float64)
    return _state


def fabric_object():
    return bpy.data.objects.get(NAME)


def build(scene):
    """Create (or replace) the fabric object from the cached envelope."""
    state = _load(scene)
    old = bpy.data.objects.get(NAME)
    if old is not None:
        mesh = old.data
        bpy.data.objects.remove(old, do_unlink=True)
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    mesh = bpy.data.meshes.new(NAME)
    mesh.from_pydata(state["vertices"].tolist(), [], state["faces"].tolist())
    mesh.update()
    for poly in mesh.polygons:
        poly.use_smooth = True
    mesh.color_attributes.new(ATTRIBUTE, "FLOAT_COLOR", "POINT")
    mesh.color_attributes.active_color_name = ATTRIBUTE
    obj = bpy.data.objects.new(NAME, mesh)
    collection = bpy.data.collections.get(NAME) or bpy.data.collections.new(NAME)
    if collection.name not in scene.collection.children:
        scene.collection.children.link(collection)
    collection.objects.link(obj)
    obj.show_transparent = True
    update(scene)
    return obj


def update(scene):
    """Skin the fabric onto the bones' current pose and repaint its stretch colours."""
    from . import ct_rig, ct_strain_view

    obj = fabric_object()
    if obj is None:
        return None
    state = _load(scene)
    names = [str(n) for n in state["bones"]]
    deltas = np.zeros((len(names), 4, 4))
    for i, name in enumerate(names):
        bone = bpy.data.objects.get(name)
        deltas[i] = np.eye(4) if bone is None else ct_rig._np_matrix(bone.matrix_world) @ np.linalg.inv(ct_rig.neutral_matrix(bone))
    rest = state["vertices"]
    homogeneous = np.c_[rest, np.ones(len(rest))]
    posed = np.zeros_like(rest)
    for c in range(state["bone_index"].shape[1]):
        D = deltas[state["bone_index"][:, c]]  # (V,4,4)
        posed += state["weight"][:, c, None] * np.einsum("vij,vj->vi", D[:, :3, :], homogeneous)
    mesh = obj.data
    mesh.vertices.foreach_set("co", posed.astype(np.float32).ravel())
    edges = state["edges"]
    strain = np.linalg.norm(posed[edges[:, 0]] - posed[edges[:, 1]], axis=1) / state["rest_length"] - 1.0
    per_vertex = np.zeros(len(rest))
    np.add.at(per_vertex, edges[:, 0], strain)
    np.add.at(per_vertex, edges[:, 1], strain)
    per_vertex /= np.maximum(state["degree"], 1.0)
    t = np.minimum(np.abs(per_vertex) / 0.25, 1.0) ** 0.7
    target = np.where(per_vertex[:, None] < 0.0, ct_strain_view.HEAT_RED, ct_strain_view.HEAT_BLUE)
    colors = np.ones((len(rest), 4))
    colors[:, :3] = ct_strain_view.WHITE + (target - ct_strain_view.WHITE) * t[:, None]
    mesh.color_attributes[ATTRIBUTE].data.foreach_set("color", colors.astype(np.float32).ravel())
    mesh.update()
    return per_vertex


def _update_toggle(scene, _context):
    obj = fabric_object()
    if scene.biomechanics_fabric and obj is None:
        obj = build(scene)
    if obj is not None:
        obj.hide_viewport = not scene.biomechanics_fabric
        obj.hide_render = not scene.biomechanics_fabric
    if scene.biomechanics_fabric:
        update(scene)
        from . import ct_strain_view

        for space in ct_strain_view._shading_spaces():
            space.shading.color_type = "VERTEX"
            space.shading.show_xray = True
            space.shading.xray_alpha = 0.6


def draw(layout, scene):
    box = layout.box()
    box.prop(scene, "biomechanics_fabric", toggle=True, icon="MOD_CLOTH")
    if scene.biomechanics_fabric:
        box.label(text="Fabric vs scan: red bunched up, blue stretched, white unchanged")


def register():
    bpy.types.Scene.biomechanics_fabric = bpy.props.BoolProperty(
        name="Skeleton Fabric", default=False, update=_update_toggle,
        description="A thin skin over the skeleton that follows the bones, coloured by how much each patch is stretched or bunched up against the scan")


def unregister():
    if hasattr(bpy.types.Scene, "biomechanics_fabric"):
        del bpy.types.Scene.biomechanics_fabric
