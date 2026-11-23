"""Muscle-driven spine rig on the CT scene (`ct_bones.blend`).

The CT scene has one copy of every bone (collection `bones`), real disc and
muscle meshes, and no armature. This module adapts the chain solver to it:

Phase 1, scene adapter
- Neutral pose: each object's CT matrix stored once as a custom property
  (`biomechanics_neutral_matrix`); Reset writes it back. No duplicate collections.
- Proxies: a decimated copy (about 20 k faces) of every bone, built through a
  temporary Decimate modifier and cached on disk; never part of the scene.
- Distance fields: one per bone, computed from its proxy through the existing
  field cache (`bone_fields`).
- Contact graph: bone pairs whose surfaces come within 5 mm, both-fixed pairs dropped.
- Solver: exported as a chain package and run in a separate process from the
  repository's .venv (`tools/ct_solver_worker.py`), talking over shared memory
  (`solver_ipc`); a 60 Hz main-thread timer writes the newest pose.

Phase 2, strings from meshes
- Muscle attachments where the muscle meshes touch bone, written to a reviewable
  `muscle_attachments_ct.json` (hand corrections live there) and drawn.
- Disc spring patterns from the disc meshes; disc meshes deform between their
  vertebrae (shape key, so the neutral mesh stays the basis).
- Ligament atlas strings retargeted to the CT names, ribs as bodies with their
  costovertebral, costotransverse, and costal cartilage strings.
"""

import json
import os
import re
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import bpy  # pyright: ignore[reportMissingImports]
import numpy as np
from mathutils import Matrix, Vector  # pyright: ignore[reportMissingImports]

from . import ct_geometry as geometry
from . import ct_names as names
from . import ct_poses
from .alignment import local_vertices
from .bone_fields import _fingerprints, cache_directory, compute_field_from_geometry, mesh_fingerprint
from .chain_package import save_package
from .chain_solver import quat_to_matrix
from .distance_field import DistanceField
from .ct_muscles import GROUP_COLORS, config_for
from .ligament_atlas import MECHANICS, disc_strings, costal_cartilage_strings, costal_ligament_strings, pelvic_ligament_strings, spinal_ligament_strings
from .muscle_atlas import SPINE as ATLAS_SPINE
from .solver_ipc import H_ERROR, H_READY, H_SETTLED, H_SOLVES, QUIT, RESET, S_MOVEMENT_MM, S_PENETRATION_MM, S_SOLVE_MS, S_STRAIN_PERCENT, SharedState

NEUTRAL_PROPERTY = "biomechanics_neutral_matrix"
CONTACTS_PROPERTY = "biomechanics_ct_contacts"
STRING_PROPERTY = "biomechanics_ct_string"
DEFORM_KEY = "biomechanics_deform"
DEFORM_MARK = "biomechanics_deform_created_keys"
COLLECTION_MUSCLE_STRINGS = "ct muscle strings"
COLLECTION_LIGAMENTS = "ct ligaments"
COLLECTION_DISC_SPRINGS = "ct disc springs"
STRING_COLLECTIONS = (COLLECTION_MUSCLE_STRINGS, COLLECTION_LIGAMENTS, COLLECTION_DISC_SPRINGS)
NEUTRAL_COLLECTIONS = (names.COLLECTION_BONES, names.COLLECTION_ESTIMATED, names.COLLECTION_DISCS, names.COLLECTION_CARTILAGE)
ESTIMATED_COLOR = (0.95, 0.78, 0.45, 1.0)
ESTIMATED_DIRECTORY = "estimated_bones"
FIT_PROPERTY = "biomechanics_atlas_fit"  # 16 floats, atlas -> CT world (row-major)
ATLAS_SOURCE_PROPERTY = "biomechanics_atlas_source"
FOLLOWS_PROPERTY = "biomechanics_extends"  # an extension's scanned bone

PROXY_FACES = 20000
FIELD_VOXEL_MM = 1.0
CONTACT_MM = 5.0
ATTACH_CONTACT_MM = 2.0
# Segmented muscles often stop a voxel or two short of the bone; a muscle that finds too
# few patches at 2 mm is retried at these distances (the tier used is in the JSON).
ATTACH_CONTACT_TIERS_MM = (2.0, 3.5, 5.0)
ATTACH_CLUSTER_MM = 6.0
ATTACH_MIN_POINTS = 8
MUSCLE_SAMPLE_POINTS = 120000
DISC_BAND_MM = 2.0
COLLISION_SAMPLES = 1200
TICK = 1.0 / 60.0
# Learned bundles must match the exported package (bodies, pairs, muscle groups): versioned with it.
LIMITS_BUNDLE = "ct_joint_limits_fullbody_8"
PREDICTOR_BUNDLE = "ct_pose_predictor_fullbody_6"
DISC_INTERVAL = 1.0 / 20.0
LIGAMENT_COLOR = (0.1, 0.35, 1.0, 1.0)
CARTILAGE_COLOR = (0.55, 0.8, 1.0, 1.0)
DISC_COLOR = (0.95, 0.45, 0.35, 1.0)
REPOSITORY = Path(__file__).resolve().parents[1]
WORKER_SCRIPT = REPOSITORY / "tools" / "ct_solver_worker.py"

_proxies = {}
_fields = {}
_link = None


# ---------------------------------------------------------------- scene basics


def _units(scene):
    """Millimeters per Blender unit."""
    return (scene.unit_settings.scale_length or 1.0) * 1000.0


def is_ct_scene(scene=None):
    collection = bpy.data.collections.get(names.COLLECTION_BONES)
    return collection is not None and names.is_ct_bone_set(obj.name for obj in collection.objects)


def collection_meshes(collection_name):
    collection = bpy.data.collections.get(collection_name)
    if collection is None:
        return {}
    return {obj.name: obj for obj in collection.objects if obj.type == "MESH"}


def bone_objects():
    """CT bones plus the estimated atlas bones (both are rig bones; provenance is on the object)."""
    bones = collection_meshes(names.COLLECTION_BONES)
    bones.update(collection_meshes(names.COLLECTION_ESTIMATED))
    return bones


def scanned_bone_objects():
    return collection_meshes(names.COLLECTION_BONES)


# ---------------------------------------------------------------- estimated bones (phase 5a)


MERGED_PROPERTY = "biomechanics_merged_extension"  # on a scanned bone: the estimated part joined into it
MERGED_GROUP = "biomechanics_estimated"  # vertex group of the joined estimated vertices
SCANNED_GROUP = "biomechanics_scanned"  # vertex group of the bone's own scanned vertices


def merge_extensions(scene):
    """Join every estimated extension into the scanned bone it continues: one bone, one mesh.

    The scanned vertices and faces stay as they are; the extension's geometry is appended,
    its vertices go in the vertex group biomechanics_estimated, its faces get the estimated
    material, and the bone records what was joined (MERGED_PROPERTY: source name and the
    first appended vertex index), so Split Extensions can take it back out.
    """
    import bmesh  # pyright: ignore[reportMissingImports]

    merged = []
    estimated_material = _material("Biomechanics CT Estimated Bone", ESTIMATED_COLOR)
    for name, extension in sorted(collection_meshes(names.COLLECTION_ESTIMATED).items()):
        base_name = extension.get(FOLLOWS_PROPERTY)
        base = bpy.data.objects.get(base_name) if base_name else None
        if base is None or base.type != "MESH":
            continue
        mesh = base.data
        first_vertex = len(mesh.vertices)
        if estimated_material.name not in [slot.name for slot in mesh.materials if slot]:
            if not mesh.materials:
                mesh.materials.append(_material("Biomechanics CT Scanned Bone", (0.8, 0.8, 0.8, 1.0)))
            mesh.materials.append(estimated_material)
        material_index = [slot.name if slot else "" for slot in mesh.materials].index(estimated_material.name)
        to_base = base.matrix_world.inverted() @ extension.matrix_world
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        added = []
        for vertex in extension.data.vertices:
            added.append(bm.verts.new(to_base @ vertex.co))
        bm.verts.index_update()
        for polygon in extension.data.polygons:
            try:
                face = bm.faces.new([added[index] for index in polygon.vertices])
                face.material_index = material_index
            except ValueError:
                pass  # duplicate face in the atlas mesh
        bm.to_mesh(mesh)
        bm.free()
        mesh.update()
        if base.vertex_groups.get(SCANNED_GROUP) is None:
            # provenance: the vertices the scan produced, before anything was joined
            base.vertex_groups.new(name=SCANNED_GROUP).add(list(range(first_vertex)), 1.0, "REPLACE")
        group = base.vertex_groups.get(MERGED_GROUP) or base.vertex_groups.new(name=MERGED_GROUP)
        group.add(list(range(first_vertex, len(mesh.vertices))), 1.0, "REPLACE")
        record = dict(json.loads(base.get(MERGED_PROPERTY, "{}")))
        record[name] = {"first_vertex": first_vertex, "vertices": len(mesh.vertices) - first_vertex,
                        "atlas_parts": json.loads(extension.get(ATLAS_SOURCE_PROPERTY, "[]")),
                        "atlas_fit": list(extension.get(FIT_PROPERTY, []))}
        base[MERGED_PROPERTY] = json.dumps(record)
        data = extension.data
        bpy.data.objects.remove(extension, do_unlink=True)
        if data.users == 0:
            bpy.data.meshes.remove(data)
        merged.append((name, base_name))
    _fingerprints.clear()  # meshes changed: recompute content hashes
    return merged


def split_extensions(scene):
    """Undo merge_extensions: drop the joined estimated vertices so each bone is its scanned mesh again."""
    import bmesh  # pyright: ignore[reportMissingImports]

    restored = []
    for obj in list(bone_objects().values()):
        raw = obj.get(MERGED_PROPERTY)
        if not raw:
            continue
        first = min(entry["first_vertex"] for entry in json.loads(raw).values())
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[vertex for vertex in bm.verts if vertex.index >= first], context="VERTS")
        bm.to_mesh(obj.data)
        bm.free()
        obj.data.update()
        for group_name in (MERGED_GROUP, SCANNED_GROUP):
            group = obj.vertex_groups.get(group_name)
            if group is not None:
                obj.vertex_groups.remove(group)
        del obj[MERGED_PROPERTY]
        restored.append(obj.name)
    _fingerprints.clear()  # meshes changed: recompute content hashes
    return restored


def import_estimated_bones(scene, directory=None):
    """Create the atlas-estimated bones (tools/ct/estimate_bones.py output) in `bones_estimated`.

    Nothing in bones, discs, cartilage, or muscles is touched. Objects already in
    `bones_estimated` with the same name are replaced. Each object gets
    ct_structure = "estimated", its atlas parts, the atlas -> CT fit matrix, and for a femur
    or humerus extension the scanned bone it continues.
    """
    directory = directory or _cache_path(scene, ESTIMATED_DIRECTORY)
    summary_path = os.path.join(directory, "estimated_bones.json")
    if not os.path.exists(summary_path):
        raise ValueError(f"No estimated bones at {directory}; run tools/ct/estimate_bones.py first")
    with open(summary_path, "r", encoding="utf-8") as handle:
        summary = json.load(handle)
    collection = bpy.data.collections.get(names.COLLECTION_ESTIMATED)
    if collection is None:
        collection = bpy.data.collections.new(names.COLLECTION_ESTIMATED)
        scene.collection.children.link(collection)
    material = _material("Biomechanics CT Estimated Bone", ESTIMATED_COLOR)
    created = []
    for name, info in summary["bones"].items():
        base = bpy.data.objects.get(name[: -len("_extension")]) if name.endswith("_extension") else None
        if base is not None and name in json.loads(base.get(MERGED_PROPERTY, "{}")):
            continue  # already joined into its scanned bone
        if bpy.data.objects.get(name) is not None and collection.objects.get(name) is None:
            print(f"Biomechanics CT: {name} already exists outside {collection.name}; not replaced")
            continue
        with np.load(os.path.join(directory, f"{name}.npz")) as data:
            vertices, faces = data["vertices"], data["faces"]
        old = collection.objects.get(name)
        if old is not None:
            mesh_data = old.data
            bpy.data.objects.remove(old, do_unlink=True)
            if mesh_data.users == 0:
                bpy.data.meshes.remove(mesh_data)
        mesh = bpy.data.meshes.new(name)
        mesh.vertices.add(len(vertices))
        mesh.vertices.foreach_set("co", vertices.astype(np.float32).ravel())
        mesh.loops.add(len(faces) * 3)
        mesh.loops.foreach_set("vertex_index", faces.astype(np.int32).ravel())
        mesh.polygons.add(len(faces))
        mesh.polygons.foreach_set("loop_start", np.arange(0, len(faces) * 3, 3, dtype=np.int32))
        mesh.polygons.foreach_set("loop_total", np.full(len(faces), 3, dtype=np.int32))
        mesh.update()
        mesh.validate()
        mesh.materials.append(material)
        obj = bpy.data.objects.new(name, mesh)
        collection.objects.link(obj)
        obj.color = ESTIMATED_COLOR
        obj["ct_structure"] = "estimated"
        obj[ATLAS_SOURCE_PROPERTY] = json.dumps(info["atlas_parts"])
        obj[FIT_PROPERTY] = [float(value) for row in info["matrix_atlas_to_ct"] for value in row]
        obj["biomechanics_atlas_anchor"] = info["anchor"]
        if name.endswith("_extension"):
            obj[FOLLOWS_PROPERTY] = name[: -len("_extension")]
        obj[NEUTRAL_PROPERTY] = _matrix_to_list(obj.matrix_world)
        created.append(name)
    _fingerprints.clear()  # meshes changed: recompute content hashes
    return created


def _matrix_to_list(matrix):
    return [float(matrix[row][column]) for row in range(4) for column in range(4)]


def _list_to_matrix(values):
    return Matrix([values[0:4], values[4:8], values[8:12], values[12:16]])


def _np_matrix(matrix):
    return np.array(matrix, dtype=np.float64)


def _to_blender_matrix(array):
    return Matrix([list(map(float, row)) for row in array])


# ---------------------------------------------------------------- neutral pose


def neutral_objects():
    found = []
    for collection_name in NEUTRAL_COLLECTIONS:
        found.extend(collection_meshes(collection_name).values())
    return found


def neutral_count():
    return sum(1 for obj in neutral_objects() if NEUTRAL_PROPERTY in obj)


def store_neutral(overwrite=False):
    """Store every bone, disc, and cartilage matrix as the neutral pose. Returns how many were written."""
    written = 0
    for obj in neutral_objects():
        if overwrite or NEUTRAL_PROPERTY not in obj:
            obj[NEUTRAL_PROPERTY] = _matrix_to_list(obj.matrix_world)
            written += 1
    return written


def neutral_matrix(obj):
    """The stored neutral matrix (numpy 4x4); the current matrix when none is stored."""
    values = obj.get(NEUTRAL_PROPERTY)
    if values is None:
        return _np_matrix(obj.matrix_world)
    return np.array(list(values), dtype=np.float64).reshape(4, 4)


def reset_to_neutral():
    moved = 0
    for obj in neutral_objects():
        values = obj.get(NEUTRAL_PROPERTY)
        if values is None:
            continue
        obj.matrix_world = _list_to_matrix(list(values))
        moved += 1
    clear_disc_deformation()
    return moved


# ---------------------------------------------------------------- proxies and fields


def _cache_path(scene, filename):
    directory = cache_directory(scene)
    os.makedirs(directory, exist_ok=True)
    return os.path.join(directory, filename)


def _mesh_triangles(mesh):
    mesh.calc_loop_triangles()
    vertices = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", vertices)
    triangles = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", triangles)
    return vertices.reshape(-1, 3).astype(np.float64), triangles.reshape(-1, 3)


def proxy_geometry(obj, scene, faces=PROXY_FACES):
    """(local vertices, triangles) of the bone's decimated proxy, cached in memory and on disk."""
    key = (mesh_fingerprint(obj), faces)
    cached = _proxies.get(key)
    if cached is not None:
        return cached
    path = _cache_path(scene, f"{key[0]}_proxy{faces}.npz")
    if os.path.exists(path):
        with np.load(path) as data:
            cached = (data["vertices"], data["triangles"])
    else:
        if len(obj.data.polygons) <= faces * 1.2:
            cached = _mesh_triangles(obj.data)
        else:
            temporary = bpy.data.objects.new("_biomechanics_proxy", obj.data)
            scene.collection.objects.link(temporary)
            try:
                modifier = temporary.modifiers.new("decimate", "DECIMATE")
                modifier.ratio = faces / max(len(obj.data.polygons), 1)
                depsgraph = bpy.context.evaluated_depsgraph_get()
                evaluated = temporary.evaluated_get(depsgraph)
                mesh = evaluated.to_mesh()
                try:
                    cached = _mesh_triangles(mesh)
                finally:
                    evaluated.to_mesh_clear()
            finally:
                bpy.data.objects.remove(temporary, do_unlink=True)
        np.savez_compressed(path, vertices=cached[0], triangles=cached[1])
    _proxies[key] = cached
    return cached


def field_path(obj, scene):
    return _cache_path(scene, f"{mesh_fingerprint(obj)}_proxy{PROXY_FACES}_{FIELD_VOXEL_MM:g}mm.npz")


def has_field(obj, scene):
    return (mesh_fingerprint(obj), FIELD_VOXEL_MM) in _fields or os.path.exists(field_path(obj, scene))


def bone_field(obj, scene, compute=True, report=None):
    """The bone's signed distance field (local frame), computed from its proxy and cached."""
    key = (mesh_fingerprint(obj), FIELD_VOXEL_MM)
    field = _fields.get(key)
    if field is not None:
        return field
    path = field_path(obj, scene)
    if os.path.exists(path):
        with np.load(path) as data:
            field = DistanceField.from_npz_dict(data)
    elif compute:
        vertices, triangles = proxy_geometry(obj, scene)
        field = compute_field_from_geometry(
            vertices, [tuple(triangle) for triangle in triangles.tolist()], scene, obj.name, voxel_mm=FIELD_VOXEL_MM, report=report
        )
        np.savez_compressed(path, **field.to_npz_dict())
    else:
        return None
    _fields[key] = field
    return field


def missing_fields(scene):
    return [name for name, obj in bone_objects().items() if not has_field(obj, scene)]


def precompute_fields(scene, only=None, report=None):
    """Compute every missing bone field (or those named in `only`). Returns (computed, seconds)."""
    store_neutral()
    started = time.perf_counter()
    computed = 0
    for name, obj in sorted(bone_objects().items()):
        if only is not None and name not in only:
            continue
        if not has_field(obj, scene):
            computed += 1
        bone_field(obj, scene, report=report)
    return computed, time.perf_counter() - started


def bone_geometry(scene, bone_names=None):
    """{name: points, field, matrix, matrix_inverse} at the neutral pose, for ct_geometry."""
    bones = {}
    for name, obj in bone_objects().items():
        if bone_names is not None and name not in bone_names:
            continue
        field = bone_field(obj, scene, compute=False)
        if field is None:
            continue
        matrix = neutral_matrix(obj)
        vertices, _triangles = proxy_geometry(obj, scene)
        bones[name] = {
            "points": geometry.transform_points(matrix, vertices),
            "field": field,
            "matrix": matrix,
            "matrix_inverse": np.linalg.inv(matrix),
        }
    return bones


# ---------------------------------------------------------------- contact graph


def build_contact_graph(scene):
    """Pairs of bones within CONTACT_MM at the neutral pose; stored on the scene as JSON."""
    missing = missing_fields(scene)
    if missing:
        raise ValueError(f"{len(missing)} collision fields missing; precompute them first")
    bones = bone_geometry(scene)
    extends = {name: obj.get(FOLLOWS_PROPERTY) for name, obj in bone_objects().items() if obj.get(FOLLOWS_PROPERTY)}

    def exclude(a, b):
        # An extension overlaps the scanned bone it continues; the two are welded, not in contact.
        return extends.get(a) == b or extends.get(b) == a

    pairs = geometry.contact_graph(bones, CONTACT_MM / _units(scene), exclude=exclude)
    rows = [[a, b, round(gap * _units(scene), 2)] for a, b, gap in pairs]
    scene[CONTACTS_PROPERTY] = json.dumps(rows)
    return rows


def contact_pairs(scene):
    raw = scene.get(CONTACTS_PROPERTY)
    return json.loads(raw) if raw else []


# ---------------------------------------------------------------- atlas landmarks on CT bones


class _NamedCollection:
    """Stand-in for the bone collection the landmark resolver names in its errors."""

    name = names.COLLECTION_BONES


def landmark_resolver():
    """The atlas landmark resolver, fed with CT bones under their atlas names."""
    from .muscle_strings import _LandmarkResolver

    meshes = {}
    for name, obj in bone_objects().items():
        atlas = names.to_atlas(name)
        if atlas is not None:
            meshes.setdefault(atlas, [obj])
    for name, obj in bone_objects().items():
        # A vertebra cut by the scan (C6) uses its whole estimated completion for landmarks.
        if name.startswith("vertebrae_") and name.endswith("_extension"):
            atlas = names.to_atlas(name[: -len("_extension")])
            if atlas is not None:
                meshes[atlas] = [obj]
    return _LandmarkResolver(meshes, _NamedCollection())


def _resolve_point(resolver, atlas_bone, landmark, side):
    """World (neutral) point of an atlas landmark on its CT bone, or raise KeyError / ValueError."""
    ct_bone = names.to_ct(atlas_bone)
    obj = resolver.meshes.get(atlas_bone, [None])[0] if ct_bone else None
    if obj is None:
        raise KeyError(f"no CT bone for {atlas_bone}")
    ct_bone = obj.name
    index = resolver.vertex_index(atlas_bone, landmark, side)
    local = np.array(obj.data.vertices[index].co, dtype=np.float64)
    return ct_bone, geometry.transform_points(neutral_matrix(obj), local[None])[0]


# ---------------------------------------------------------------- muscle attachments (phase 2)


def default_attachments_path(scene):
    return bpy.path.abspath(scene.biomechanics_ct_attachments_path or "//muscle_attachments_ct.json")


def _mm(point, units):
    return [round(float(value) * units, 2) for value in point]


ORIGIN_SEARCH_MM = 45.0


def _origin_from_muscle_end(points, bones, insertion, contacts, fallbacks, units):
    """An origin for a muscle with no patch off its insertion: the bone nearest the muscle's far end."""
    center, axis = geometry.principal_axis(geometry.subsample(points, 20000))
    along = (points - center) @ axis
    anchors = [contact["point"] for contact in contacts if contact["bone"] in insertion] + list(fallbacks.values())
    if not anchors:
        return None
    insertion_side = float(np.mean([(np.asarray(anchor) - center) @ axis for anchor in anchors]))
    tip = along < np.percentile(along, 5) if insertion_side > 0 else along > np.percentile(along, 95)
    end = points[tip]
    best = None
    for name, bone in bones.items():
        if name in insertion:
            continue
        low, high = bone["points"].min(axis=0), bone["points"].max(axis=0)
        if not geometry.bounds_overlap((end.min(axis=0), end.max(axis=0)), (low, high), ORIGIN_SEARCH_MM / units):
            continue
        distances = geometry.field_distance(bone["field"], bone["matrix_inverse"], end)
        index = int(np.argmin(distances))
        if distances[index] * units <= ORIGIN_SEARCH_MM and (best is None or distances[index] < best[0]):
            best = (float(distances[index]), name, end[index])
    if best is None:
        return None
    gap, name, point = best
    bone = bones[name]
    surface = geometry.snap_to_surface(bone["field"], bone["matrix"], bone["matrix_inverse"], point[None])[0]
    return {"bone": name, "point": surface, "count": 0, "spread": 0.0, "source": "nearest_end", "gap_mm": gap * units}


def _muscle_gap(points, point):
    return float(np.min(np.linalg.norm(points - np.asarray(point), axis=1)))


def _snap(bone, point):
    return geometry.snap_to_surface(bone["field"], bone["matrix"], bone["matrix_inverse"], np.asarray(point, dtype=np.float64)[None])[0]


def _atlas_regions(scene):
    """Z-Anatomy attachment regions in the CT frame (tools/ct/map_atlas_strings.py), or []."""
    path = _cache_path(scene, ATLAS_STRINGS_FILE)
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as handle:
        regions = json.load(handle).get("regions", [])
    for region in regions:
        if region["bone"].endswith("_extension") and bpy.data.objects.get(region["bone"]) is None:
            region["bone"] = region["bone"][: -len("_extension")]  # joined into its scanned bone
    return regions


def _enough_contacts(contacts, config):
    """Segmental muscles need patches on two bones; converging ones a patch off the insertion bones."""
    bones = {contact["bone"] for contact in contacts}
    if config["pattern"] == "segmental":
        return len(bones) >= 2
    return bool(bones - set(config["insertion"]))


def derive_muscle_attachments(scene, path=None, report=None):
    """Find where each muscle mesh touches bone, plan its strings, and write the review JSON."""
    path = path or default_attachments_path(scene)
    store_neutral()
    units = _units(scene)
    unit = 1.0 / units  # Blender units per mm
    bones = bone_geometry(scene)
    if len(bones) < len(bone_objects()):
        raise ValueError("Precompute Collision Fields first")
    resolver = None
    regions_ct = _atlas_regions(scene)
    muscles_out = {}
    totals = {"muscles": 0, "contacts": 0, "strings": 0, "review": 0}
    for name, obj in sorted(collection_meshes(names.COLLECTION_MUSCLES).items()):
        key, side = names.muscle_side(name)
        config = config_for(key, side)
        points = geometry.subsample(geometry.transform_points(_np_matrix(obj.matrix_world), local_vertices(obj)), MUSCLE_SAMPLE_POINTS)
        for contact_mm in ATTACH_CONTACT_TIERS_MM:
            contacts = geometry.muscle_contacts(points, bones, contact_mm * unit, ATTACH_CLUSTER_MM * unit, ATTACH_MIN_POINTS)
            # bones the muscle lies on but does not attach to (config "exclude": name prefixes)
            contacts = [contact for contact in contacts if not contact["bone"].startswith(tuple(config.get("exclude", ())))]
            if _enough_contacts(contacts, config):
                break
        reach = config.get("reach")
        if reach:
            # an aponeurotic origin: bones of this kind within reach of the mesh count as attachments
            near_bones = {name: bone for name, bone in bones.items() if name.startswith(reach["prefix"])}
            extra = geometry.muscle_contacts(points, near_bones, reach["mm"] * unit, ATTACH_CLUSTER_MM * unit, ATTACH_MIN_POINTS)
            have = {contact["bone"] for contact in contacts}
            contacts += [dict(contact, source="aponeurosis") for contact in extra if contact["bone"] not in have]
        notes = []
        if contact_mm > ATTACH_CONTACT_MM:
            notes.append(f"patches found only within {contact_mm:g} mm of bone (segmentation gap)")
        fallbacks = {}
        fallback_reason = ""
        fallback_source = "atlas_landmark"
        insertion = [bone for bone in config["insertion"] if bone in bones]
        atlas_regions = [
            region for region in regions_ct
            if region["core"] in config["atlas_names"] and region["side"] == names.SIDE_TO_ATLAS.get(side, "M") and region["bone"] in bones
        ]
        if config["pattern"] == "converge" and insertion and not any(contact["bone"] in insertion for contact in contacts):
            # The tendon is not in the scan: take the insertion from the muscle's Z-Anatomy attachment
            # region on the insertion bone (the one nearest the muscle), snapped to the bone.
            on_insertion = [region for region in atlas_regions if region["bone"] in insertion]
            if on_insertion:
                region = min(on_insertion, key=lambda item: _muscle_gap(points, item["point"]))
                bone = region["bone"]
                fallbacks[bone] = _snap(bones[bone], region["point"])
                fallback_reason = ""
                fallback_source = "atlas_region"
                notes.append(f"no contact on {bone}: insertion from the Z-Anatomy region {region['muscle']} {region['kind']}{region['index']}")
        if config["pattern"] == "converge" and insertion and not any(contact["bone"] in insertion for contact in contacts) and not fallbacks:
            if "fallback" in config:
                atlas_bone, landmark = config["fallback"]
                try:
                    resolver = resolver or landmark_resolver()
                    bone, point = _resolve_point(resolver, atlas_bone, landmark, names.SIDE_TO_ATLAS.get(side, "M"))
                    fallbacks[bone] = point
                    fallback_reason = f"insertion from the atlas landmark {landmark}: the tendon is not in the scan"
                    notes.append(f"no contact on {bone}: insertion taken from the atlas landmark {landmark}")
                except (KeyError, ValueError) as error:
                    notes.append(f"atlas fallback failed: {error}")
            if not fallbacks:
                bone = insertion[0]
                distances = geometry.field_distance(bones[bone]["field"], bones[bone]["matrix_inverse"], points)
                nearest = points[int(np.argmin(distances))]
                fallbacks[bone] = geometry.snap_to_surface(bones[bone]["field"], bones[bone]["matrix"], bones[bone]["matrix_inverse"], nearest[None])[0]
                fallback_reason = f"insertion is the {bone} point nearest the muscle: no contact patch (tendon not in the scan)"
                notes.append(f"no contact on {bone}: insertion is its point nearest the muscle ({distances.min() * units:.0f} mm away)")
        off_insertion = [region for region in atlas_regions if region["bone"] not in insertion]
        if config.get("atlas_origins") and off_insertion:
            have = {contact["bone"] for contact in contacts}
            for region in off_insertion:
                if region["bone"] not in have:
                    contacts.append({"bone": region["bone"], "point": _snap(bones[region["bone"]], region["point"]), "count": 0,
                                     "spread": 0.0, "source": "atlas_region"})
            notes.append("origins above the scan from the Z-Anatomy regions")
        if config["pattern"] == "converge" and off_insertion and not any(contact["bone"] not in insertion for contact in contacts):
            # no origin patch either: the Z-Anatomy origin regions (sternocleidomastoid on the sternum
            # and clavicle, rectus abdominis on the ribs ...) give one string each
            for region in off_insertion:
                contacts.append({"bone": region["bone"], "point": _snap(bones[region["bone"]], region["point"]), "count": 0,
                                 "spread": 0.0, "source": "atlas_region"})
            notes.append(f"no origin patch: {len(off_insertion)} origins from the Z-Anatomy regions")
        if config["pattern"] == "converge" and config.get("origin_fallback", True) and not any(contact["bone"] not in insertion for contact in contacts):
            origin = _origin_from_muscle_end(points, bones, insertion, contacts, fallbacks, units)
            if origin is not None:
                contacts.append(origin)
                notes.append(f"no origin patch: origin is {origin['bone']}'s point nearest the far end of the muscle ({origin['gap_mm']:.0f} mm away)")
        plans = geometry.muscle_string_plan(
            contacts, points, config["pattern"], insertion, config.get("fan", 2), unit=unit, fallbacks=fallbacks,
            fallback_reason=fallback_reason, fallback_source=fallback_source,
        )
        strings = []
        for index, plan in enumerate(plans):
            origin, end = plan["origin"], plan["insertion"]
            via = []
            for fraction, point in zip(plan["via_fractions"], plan["via"]):
                bone = origin["bone"] if fraction < 0.5 else end["bone"]
                if bone in bones:
                    distance = geometry.field_distance(bones[bone]["field"], bones[bone]["matrix_inverse"], point[None])[0]
                    if distance < 1.0 * unit:  # a via point inside bone would make the string cut through it
                        point = geometry.snap_to_surface(bones[bone]["field"], bones[bone]["matrix"], bones[bone]["matrix_inverse"], point[None], offset=2.0 * unit)[0]
                via.append({"bone": bone, "point_mm": _mm(point, units)})
            strings.append(
                {
                    "index": index,
                    "origin": {
                        "bone": origin["bone"],
                        "point_mm": _mm(origin["point"], units),
                        "contact_points": origin["count"],
                        "source": origin.get("source", "contact"),
                    },
                    "insertion": {
                        "bone": end["bone"],
                        "point_mm": _mm(end["point"], units),
                        "contact_points": end.get("count", 0),
                        "source": end.get("source", "contact"),
                    },
                    "via": via,
                    "length_mm": round(float(np.linalg.norm(end["point"] - origin["point"])) * units, 1),
                    "needs_review": plan["needs_review"]
                    + (["origin from the bone nearest the muscle's far end: no contact patch"] if origin.get("source") == "nearest_end" else []),
                }
            )
        muscles_out[name] = {
            "muscle": key,
            "side": side,
            "contact_mm": contact_mm,
            "group": config["group"],
            "pattern": config["pattern"],
            "insertion_bones": config["insertion"],
            "contacts": [
                {"bone": c["bone"], "point_mm": _mm(c["point"], units), "points": c["count"], "spread_mm": round(c["spread"] * units, 1)}
                for c in contacts
            ],
            "strings": strings,
            "notes": notes,
        }
        totals["muscles"] += 1
        totals["contacts"] += len(contacts)
        totals["strings"] += len(strings)
        totals["review"] += sum(1 for string in strings if string["needs_review"]) + (1 if notes else 0)
        if report is not None:
            report(f"{name}: {len(contacts)} patches, {len(strings)} strings" + (f"; {'; '.join(notes)}" if notes else ""))
    document = {
        "about": (
            "Muscle attachments of the CT scene, derived from where each muscle mesh lies within "
            f"{ATTACH_CONTACT_MM:g} mm of a bone (retried at 3.5 and 5 mm when too few patches; see contact_mm), clustered per bone ({ATTACH_CLUSTER_MM:g} mm). Points are "
            "millimetres in the CT world frame of the neutral pose. Edit strings here (move a point, delete a "
            "string, change a bone); Build Strings reads this file. Strings with needs_review entries end where "
            "the muscle belly ends because the tendon is not in the scan."
        ),
        "generated": date.today().isoformat(),
        "blend": bpy.data.filepath,
        "settings": {
            "contact_mm": ATTACH_CONTACT_MM,
            "contact_tiers_mm": list(ATTACH_CONTACT_TIERS_MM),
            "cluster_mm": ATTACH_CLUSTER_MM,
            "min_points": ATTACH_MIN_POINTS,
            "muscle_samples": MUSCLE_SAMPLE_POINTS,
        },
        "totals": totals,
        "muscles": muscles_out,
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=1)
    return path, totals


ATLAS_STRINGS_FILE = "atlas_strings_ct.json"
ATLAS_LIGAMENT_MECHANICS = {"compliance": 0.3, "slack": 0.02, "mode": "tension"}
ATLAS_REVIEW_MM = 6.0  # an atlas end this far from the bone it snapped to is flagged


def merge_atlas_strings(scene, review_path=None, atlas_path=None, report=None):
    """Snap the mapped Z-Anatomy muscles and ligaments (tools/ct/map_atlas_strings.py) onto the bone
    surfaces and store them in the review JSON under "atlas_strings", with review flags."""
    review_path = review_path or default_attachments_path(scene)
    atlas_path = atlas_path or _cache_path(scene, ATLAS_STRINGS_FILE)
    if not os.path.exists(atlas_path):
        raise ValueError(f"No mapped atlas strings at {atlas_path}; run tools/ct/map_atlas_strings.py")
    with open(atlas_path, "r", encoding="utf-8") as handle:
        mapped = json.load(handle)
    with open(review_path, "r", encoding="utf-8") as handle:
        document = json.load(handle)
    units = _units(scene)
    bones = bone_geometry(scene)
    estimated = set(collection_meshes(names.COLLECTION_ESTIMATED))

    def snapped(end):
        if end["bone"] not in bones and end["bone"].endswith("_extension"):
            end = dict(end, bone=end["bone"][: -len("_extension")])  # the extension was joined into its bone
        bone = bones.get(end["bone"])
        point = np.array(end["point"], dtype=np.float64)
        flags = []
        if bone is None:
            return None
        gap = float(geometry.field_distance(bone["field"], bone["matrix_inverse"], point[None])[0]) * units
        surface = geometry.snap_to_surface(bone["field"], bone["matrix"], bone["matrix_inverse"], point[None])[0]
        if abs(gap) > ATLAS_REVIEW_MM:
            flags.append(f"atlas point {gap:.0f} mm from {end['bone']} before snapping")
        info = [f"on estimated bone {end['bone']}"] if end["bone"] in estimated else []
        return {"bone": end["bone"], "point_mm": _mm(surface, units), "atlas_bone": end.get("atlas_bone"), "flags": flags, "info": info}

    muscles, ligaments = [], []
    for entry in mapped["muscles"]:
        ends = [snapped(entry["origin"]), snapped(entry["insertion"])]
        if None in ends:
            continue
        muscles.append({"group": entry["group"], "muscle": entry["muscle"], "side": entry["side"], "origin": ends[0],
                        "insertion": ends[1], "needs_review": ends[0]["flags"] + ends[1]["flags"]})
    for entry in mapped["ligaments"]:
        ends = [snapped(end) for end in entry["ends"]]
        if None in ends:
            continue
        ligaments.append({"name": entry["name"], "side": entry["side"], "ends": ends,
                          "needs_review": ends[0]["flags"] + ends[1]["flags"]})
    document["atlas_strings"] = {
        "about": "Z-Anatomy (CC BY-SA 4.0) muscles and ligaments with an end on an estimated bone or on the pelvis, "
        "femurs, or shoulder girdle, carried by the per-bone atlas fits and snapped to the bone surface. "
        "Edit or delete entries here; Build Strings reads them.",
        "muscles": muscles,
        "ligaments": ligaments,
    }
    with open(review_path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=1)
    if report is not None:
        report(f"atlas strings: {len(muscles)} muscle strings, {len(ligaments)} ligaments merged into {review_path}")
    return len(muscles), len(ligaments)


def atlas_specs_from_json(path, units):
    """(muscle specs, ligament specs) from the review JSON's atlas_strings section."""
    with open(path, "r", encoding="utf-8") as handle:
        section = json.load(handle).get("atlas_strings")
    if not section:
        return [], []
    muscles, ligaments = [], []
    counts = {}
    for entry in section["muscles"]:
        counts[entry["group"]] = counts.get(entry["group"], 0) + 1
        muscles.append({
            "kind": "muscle", "muscle": entry["group"], "group": "atlas_limb",
            "label": f"{entry['group']} {counts[entry['group']]:02d}",
            "points": [(end["bone"], np.array(end["point_mm"], dtype=np.float64) / units) for end in (entry["origin"], entry["insertion"])],
            "review": bool(entry.get("needs_review")),
        })
    for entry in section["ligaments"]:
        ligaments.append({
            "kind": "ligament", "muscle": entry["name"], "group": "atlas_ligament", "label": entry["name"],
            "points": [(end["bone"], np.array(end["point_mm"], dtype=np.float64) / units) for end in entry["ends"]],
            **ATLAS_LIGAMENT_MECHANICS,
        })
    return muscles, ligaments


def muscle_specs_from_json(path, units):
    """String specs (see _draw_string) from the review JSON."""
    with open(path, "r", encoding="utf-8") as handle:
        document = json.load(handle)
    specs = []
    for name, muscle in document["muscles"].items():
        for string in muscle["strings"]:
            chain = [string["origin"]] + list(string.get("via", [])) + [string["insertion"]]
            specs.append(
                {
                    "kind": "muscle",
                    "muscle": name,
                    "group": muscle.get("group", "deep_back"),
                    "label": f"{name} {string['index'] + 1:02d}",
                    "points": [(point["bone"], np.array(point["point_mm"], dtype=np.float64) / units) for point in chain],
                    "review": bool(string.get("needs_review")),
                    # CT muscles already run through their own mesh's via points, which may lie
                    # farther than FOLLOW_BODY_MM from bone (the erector bulk): no follow rule.
                    "follow_body": False,
                }
            )
    return specs


# ---------------------------------------------------------------- ligaments, discs, ribs (phase 2)


def _mechanics(key):
    compliance, unilateral, slack = MECHANICS[key]
    mode = "compression" if key == "disc_strut" else ("tension" if unilateral else "both")
    return {"compliance": compliance, "slack": slack, "mode": mode}


def _cervical_levels():
    """C1 ... C7, from the first cervical vertebra present (estimated C1-C5 included) down."""
    bones = bone_objects()
    levels = [f"C{level}" for level in range(1, 8) if f"vertebrae_C{level}" in bones]
    return tuple(f"C{level}" for level in range(int(levels[0][1:]), 8)) if levels else ("C6", "C7")


def ligament_specs(scene, report=None):
    """Atlas ligament, costal, and cartilage strings resolved on the CT bones."""
    resolver = landmark_resolver()
    # The scan has disc meshes from C7-T1 down; the estimated neck gets landmark disc springs
    # (C1-C2 is the atlanto-axial joint, no disc).
    cervical = [level for level in _cervical_levels() if level != "C1"]
    neck_discs = disc_strings(segments=[(upper, lower, "vertebra") for upper, lower in zip(cervical, cervical[1:])])
    atlas_entries = (
        neck_discs
        + spinal_ligament_strings(vertebrae=_cervical_levels() + ATLAS_SPINE)
        + pelvic_ligament_strings()
        + costal_ligament_strings()
        + costal_cartilage_strings()
    )
    specs = []
    skipped = []
    for entry in atlas_entries:
        try:
            points = []
            for point in entry["points"]:
                side = point[2] if len(point) > 2 else entry["side"]
                points.append(_resolve_point(resolver, point[0], point[1], side))
        except (KeyError, ValueError, IndexError) as error:
            skipped.append(f"{entry['label']} {entry['side']} {entry['name']}: {error}")
            continue
        side = "" if entry["side"] == "M" else f" {entry['side']}"
        specs.append(
            {
                "kind": entry.get("kind", "ligament"),
                "muscle": entry["muscle"],
                "group": entry["group"],
                "label": f"{entry['label']}{side} {entry['name']}",
                "atlas_label": entry["label"],
                "side": entry["side"],
                "points": points,
                "compliance": entry["compliance"],
                "slack": entry["slack"],
                "mode": entry["mode"],
            }
        )
    if report is not None and skipped:
        report(f"{len(skipped)} atlas strings skipped (bone missing in the CT scene or empty landmark band)")
    return specs, skipped


def _frame(scene):
    bones = bone_objects()

    def centroid(name):
        obj = bones[name]
        return geometry.transform_points(neutral_matrix(obj), proxy_geometry(obj, scene)[0]).mean(axis=0)

    return geometry.body_frame(centroid("sacrum"), centroid("vertebrae_T1"), centroid("femur_right"), centroid("femur_left"))


def disc_specs(scene, report=None):
    """Spring patterns (nucleus, strut, 6 rim springs, 12 oblique fibers) from the disc meshes."""
    units = _units(scene)
    anterior, _left, _superior = _frame(scene)
    discs = collection_meshes(names.COLLECTION_DISCS)
    specs = []
    patterns = {}
    for disc_name, disc in sorted(discs.items()):
        neighbors = names.disc_neighbors(disc_name)
        if neighbors is None:
            continue
        upper_name, lower_name = neighbors
        bones = bone_geometry(scene, {upper_name, lower_name})
        if upper_name not in bones or lower_name not in bones:
            if report is not None:
                report(f"{disc_name}: missing {upper_name} or {lower_name}")
            continue
        points = geometry.transform_points(neutral_matrix(disc), local_vertices(disc))
        try:
            pattern = geometry.disc_pattern(points, bones[upper_name], bones[lower_name], anterior, DISC_BAND_MM / units)
        except ValueError as error:
            if report is not None:
                report(f"{disc_name}: {error}")
            continue
        patterns[disc_name] = (upper_name, lower_name, pattern)
        label = disc_name.replace("disc_", "Disc ").replace("_", "-")

        def add(group, mechanics, name, a, b):
            specs.append(
                {
                    "kind": "disc",
                    "muscle": f"{disc_name}_{group}",
                    "group": group,
                    "label": f"{label} {name}",
                    "points": [(upper_name, a), (lower_name, b)],
                    **_mechanics(mechanics),
                }
            )

        add("disc_nucleus", "disc_nucleus", "nucleus", pattern["upper_center"], pattern["lower_center"])
        add("disc_strut", "disc_strut", "strut", pattern["upper_center"], pattern["lower_center"])
        ring = len(pattern["upper_rim"])
        for index in range(ring):
            add("disc_annulus", "disc_annulus", f"rim {index}", pattern["upper_rim"][index], pattern["lower_rim"][index])
            for step in (-1, 1):
                neighbor = (index + step) % ring
                add("disc_fibers", "disc_fibers", f"rim {index} -> {neighbor}", pattern["upper_rim"][index], pattern["lower_rim"][neighbor])
    return specs, patterns


# ---------------------------------------------------------------- drawing strings


def _material(name, color):
    material = bpy.data.materials.get(name)
    if material is None:
        material = bpy.data.materials.new(name)
    material.diffuse_color = color
    return material


def _spec_color(spec):
    if spec["kind"] == "muscle":
        return GROUP_COLORS.get(spec["group"], (0.85, 0.2, 0.2, 1.0))
    if spec["kind"] == "disc":
        return DISC_COLOR
    if spec["group"] == "costal_cartilage":
        return CARTILAGE_COLOR
    return LIGAMENT_COLOR


def _string_collection(name, scene):
    collection = bpy.data.collections.get(name)
    if collection is not None:
        for obj in list(collection.objects):
            data = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if data is not None and data.users == 0:
                bpy.data.curves.remove(data)
    else:
        collection = bpy.data.collections.new(name)
        scene.collection.children.link(collection)
    return collection


def _draw_string(collection, spec, scene, bones):
    """A poly curve through the spec's points, each hooked to its bone so it follows the rig."""
    units = _units(scene)
    curve = bpy.data.curves.new(spec["label"], type="CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = (0.6 if spec["kind"] == "muscle" else 0.4) / units
    curve.bevel_resolution = 1
    spline = curve.splines.new("POLY")
    spline.points.add(len(spec["points"]) - 1)
    for point, (bone, neutral_point) in zip(spline.points, spec["points"]):
        obj = bones.get(bone)
        world = neutral_point
        if obj is not None:
            # Bones may not sit at neutral; carry the neutral point along with its bone.
            delta = _np_matrix(obj.matrix_world) @ np.linalg.inv(neutral_matrix(obj))
            world = geometry.transform_points(delta, neutral_point[None])[0]
        point.co = (*world, 1.0)
    obj = bpy.data.objects.new(spec["label"], curve)
    collection.objects.link(obj)
    material = _material(f"Biomechanics CT {spec['kind']} {spec['group']}", _spec_color(spec))
    curve.materials.append(material)
    obj.color = material.diffuse_color
    for index, (bone, _point) in enumerate(spec["points"]):
        bone_obj = bones.get(bone)
        if bone_obj is None:
            continue
        hook = obj.modifiers.new(f"Hook {bone}", "HOOK")
        hook.object = bone_obj
        hook.vertex_indices_set([index])
        hook.matrix_inverse = bone_obj.matrix_world.inverted()
    stored = {key: spec[key] for key in ("kind", "muscle", "group", "label", "atlas_label", "side", "compliance", "slack", "mode") if key in spec}
    stored["points"] = [[bone, _mm(point, units)] for bone, point in spec["points"]]
    obj[STRING_PROPERTY] = json.dumps(stored)
    return obj


WRAP_CLEARANCE_MM = 2.5  # a string closer than this to a bone it does not attach to there gets a via point
WRAP_SAMPLES = 40
WRAP_MAX_VIAS = 6
FOLLOW_BODY_MM = 14.0  # every string sample stays within this of some bone ...
FOLLOW_OFFSET_MM = 5.0  # ... else it gets a via point this far off the nearest bone


# Retinaculum pulleys: long tendons to the foot and hand turn at the ankle and wrist instead of
# cutting straight across. (name words, pulley bone stem, direction in the atlas frame before
# the side's mirror: x = lateral, y = posterior, z = up; the atlas stands in anatomical position)
PULLEYS = (
    ("foot", ("flexor", "tibialis posterior"), "tibia", (-0.6, 0.8, 0.0)),  # behind the medial malleolus
    ("foot", ("fibularis longus", "fibularis brevis"), "fibula", (0.6, 0.8, 0.0)),  # behind the lateral malleolus
    ("foot", ("extensor", "tibialis anterior", "fibularis tertius"), "tibia", (0.2, -1.0, 0.0)),  # front of the ankle
    ("hand", ("flexor", "palmaris", "pronator"), "radius", (0.0, -1.0, 0.0)),  # palmar wrist
    ("hand", ("extensor", "abductor pollicis longus"), "radius", (0.0, 1.0, 0.0)),  # dorsal wrist
)
PULLEY_DISTAL_FRACTION = 0.12
PULLEY_LIFT_MM = 3.0


def _pulley_point(bone_obj, direction_atlas, side, units):
    """Point just off the distal end of a long bone, toward an anatomical direction (atlas frame)."""
    fit = bone_obj.get(FIT_PROPERTY)
    vertices = geometry.transform_points(neutral_matrix(bone_obj), local_vertices(bone_obj))
    if fit:
        matrix = np.array(list(fit), dtype=np.float64).reshape(4, 4)
        rotation = matrix[:3, :3] / np.cbrt(abs(np.linalg.det(matrix[:3, :3])))
    else:
        rotation = np.eye(3)
    lateral = 1.0 if side == "left" else -1.0  # atlas +x is the patient's left
    direction = np.array([direction_atlas[0] * lateral, direction_atlas[1], direction_atlas[2]])
    direction = rotation @ (direction / np.linalg.norm(direction))
    up = rotation @ np.array([0.0, 0.0, 1.0])
    height = vertices @ up
    distal = vertices[height <= np.quantile(height, PULLEY_DISTAL_FRACTION)]
    point = distal[int(np.argmax(distal @ direction))]
    return point + direction * (PULLEY_LIFT_MM / units)


def add_pulleys(specs, units, report=None):
    """Insert a retinaculum via point for each long foot or hand tendon (see PULLEYS)."""
    bones = bone_objects()
    cache = {}
    added = 0
    for spec in specs:
        if spec.get("kind") != "muscle" or len(spec["points"]) != 2:
            continue
        (origin_bone, _o), (insertion_bone, _i) = spec["points"]
        name = spec["muscle"].replace("_", " ")
        side = "left" if spec["muscle"].endswith("_left") else "right"
        for target, words, stem, direction in PULLEYS:
            if not insertion_bone.startswith(target) or not any(word in name for word in words):
                continue
            pulley_bone = f"{stem}_{side}"
            if pulley_bone not in bones or origin_bone == insertion_bone or origin_bone.startswith(target):
                break
            key = (pulley_bone, direction)
            if key not in cache:
                cache[key] = _pulley_point(bones[pulley_bone], direction, side, units)
            spec["points"] = [spec["points"][0], (pulley_bone, cache[key]), spec["points"][1]]
            added += 1
            break
    if report is not None:
        report(f"added {added} ankle and wrist pulleys")
    return added


def _region(bone):
    """Body region of a bone: the arm or leg of a side, the head and neck, or the trunk."""
    for stem in ("clavicula", "scapula", "humerus", "radius", "ulna", "hand"):
        if bone.startswith(stem + "_"):
            return "arm_" + ("left" if "left" in bone else "right")
    for stem in ("femur", "patella", "tibia", "fibula", "foot"):
        if bone.startswith(stem + "_"):
            return "leg_" + ("left" if "left" in bone else "right")
    if bone in ("skull", "mandible", "hyoid") or bone.startswith("vertebrae_C"):
        return "head"
    return "trunk"


def route_bones(spec, bones):
    """Bones a string may wrap or hug: those of the regions its own attachments are in.

    A raised arm passes close to the head, and without this a biceps string got a via point
    on the skull.
    """
    regions = {_region(bone) for bone, _point in spec["points"]}
    return {name: bone for name, bone in bones.items() if _region(name) in regions}


def wrap_specs(specs, bones, units, report=None):
    """Route strings around bones: wherever a segment passes through (or within WRAP_CLEARANCE_MM
    of) a bone, insert a via point on that bone's surface, lifted to the clearance, and check the
    two new segments again (up to WRAP_MAX_VIAS per string).

    A via point rides on the bone it wraps, as a tendon running behind the medial malleolus or
    over the femoral condyles does, so the muscle's pull also presses on that bone. Samples
    near a segment's own ends are ignored on the end's bone (the string attaches there).
    """
    clearance = WRAP_CLEARANCE_MM / units
    end_skip = 6.0 / units
    all_boxes = {name: (bone["points"].min(axis=0) - clearance, bone["points"].max(axis=0) + clearance) for name, bone in bones.items()}
    boxes = all_boxes

    def worst_hit(bone_a, a, bone_b, b):
        t = np.linspace(0.0, 1.0, WRAP_SAMPLES)[1:-1]
        samples = a[None] + t[:, None] * (b - a)[None]
        length = float(np.linalg.norm(b - a))
        best = None
        for name, (low, high) in boxes.items():
            inside_box = np.all((samples >= low) & (samples <= high), axis=1)
            if not inside_box.any():
                continue
            distances = np.full(len(samples), np.inf)
            distances[inside_box] = geometry.field_distance(bones[name]["field"], bones[name]["matrix_inverse"], samples[inside_box])
            if name == bone_a:
                distances[t * length < end_skip] = np.inf
            if name == bone_b:
                distances[(1.0 - t) * length < end_skip] = np.inf
            index = int(np.argmin(distances))
            if distances[index] < clearance and (best is None or distances[index] < best[0]):
                best = (float(distances[index]), name, samples[index])
        return best

    follow = FOLLOW_BODY_MM / units

    def farthest_gap(a, b):
        """The sample of a segment farthest from every bone, when it is more than FOLLOW_BODY_MM away."""
        t = np.linspace(0.0, 1.0, WRAP_SAMPLES)[1:-1]
        samples = a[None] + t[:, None] * (b - a)[None]
        nearest = np.full(len(samples), np.inf)
        owner = np.full(len(samples), "", dtype=object)
        for name, (low, high) in boxes.items():
            near_box = np.all((samples >= low - follow) & (samples <= high + follow), axis=1)
            if not near_box.any():
                continue
            distances = np.full(len(samples), np.inf)
            distances[near_box] = geometry.field_distance(bones[name]["field"], bones[name]["matrix_inverse"], samples[near_box])
            closer = distances < nearest
            nearest[closer] = distances[closer]
            owner[closer] = name
        index = int(np.argmax(nearest))
        if nearest[index] <= follow or not owner[index]:
            return None
        return owner[index], samples[index]

    wrapped = 0
    for spec in specs:
        if spec.get("kind") != "muscle":
            continue
        boxes = {name: all_boxes[name] for name in route_bones(spec, bones)}
        points = list(spec["points"])
        added = 0
        segment = 0
        while segment < len(points) - 1 and added < WRAP_MAX_VIAS:
            (bone_a, a), (bone_b, b) = points[segment], points[segment + 1]
            hit = worst_hit(bone_a, a, bone_b, b)
            if hit is not None:
                _distance, name, sample = hit
                bone = bones[name]
                via = geometry.snap_to_surface(bone["field"], bone["matrix"], bone["matrix_inverse"], sample[None], offset=clearance * 1.2)[0]
            else:
                # A muscle lies on its bones: a segment that strays more than FOLLOW_BODY_MM from every
                # bone (across the front of a joint, through empty space) is pulled to FOLLOW_OFFSET_MM
                # off the bone nearest to its farthest point.
                gap = farthest_gap(a, b) if spec.get("follow_body") == "wrap" else None  # string_routing.hug_specs does this pass
                if gap is None:
                    segment += 1
                    continue
                name, sample = gap
                bone = bones[name]
                via = geometry.snap_to_surface(bone["field"], bone["matrix"], bone["matrix_inverse"], sample[None], offset=FOLLOW_OFFSET_MM / units)[0]
            points.insert(segment + 1, (name, via))
            added += 1
        if added:
            spec["points"] = points
            spec["wrapped"] = added
            wrapped += 1
    if report is not None:
        report(f"wrapped {wrapped} muscle strings around bones")
    return wrapped


def build_strings(scene, attachments_path=None, report=None):
    """Draw muscle strings (from the review JSON), ligaments, cartilage, and disc springs."""
    if _link is not None:
        stop_solver(restore=False)
    reset_to_neutral()
    bpy.context.view_layer.update()
    units = _units(scene)
    path = attachments_path or default_attachments_path(scene)
    if not os.path.exists(path):
        derive_muscle_attachments(scene, path, report=report)
    muscles = muscle_specs_from_json(path, units)
    ligaments, skipped = ligament_specs(scene, report=report)
    atlas_muscles, atlas_ligaments = atlas_specs_from_json(path, units)
    muscles += atlas_muscles
    ligaments += atlas_ligaments
    add_pulleys(muscles, units, report=report)
    geometry_now = bone_geometry(scene)
    wrap_specs(muscles, geometry_now, units, report=report)
    from .string_routing import hug_specs

    # Strings that leave the body get via points along the nearest bone (CT-mesh muscles keep
    # the path through their own mesh).
    ct_mesh_muscles = {spec["muscle"] for spec in muscles if spec.get("follow_body") is False}
    hugged = 0
    for spec in muscles:
        # one string at a time, so each only hugs bones of its own regions (route_bones)
        hugged += hug_specs([spec], route_bones(spec, geometry_now), units, skip_muscles=ct_mesh_muscles)
    if report is not None:
        report(f"pulled {hugged} muscle strings onto the body")
    discs, _patterns = disc_specs(scene, report=report)
    bones = dict(bone_objects())
    counts = {}
    for collection_name, specs in (
        (COLLECTION_MUSCLE_STRINGS, muscles),
        (COLLECTION_LIGAMENTS, ligaments),
        (COLLECTION_DISC_SPRINGS, discs),
    ):
        collection = _string_collection(collection_name, scene)
        for spec in specs:
            if len(spec["points"]) >= 2:
                _draw_string(collection, spec, scene, bones)
        counts[collection_name] = len(collection.objects)
    return counts, skipped


def string_specs(scene):
    """String specs read back from the drawn curves (hand-deleted strings drop out)."""
    units = _units(scene)
    specs = []
    for collection_name in STRING_COLLECTIONS:
        collection = bpy.data.collections.get(collection_name)
        if collection is None:
            continue
        for obj in collection.objects:
            raw = obj.get(STRING_PROPERTY)
            if not raw:
                continue
            spec = json.loads(raw)
            spec["points"] = [(bone, np.array(point, dtype=np.float64) / units) for bone, point in spec["points"]]
            specs.append(spec)
    return specs


def string_counts():
    counts = {}
    for collection_name in STRING_COLLECTIONS:
        collection = bpy.data.collections.get(collection_name)
        counts[collection_name] = len(collection.objects) if collection is not None else 0
    return counts


# ---------------------------------------------------------------- chain package


def rig_plan(scene):
    """The topology plan (ct_topology) for the bones present and the scene's base choice."""
    from . import ct_topology

    bones = bone_objects()
    base = getattr(scene, "biomechanics_ct_base", "none")
    try:
        return ct_topology.plan(bones.keys(), base=base)
    except ValueError:
        return ct_topology.plan(bones.keys(), base="none")


def _body_names(scene):
    plan = rig_plan(scene)
    fixed = list(plan["fixed"])
    free = [name for name in plan["bodies"] if name not in fixed]
    return fixed, free


JOINT_SAMPLE_RADIUS_MM = 15.0
RIB_CONTACT_MARGIN_MM = -1.0
MIN_BODY_RADIUS_MM = 25.0
MIN_LIGAMENT_REST_MM = 3.0


def _joint_samples(points, distances, units, count=COLLISION_SAMPLES):
    """COLLISION_SAMPLES probes of one bone for one pair: those within JOINT_SAMPLE_RADIUS_MM of the
    other bone first (evenly thinned), topped up from the rest of the bone."""
    near = np.flatnonzero(distances * units <= JOINT_SAMPLE_RADIUS_MM)
    far = np.flatnonzero(distances * units > JOINT_SAMPLE_RADIUS_MM)
    rng = np.random.default_rng(7)
    if len(near) >= count:
        chosen = rng.choice(near, count, replace=False)
    else:
        chosen = np.concatenate((near, rng.choice(far, min(len(far), count - len(near)), replace=False)))
    return points[chosen]


WELD_SPREAD_MM = 15.0
PASSIVE_TONE_COMPLIANCE = 20000.0
TRUNK = re.compile(r"^(vertebrae_|rib_|sternum$|sacrum$|hip_)")
# Warm-started ligament forces without contact memory kept the full-body chain creeping
# (bones 15 mm and ligaments 80 % past rest after 250 solves); without warm start the same
# pulls settle in tens of solves. Gravity is off, so there is no steady load to carry over.
CT_WARM_START = 0.0


LIMB_JOINT_NAMES = ("knee", "tibiofibular", "ankle", "elbow", "radioulnar", "wrist")


def _joined(plan, a, b):
    """True when a ball joint or weld holds the pair, so its contact pair is dropped.

    Limb joints (ct_topology.LIMB_BALL_JOINTS: knee, elbow, ...) keep their contact pair: it
    stops the bones overlapping when the joint bends, and it was tested that way.
    """
    pair = {a, b}
    for joint in plan["joints"]:
        if {joint["a"], joint["b"]} == pair:
            return not joint["name"].startswith(LIMB_JOINT_NAMES)
    return any(set(weld) == pair for weld in plan.get("welds", []))


def _ligament_centers(scene):
    """Mean neutral point of every ligament label's attachments, keyed (atlas label, side)."""
    groups = {}
    for spec in string_specs(scene):
        if spec.get("kind") == "ligament" and spec.get("atlas_label"):
            for _bone, point in spec["points"]:
                groups.setdefault((spec["atlas_label"], spec.get("side", "M")), []).append(point)
    return {key: np.mean(points, axis=0) for key, points in groups.items()}


def _joint_constraints(scene, plan, order, index_of, neutral, centers, bones, units):
    """Zero-length near-rigid links: ball joints (ct_topology) and three-point welds of extensions."""
    from . import ct_topology

    rows, labels = [], []
    world = {}

    def points(name):
        if name not in world:
            world[name] = geometry.transform_points(neutral[name], proxy_geometry(bones[name], scene)[0])
        return world[name]

    def local(name, point):
        matrix = neutral[name]
        return matrix[:3, :3].T @ (point - matrix[:3, 3]) - centers[name]

    def link(a, b, point, label):
        if a not in index_of or b not in index_of:
            return
        rows.append((index_of[a], index_of[b], local(a, point), local(b, point), 0.0, ct_topology.JOINT_COMPLIANCE, 0.0, 0))
        labels.append(label)

    ligament_centers = _ligament_centers(scene)
    report = []
    for joint in plan["joints"]:
        if joint["a"] not in index_of or joint["b"] not in index_of:
            continue
        distances = None
        if joint["method"] == "sphere_fit":
            other = joint["a"] if joint["fit"] == joint["b"] else joint["b"]
            field = bone_field(bones[other], scene)
            distances = {joint["fit"]: geometry.field_distance(field, np.linalg.inv(neutral[other]), points(joint["fit"]))}
        center, info = ct_topology.joint_center(
            joint, {joint["a"]: points(joint["a"]), joint["b"]: points(joint["b"])}, distances, ligament_centers, units_per_mm=1.0 / units
        )
        link(joint["a"], joint["b"], center, f"joint {joint['name']}")
        report.append(f"{joint['name']}: {info['method']}" + (f" r={info['radius'] * units:.1f} mm" if "radius" in info else ""))
    for bone, extension in plan.get("welds", []):
        if bone not in index_of or extension not in index_of:
            continue
        # Three non-collinear zero-length links across the overlap make the pair one rigid piece.
        field = bone_field(bones[bone], scene)
        ext_points = points(extension)
        near = ext_points[geometry.field_distance(field, np.linalg.inv(neutral[bone]), ext_points) <= 6.0 / units]
        if len(near) < 3:
            near = ext_points
        center = near.mean(axis=0)
        _u, _s, vt = np.linalg.svd(ext_points - ext_points.mean(axis=0), full_matrices=False)
        spread = WELD_SPREAD_MM / units
        for offset in (np.zeros(3), vt[1] * spread, vt[2] * spread + vt[0] * spread):
            link(bone, extension, center + offset, f"weld {extension}")
    print("Biomechanics CT joints: " + "; ".join(report))
    return rows, labels


def _holds(scene, plan, index_of, fixed):
    """The anchor's hold, plus a very soft hold toward the start pose on every other free body.

    Passive tone: with nothing fixed, bones that only muscles hold in place (the scapulae,
    the limbs) otherwise drift under any pull. Compliance biomechanics_ct_passive_tone
    (0 turns it off); the anchor keeps its own, stiffer hold.
    """
    holds = []
    anchor = plan.get("anchor")
    if anchor and anchor in index_of:
        holds.append({"body": index_of[anchor], **plan["anchor_hold"]})
    tone = getattr(scene, "biomechanics_ct_passive_tone", PASSIVE_TONE_COMPLIANCE)
    if tone > 0.0:
        for name, index in index_of.items():
            # The trunk (spine, ribs, sternum, pelvis) is held by its ligaments, discs, and joints;
            # a hold there locked the spine (0.1 deg per vertebra under full erector spinae).
            if name != anchor and name not in fixed and not TRUNK.match(name):
                holds.append({"body": index, "position_compliance": tone, "rotation_compliance": tone})
    return holds


def build_package(scene, directory):
    """Export bodies, constraints, muscles, and contact pairs of the CT rig as a chain package."""
    units = _units(scene)
    bones = bone_objects()
    plan = rig_plan(scene)
    fixed, free = _body_names(scene)
    order = fixed + free
    followers = dict(plan["followers"])
    index_of = {name: index for index, name in enumerate(order)}
    centers, neutral, positions, quaternions, radii, field_paths = {}, {}, [], [], [], {}
    from .chain_solver import matrix_to_quat

    for name in order:
        obj = bones[name]
        vertices, _triangles = proxy_geometry(obj, scene)
        center = vertices.mean(axis=0)
        centers[name] = center
        neutral[name] = neutral_matrix(obj)
        current = _np_matrix(obj.matrix_world)
        positions.append(current[:3, :3] @ center + current[:3, 3])
        quaternions.append(matrix_to_quat(current[:3, :3]))
        # A partial mesh (C6 is cut by the scan) would get a tiny radius and a huge inverse
        # inertia that lets any pull spin it; no body is treated as smaller than a vertebra.
        radii.append(max(float(np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0))) / 2.0, MIN_BODY_RADIUS_MM / units))
        field_paths[str(index_of[name])] = field_path(obj, scene)
        if not os.path.exists(field_paths[str(index_of[name])]):
            raise ValueError(f"No collision field for {name}; precompute fields first")

    def attach(bone, neutral_point):
        """(body index, body-local offset) for a point on `bone`; followers ride on their leader."""
        body = bone if bone in index_of else followers.get(bone)
        if body is None or body not in index_of:
            return None
        # A follower sits rigidly on its leader, so its neutral point is expressed in the leader's frame.
        matrix = neutral[body]
        local = matrix[:3, :3].T @ (neutral_point - matrix[:3, 3]) - centers[body]
        return index_of[body], local

    c_rows, c_names = [], []
    m_rows, m_names, groups = [], [], []
    group_index = {}
    # Muscle Strength is the pull of a whole muscle at full activation, shared by its strings,
    # so a muscle drawn with 66 strings does not pull 66 times harder than one with 2.
    strings_per_muscle = {}
    for spec in string_specs(scene):
        if spec["kind"] == "muscle":
            strings_per_muscle[spec["muscle"]] = strings_per_muscle.get(spec["muscle"], 0) + max(len(spec["points"]) - 1, 1)
    for spec in string_specs(scene):
        strength = scene.biomechanics_ct_muscle_strength_mm / units / max(strings_per_muscle.get(spec["muscle"], 1), 1)
        attached = [attach(bone, point) for bone, point in spec["points"]]
        if any(item is None for item in attached):
            continue
        for (a, local_a), (b, local_b), (_bone_a, point_a), (_bone_b, point_b) in zip(attached, attached[1:], spec["points"], spec["points"][1:]):
            if a == b or (order[a] in fixed and order[b] in fixed):
                continue
            if spec["kind"] == "muscle":
                group = group_index.setdefault(spec["muscle"], len(groups))
                if group == len(groups):
                    groups.append(spec["muscle"])
                m_rows.append((a, b, local_a, local_b, group, strength, float(np.linalg.norm(point_b - point_a))))
                m_names.append(spec["label"])
            else:
                rest = float(np.linalg.norm(point_b - point_a))
                mode = spec.get("mode", "tension")
                if mode == "tension":
                    # Landmarks that land almost on each other (some costotransverse pairs, 0.5 mm)
                    # make a ligament that reports 1000 % strain for a 5 mm move; give it the slack
                    # of a short real ligament instead.
                    rest = max(rest, MIN_LIGAMENT_REST_MM / units)
                c_rows.append((a, b, local_a, local_b, rest, spec.get("compliance", 0.5), spec.get("slack", 0.0), {"both": 0, "tension": 1, "compression": 2}[mode]))
                c_names.append(spec["label"])

    joint_rows, joint_names = _joint_constraints(scene, plan, order, index_of, neutral, centers, bones, units)
    c_rows += joint_rows
    c_names += joint_names

    margin = scene.biomechanics_chain_margin_mm / units
    pairs, pair_margins = [], []
    pair_samples = {}
    proxies = {}
    for a_name, b_name, _gap in contact_pairs(scene):
        if a_name not in index_of or b_name not in index_of or (a_name in fixed and b_name in fixed):
            continue
        if _joined(plan, a_name, b_name):
            continue  # a ball joint or weld holds this pair; contact would fight it
        a, b = index_of[a_name], index_of[b_name]
        for name in (a_name, b_name):
            if name not in proxies:
                proxies[name] = geometry.transform_points(neutral[name], proxy_geometry(bones[name], scene)[0])
        field_a, field_b = bone_field(bones[a_name], scene), bone_field(bones[b_name], scene)
        inverse_a, inverse_b = np.linalg.inv(neutral[a_name]), np.linalg.inv(neutral[b_name])
        # Samples concentrate where the two bones meet: a long rib gets its probes at its head,
        # not spread along its shaft where the vertebra can never reach.
        world_a = _joint_samples(proxies[a_name], geometry.field_distance(field_b, inverse_b, proxies[a_name]), units)
        world_b = _joint_samples(proxies[b_name], geometry.field_distance(field_a, inverse_a, proxies[b_name]), units)
        # Bones that already touch at rest keep their rest clearance instead of being pushed apart.
        clearance = min(
            float(geometry.field_distance(field_b, inverse_b, world_a).min()),
            float(geometry.field_distance(field_a, inverse_a, world_b).min()),
        )
        index = len(pairs)
        pair_samples[f"pair_samples_a_{index}"] = geometry.transform_points(inverse_a, world_a) - centers[a_name]
        pair_samples[f"pair_samples_b_{index}"] = geometry.transform_points(inverse_b, world_b) - centers[b_name]
        pairs.append((a, b))
        pair_margin = min(margin, max(clearance - 0.01 / units, -20.0 / units))
        if "rib_" in a_name or "rib_" in b_name:
            # A rib head turns inside its facets; contact that engages before the bones meet
            # fights the costal ligaments and throws the cage off (tested with rectus abdominis).
            pair_margin = min(pair_margin, RIB_CONTACT_MARGIN_MM / units)
        pair_margins.append(pair_margin)

    meta = {
        "bodies": order,
        "chain": free,
        "base": "pelvis",
        "top": free[-1] if free else "",
        "units_per_mm": 1.0 / units,
        "iterations": scene.biomechanics_chain_iterations,
        "substeps": scene.biomechanics_chain_substeps,
        "gravity": [0.0, 0.0, 0.0],
        "constraint_names": c_names,
        "muscle_names": m_names,
        "muscle_groups": [[group, ""] for group in groups],
        "muscle_group_labels": groups,
        "field_paths": field_paths,
        "holds": _holds(scene, plan, index_of, fixed),
        "rig_base": plan["base"],
        "warm_start": CT_WARM_START,
        "joints": [joint["name"] for joint in plan["joints"]] + [f"weld {a}" for a, _b in plan.get("welds", [])],
        "scene": "ct",
    }

    def column(rows, index, dtype=np.float64, width=None):
        if not rows:
            return np.zeros((0, width) if width else (0,), dtype=dtype)
        return np.array([row[index] for row in rows], dtype=dtype)

    arrays = {
        "body_position": np.array(positions),
        "body_quaternion": np.array(quaternions),
        "body_mass": np.ones(len(order)),
        "body_radius": np.array(radii),
        "body_fixed": np.array([name in fixed for name in order]),
        "body_center": np.array([centers[name] for name in order]),
        "c_a": column(c_rows, 0, np.int64),
        "c_b": column(c_rows, 1, np.int64),
        "c_local_a": column(c_rows, 2, width=3),
        "c_local_b": column(c_rows, 3, width=3),
        "c_rest": column(c_rows, 4),
        "c_compliance": column(c_rows, 5),
        "c_slack": column(c_rows, 6),
        "c_mode": column(c_rows, 7, np.int64),
        "m_a": column(m_rows, 0, np.int64),
        "m_b": column(m_rows, 1, np.int64),
        "m_local_a": column(m_rows, 2, width=3),
        "m_local_b": column(m_rows, 3, width=3),
        "m_group": column(m_rows, 4, np.int64),
        "m_strength": column(m_rows, 5),
        "m_rest": column(m_rows, 6),
        "pair_a": np.array([a for a, _b in pairs], dtype=np.int64),
        "pair_b": np.array([b for _a, b in pairs], dtype=np.int64),
        "pair_margin": np.array(pair_margins),
    }
    arrays.update(pair_samples)
    save_package(directory, meta, arrays)
    return meta, arrays


# ---------------------------------------------------------------- disc deformation


def _disc_deformers(scene, patterns):
    deformers = {}
    for disc_name, (upper, lower, pattern) in patterns.items():
        disc = bpy.data.objects.get(disc_name)
        if disc is None:
            continue
        rest_world = geometry.transform_points(neutral_matrix(disc), local_vertices(disc) if disc.data.shape_keys is None else _basis_coordinates(disc))
        deformers[disc_name] = (upper, lower, geometry.DiscDeformer(rest_world, pattern["lower_center"], pattern["upper_center"]))
    return deformers


def _basis_coordinates(disc):
    basis = disc.data.shape_keys.reference_key
    coordinates = np.empty(len(basis.data) * 3, dtype=np.float32)
    basis.data.foreach_get("co", coordinates)
    return coordinates.reshape(-1, 3).astype(np.float64)


def _deform_key(disc):
    if disc.data.shape_keys is None:
        disc.shape_key_add(name="Basis", from_mix=False)
        disc[DEFORM_MARK] = True
    key = disc.data.shape_keys.key_blocks.get(DEFORM_KEY)
    if key is None:
        key = disc.shape_key_add(name=DEFORM_KEY, from_mix=False)
    key.value = 1.0
    return key


def clear_disc_deformation():
    """Return every disc to its rest shape by copying the Basis into the deform key.

    The keys stay: removing shape keys while the solver's 60 Hz writer and the Move Bones
    depsgraph handler are live frees IDs the depsgraph still holds, and Blender crashed on
    the next rebuild (stop with reset, start, click). remove_disc_deformation deletes them.
    """
    for disc in collection_meshes(names.COLLECTION_DISCS).values():
        keys = disc.data.shape_keys
        if keys is None:
            continue
        key = keys.key_blocks.get(DEFORM_KEY)
        if key is None:
            continue
        basis = np.empty(len(keys.reference_key.data) * 3, dtype=np.float32)
        keys.reference_key.data.foreach_get("co", basis)
        key.data.foreach_set("co", basis)
        disc.data.update()


def remove_disc_deformation():
    """Remove the deform shape keys the rig added (the Basis key too, when the rig created it)."""
    for disc in collection_meshes(names.COLLECTION_DISCS).values():
        keys = disc.data.shape_keys
        if keys is None:
            continue
        key = keys.key_blocks.get(DEFORM_KEY)
        if key is not None:
            disc.shape_key_remove(key)
        if disc.get(DEFORM_MARK) and disc.data.shape_keys is not None and len(disc.data.shape_keys.key_blocks) == 1:
            disc.shape_key_remove(disc.data.shape_keys.key_blocks[0])
            del disc[DEFORM_MARK]


# ---------------------------------------------------------------- solver process and 60 Hz writer


def solver_python(scene):
    configured = bpy.path.abspath(scene.biomechanics_ct_solver_python) if scene.biomechanics_ct_solver_python else ""
    if configured and os.path.exists(configured):
        return configured
    venv = REPOSITORY / ".venv" / "bin" / "python"
    if venv.exists():
        return str(venv)
    return sys.executable


def _free_rotation_pivots(meta, arrays):
    """{vertebra: its free rotation center in the object's local frame} for the R pivot."""
    from . import rotation_center

    try:
        world = rotation_center.centers_from_package(meta, arrays)
    except Exception as error:  # the pivot is a convenience; never block the solver on it
        print(f"Biomechanics CT: rotation centers not computed ({error})")
        return {}
    pivots = {}
    for name, point in world.items():
        obj = bpy.data.objects.get(name)
        if obj is not None:
            pivots[name] = obj.matrix_world.inverted() @ Vector(point.tolist())
    return pivots


class SolverLink:
    """Blender's side of a running solver process: shared block, objects to write, deformers."""

    def __init__(self, scene):
        self.directory = _cache_path(scene, "ct_chain_package")
        self.meta, arrays = build_package(scene, self.directory)
        self.order = self.meta["bodies"]
        self.fixed = set(np.array(self.order)[arrays["body_fixed"]].tolist())
        self.centers = {name: arrays["body_center"][index] for index, name in enumerate(self.order)}
        self.pivots = _free_rotation_pivots(self.meta, arrays)
        self.groups = [group for group, _side in self.meta["muscle_groups"]]
        self.state = SharedState(body_count=len(self.order), group_count=len(self.groups), create=True)
        self.state.poses[:, :3] = arrays["body_position"]
        self.state.poses[:, 3:] = arrays["body_quaternion"]
        self.last_seq = None
        self.written = {}  # bone name -> matrix the solver last wrote (to tell the user's moves apart)
        self.handle = None  # bone the user grabbed (Move Bones), held at its pose by the solver
        self.started = time.perf_counter()
        self.frames_written = 0
        bones = bone_objects()
        self.start_matrices = {name: obj.matrix_world.copy() for name, obj in bones.items()}
        for obj in collection_meshes(names.COLLECTION_CARTILAGE).values():
            self.start_matrices[obj.name] = obj.matrix_world.copy()
        self.followers = []
        for follower, leader in rig_plan(scene)["followers"].items():
            follower_obj = bpy.data.objects.get(follower)
            leader_obj = bones.get(leader)
            if follower_obj is not None and leader_obj is not None and leader in self.order:
                self.followers.append((follower_obj.name, leader, leader_obj.matrix_world.inverted() @ follower_obj.matrix_world))
        self.deformers = {}
        self.disc_deltas = {}
        self.last_disc_write = 0.0
        self.neutral_inverse = {name: np.linalg.inv(neutral_matrix(obj)) for name, obj in bones.items()}
        if scene.biomechanics_ct_deform_discs:
            try:
                _specs, patterns = disc_specs(scene)
                self.deformers = _disc_deformers(scene, patterns)
                self.disc_inverse = {name: np.linalg.inv(_np_matrix(bpy.data.objects[name].matrix_world)) for name in self.deformers}
            except (KeyError, ValueError) as error:
                print(f"Biomechanics CT: disc deformation off: {error}")
        log_path = os.path.join(self.directory, "worker.log")
        self.log = open(log_path, "w", encoding="utf-8")
        command = [solver_python(scene), str(WORKER_SCRIPT), "--package", self.directory, "--shm", self.state.name, "--parent", str(os.getpid()),
                   "--settle-mm", f"{scene.biomechanics_ct_settle_mm:g}", "--max-solves", str(scene.biomechanics_ct_max_solves)]
        if scene.biomechanics_ct_pose_predictor:
            # Off by default: the predictor is trained on this package's bodies and muscle groups.
            command += ["--predictor", _cache_path(scene, os.path.join(PREDICTOR_BUNDLE, "pose_predictor.npz"))]
        if scene.biomechanics_ct_joint_limits:
            # Off by default: the networks must be trained on this package's bodies and pairs.
            command += ["--limits", _cache_path(scene, LIMITS_BUNDLE)]
        self.process = subprocess.Popen(command, stdout=self.log, stderr=subprocess.STDOUT, cwd=str(REPOSITORY))
        self.log_path = log_path

    def alive(self):
        return self.process.poll() is None

    def set_activation(self, group, value):
        if group not in self.groups:
            return False
        values = self.state.activations.copy()
        values[self.groups.index(group)] = float(np.clip(value, 0.0, 1.0))
        self.state.set_activations(values)
        return True

    def set_activations(self, mapping):
        values = np.zeros(len(self.groups))
        for group, value in mapping.items():
            if group in self.groups:
                values[self.groups.index(group)] = float(np.clip(value, 0.0, 1.0))
        self.state.set_activations(values)

    def hold(self, name, matrix):
        """Pin bone `name` at the user's matrix: the solver pulls it there and the rest follows."""
        from .chain_solver import matrix_to_quat

        from . import ct_pin

        index = self.order.index(name)
        array = _np_matrix(ct_pin.to_raw(matrix))  # on screen -> solver coordinates when a point is pinned
        center = array[:3, :3] @ self.centers[name] + array[:3, 3]
        self.handle = name
        self.state.set_target(index, np.concatenate((center, matrix_to_quat(array[:3, :3]))))

    def release(self):
        self.handle = None
        self.state.set_target(-1, np.zeros(7))

    def reset(self):
        self.state.activations[:] = 0.0
        self.state.set_command(RESET)

    def write_newest(self, scene):
        """Copy the newest pose into the bone matrices; returns True when something was written."""
        seq, poses = self.state.read_poses(self.last_seq)
        if poses is None:
            return False
        self.last_seq = seq
        bones = bone_objects()
        written = {}
        raw = {}
        for index, name in enumerate(self.order):
            if name in self.fixed or name == self.handle or name not in bones:
                continue
            rotation = quat_to_matrix(poses[index, 3:])
            matrix = np.eye(4)
            matrix[:3, :3] = rotation
            matrix[:3, 3] = poses[index, :3] - rotation @ self.centers[name]
            raw[name] = matrix
        from . import ct_pin

        previous = ct_pin.applied()
        correction = ct_pin.solver_correction(scene, raw)  # a pinned point stays put on screen
        corrected = not np.allclose(correction, np.eye(4))
        if corrected or not np.allclose(previous, np.eye(4)):
            for name in self.fixed:  # fixed bones are not solved; they still move with the view
                obj = bones.get(name)
                start = self.start_matrices.get(name)
                if obj is not None and start is not None:
                    obj.matrix_world = _to_blender_matrix(correction @ _np_matrix(start))
        for index, name in enumerate(self.order):
            if name in self.fixed:
                continue
            obj = bones.get(name)
            if obj is None:
                continue
            if name == self.handle:
                written[name] = obj.matrix_world.copy()  # the user holds this bone; the solver follows it
                continue
            matrix = correction @ raw[name] if corrected else raw[name]
            blender_matrix = _to_blender_matrix(matrix)
            obj.matrix_world = blender_matrix
            written[name] = blender_matrix
            self.written[name] = blender_matrix.copy()
        for follower_name, leader, relative in self.followers:
            follower = bpy.data.objects.get(follower_name)
            leader_matrix = written.get(leader)
            if follower is not None and leader_matrix is not None:
                follower.matrix_world = leader_matrix @ relative
        now = time.perf_counter()
        if self.deformers and scene.biomechanics_ct_deform_discs and now - self.last_disc_write >= DISC_INTERVAL:
            # About 40 ms for all 18 discs (126 k vertices), so they refresh at 20 Hz while
            # the bones keep the full 60 Hz.
            self.last_disc_write = now
            self._deform_discs(bones, scene.biomechanics_ct_disc_bulge)
        self.frames_written += 1
        return True

    def _deform_discs(self, bones, bulge):
        deltas = {}

        def delta(bone):
            if bone not in deltas:
                obj = bones[bone]
                deltas[bone] = _np_matrix(obj.matrix_world) @ self.neutral_inverse[bone]
            return deltas[bone]

        for disc_name, (upper, lower, deformer) in self.deformers.items():
            disc = bpy.data.objects.get(disc_name)
            if disc is None:
                continue
            low, up = delta(lower), delta(upper)
            previous = self.disc_deltas.get(disc_name)
            if previous is not None and previous[2] == bulge and np.allclose(previous[0], low, atol=1e-7) and np.allclose(previous[1], up, atol=1e-7):
                continue  # neither vertebra moved since this disc was last written
            self.disc_deltas[disc_name] = (low, up, bulge)
            world = deformer.deform(low, up, bulge=bulge)
            local = geometry.transform_points(self.disc_inverse[disc_name], world)
            key = _deform_key(disc)
            key.data.foreach_set("co", local.astype(np.float32).ravel())
            disc.data.update()

    def status(self):
        header = self.state.header
        stats = self.state.stats
        return {
            "alive": self.alive(),
            "ready": bool(header[H_READY]),
            "solves": int(header[H_SOLVES]),
            "settled": bool(header[H_SETTLED]),
            "errors": int(header[H_ERROR]),
            "solve_ms": float(stats[S_SOLVE_MS]),
            "movement_mm": float(stats[S_MOVEMENT_MM]),
            "penetration_mm": float(stats[S_PENETRATION_MM]),
            "strain_percent": float(stats[S_STRAIN_PERCENT]),
            "bodies": len(self.order) - len(self.fixed),
            "constraints": len(self.meta["constraint_names"]),
            "muscles": len(self.meta["muscle_names"]),
            "groups": len(self.groups),
            "frames": self.frames_written,
            "log": self.log_path,
        }

    def shutdown(self):
        try:
            self.state.set_command(QUIT)
            self.process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            self.process.kill()
        except Exception:
            self.process.kill()
        self.state.close()
        self.log.close()

    def restore(self):
        for name, matrix in self.start_matrices.items():
            obj = bpy.data.objects.get(name)
            if obj is not None:
                obj.matrix_world = matrix


def link():
    return _link


def solver_running():
    return _link is not None


def _tick():
    global _link
    if _link is None:
        return None
    scene = bpy.context.scene
    try:
        if _link.write_newest(scene):
            for window in bpy.context.window_manager.windows:
                for area in window.screen.areas:
                    if area.type in ("VIEW_3D", "PROPERTIES"):
                        area.tag_redraw()
        if not _link.alive():
            _record_exit(_link)
            print(f"Biomechanics CT: {_last_exit['text']}")
            _link.shutdown()
            _link = None
            return None
    except ReferenceError:
        return TICK
    return TICK


_last_exit = None


def _record_exit(dead_link):
    """Remember why the solver process ended, for the panel (a crash writes nothing to the log)."""
    global _last_exit
    code = dead_link.process.poll()
    seconds = time.perf_counter() - dead_link.started
    if code is not None and code < 0:
        reason = f"killed by signal {-code}" + (" (segmentation fault)" if code == -11 else "")
    else:
        reason = f"exit code {code}"
    _last_exit = {"code": code, "seconds": seconds, "text": f"Solver process ended after {seconds:.0f} s: {reason}; see worker.log"}


def last_exit():
    return _last_exit


def _stray_workers(directory):
    """PIDs of solver processes still running on this package (an earlier start, or a reload)."""
    try:
        found = subprocess.run(["pgrep", "-f", f"ct_solver_worker.py --package {directory}"], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return []
    return [int(pid) for pid in found.stdout.split() if pid.strip().isdigit() and int(pid) != os.getpid()]


def _stop_strays(scene):
    """Two workers starting together corrupt the shared compile cache; end any leftover first."""
    import signal

    pids = _stray_workers(_cache_path(scene, "ct_chain_package"))
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.perf_counter() + 3.0
    while pids and time.perf_counter() < deadline:
        pids = [pid for pid in pids if _pid_alive(pid)]
        time.sleep(0.05)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _moved_by_user(link_, obj):
    written = link_.written.get(obj.name)
    if written is None:
        return False
    current = obj.matrix_world
    return any(abs(current[row][col] - written[row][col]) > 1e-6 for row in range(4) for col in range(4))


_pivot_state = {"active": None, "previous": None}


def _pivot_on_disc(scene):
    """With Move Bones on, a selected vertebra rotates (R) about its free rotation center (the
    point where its disc springs and ligaments to the body below resist least): the 3D cursor
    jumps there and the pivot is set to the cursor; other bones get the user's pivot back."""
    active = bpy.context.view_layer.objects.active if bpy.context.view_layer else None
    name = active.name if active is not None else None
    if name == _pivot_state["active"]:
        return
    _pivot_state["active"] = name
    tools = scene.tool_settings
    pivot = _link.pivots.get(name) if name else None
    if pivot is not None:
        # where the vertebra turns most freely on its disc and ligaments (rotation_center.py)
        scene.cursor.location = active.matrix_world @ pivot
        if tools.transform_pivot_point != "CURSOR":
            _pivot_state["previous"] = tools.transform_pivot_point
            tools.transform_pivot_point = "CURSOR"
    elif _pivot_state["previous"] is not None:
        tools.transform_pivot_point = _pivot_state["previous"]
        _pivot_state["previous"] = None


@bpy.app.handlers.persistent
def _ct_move_bones(scene, depsgraph):
    """Move Bones: a bone the user moves (G / R) becomes the solver's handle at its new pose."""
    if _link is None or not getattr(scene, "biomechanics_ct_move_bones", False):
        return
    _pivot_on_disc(scene)
    order = set(_link.order) - _link.fixed
    for update in depsgraph.updates:
        obj = getattr(update.id, "original", update.id)
        if not isinstance(obj, bpy.types.Object) or obj.name not in order:
            continue
        if obj.name == _link.handle or _moved_by_user(_link, obj):
            _link.hold(obj.name, obj.matrix_world)
            _link.written[obj.name] = obj.matrix_world.copy()
            return


def _update_move_bones(scene, _context):
    if _link is not None and not scene.biomechanics_ct_move_bones and _link.handle is not None:
        _link.release()
    if not scene.biomechanics_ct_move_bones and _pivot_state["previous"] is not None:
        scene.tool_settings.transform_pivot_point = _pivot_state["previous"]
        _pivot_state["previous"] = None
    _pivot_state["active"] = None


def start_solver(scene):
    global _link, _last_exit
    stop_solver()
    _stop_strays(scene)
    _last_exit = None
    if not contact_pairs(scene):
        raise ValueError("No contact pairs; run Precompute Collision Fields first")
    from . import ct_pin

    ct_pin.solver_started(scene)  # the pose on screen (pin correction included) is the solver's start
    _link = SolverLink(scene)
    if not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=TICK, persistent=False)
    return _link


def stop_solver(restore=False):
    global _link
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    if _link is None:
        return
    current = _link
    _link = None
    current.shutdown()
    if restore:
        current.restore()
        clear_disc_deformation()
        from . import ct_pin

        ct_pin.solver_restored(bpy.context.scene)


# ---------------------------------------------------------------- operators


class BIOMECHANICS_OT_ct_store_neutral(bpy.types.Operator):
    """Store the current matrix of every bone, disc, and cartilage as the neutral pose"""

    bl_idname = "biomechanics.ct_store_neutral"
    bl_label = "Store Neutral Pose"
    bl_options = {"REGISTER", "UNDO"}

    overwrite: bpy.props.BoolProperty(name="Overwrite", default=False)

    @classmethod
    def poll(cls, context):
        return is_ct_scene(context.scene) and not solver_running()

    def execute(self, context):
        written = store_neutral(overwrite=self.overwrite)
        self.report({"INFO"}, f"Neutral pose stored on {written} objects")
        return {"FINISHED"}


class BIOMECHANICS_OT_ct_reset_neutral(bpy.types.Operator):
    """Put every bone, disc, and cartilage back at its stored neutral pose"""

    bl_idname = "biomechanics.ct_reset_neutral"
    bl_label = "Reset to Neutral"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return is_ct_scene(context.scene)

    def execute(self, context):
        if _link is not None:
            stop_solver(restore=False)
        moved = reset_to_neutral()
        self.report({"INFO"}, f"Reset {moved} objects to neutral")
        return {"FINISHED"}


class BIOMECHANICS_OT_ct_precompute_fields(bpy.types.Operator):
    """Build decimated proxies and signed distance fields for every CT bone, then the contact graph"""

    bl_idname = "biomechanics.ct_precompute_fields"
    bl_label = "Precompute Collision Fields"

    @classmethod
    def poll(cls, context):
        return is_ct_scene(context.scene) and not solver_running()

    def execute(self, context):
        scene = context.scene
        computed, seconds = precompute_fields(scene, report=print)
        rows = build_contact_graph(scene)
        self.report({"INFO"}, f"{computed} fields computed in {seconds:.0f} s; {len(rows)} contact pairs")
        return {"FINISHED"}


class BIOMECHANICS_OT_ct_derive_attachments(bpy.types.Operator):
    """Find where each muscle mesh touches bone and write muscle_attachments_ct.json for review"""

    bl_idname = "biomechanics.ct_derive_attachments"
    bl_label = "Derive Muscle Attachments"

    @classmethod
    def poll(cls, context):
        return is_ct_scene(context.scene) and not solver_running()

    def execute(self, context):
        try:
            path, totals = derive_muscle_attachments(context.scene, report=print)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report({"INFO"}, f"{totals['strings']} strings from {totals['contacts']} patches written to {path}")
        return {"FINISHED"}


class BIOMECHANICS_OT_ct_build_strings(bpy.types.Operator):
    """Draw muscle strings from the attachments file, ligaments, costal cartilage, and disc springs"""

    bl_idname = "biomechanics.ct_build_strings"
    bl_label = "Build Strings"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return is_ct_scene(context.scene)

    def execute(self, context):
        try:
            counts, skipped = build_strings(context.scene, report=print)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        for line in skipped:
            print(f"Biomechanics CT: skipped {line}")
        self.report(
            {"INFO"},
            f"{counts[COLLECTION_MUSCLE_STRINGS]} muscle strings, {counts[COLLECTION_LIGAMENTS]} ligaments, "
            f"{counts[COLLECTION_DISC_SPRINGS]} disc springs" + (f"; {len(skipped)} skipped (see console)" if skipped else ""),
        )
        return {"FINISHED"}


class BIOMECHANICS_OT_ct_start_solver(bpy.types.Operator):
    """Start the chain solver in its own process; bones update at 60 Hz from the newest solve"""

    bl_idname = "biomechanics.ct_start_solver"
    bl_label = "Start Solver"

    @classmethod
    def poll(cls, context):
        return is_ct_scene(context.scene) and not solver_running()

    def execute(self, context):
        try:
            running = start_solver(context.scene)
        except (ValueError, OSError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Solver started: {len(running.order)} bodies, {len(running.groups)} muscle groups")
        return {"FINISHED"}


class BIOMECHANICS_OT_ct_stop_solver(bpy.types.Operator):
    """Stop the solver process"""

    bl_idname = "biomechanics.ct_stop_solver"
    bl_label = "Stop Solver"
    bl_options = {"REGISTER", "UNDO"}

    restore: bpy.props.BoolProperty(name="Restore Start Pose", default=False)

    @classmethod
    def poll(cls, _context):
        return solver_running()

    def execute(self, _context):
        stop_solver(restore=self.restore)
        return {"FINISHED"}


def _update_test_activation(scene, _context):
    if _link is not None and scene.biomechanics_ct_test_muscle:
        _link.set_activations({scene.biomechanics_ct_test_muscle: scene.biomechanics_ct_test_activation})


class BIOMECHANICS_OT_ct_import_estimated(bpy.types.Operator):
    """Add the atlas-estimated bones (legs, arms, head, neck, femur/humerus/C6 completions) to bones_estimated"""

    bl_idname = "biomechanics.ct_import_estimated"
    bl_label = "Import Estimated Bones"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return is_ct_scene(context.scene) and not solver_running()

    def execute(self, context):
        try:
            created = import_estimated_bones(context.scene)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report({"INFO"}, f"{len(created)} estimated bones in {names.COLLECTION_ESTIMATED}; precompute collision fields next")
        return {"FINISHED"}


class BIOMECHANICS_OT_ct_merge_extensions(bpy.types.Operator):
    """Join each estimated extension (femur, humerus, C6 completion) into its scanned bone as one mesh"""

    bl_idname = "biomechanics.ct_merge_extensions"
    bl_label = "Join Extensions to Bones"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return is_ct_scene(context.scene) and not solver_running()

    def execute(self, context):
        merged = merge_extensions(context.scene)
        self.report({"INFO"}, f"Joined {len(merged)} extensions; precompute collision fields and rebuild strings next")
        return {"FINISHED"}


class BIOMECHANICS_OT_ct_release_bone(bpy.types.Operator):
    """Let go of the bone you moved: the skeleton settles back under its muscles and ligaments"""

    bl_idname = "biomechanics.ct_release_bone"
    bl_label = "Release Bone"

    @classmethod
    def poll(cls, _context):
        return _link is not None and _link.handle is not None

    def execute(self, _context):
        _link.release()
        return {"FINISHED"}


class BIOMECHANICS_OT_ct_merge_atlas_strings(bpy.types.Operator):
    """Add the mapped Z-Anatomy muscles and ligaments of the new bones to the attachments file"""

    bl_idname = "biomechanics.ct_merge_atlas_strings"
    bl_label = "Add Atlas Strings"

    @classmethod
    def poll(cls, context):
        return is_ct_scene(context.scene) and not solver_running()

    def execute(self, context):
        try:
            muscles, ligaments = merge_atlas_strings(context.scene)
        except (ValueError, OSError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report({"INFO"}, f"{muscles} atlas muscle strings and {ligaments} ligaments added; Build Strings to draw them")
        return {"FINISHED"}


CLASSES = (
    BIOMECHANICS_OT_ct_import_estimated,
    BIOMECHANICS_OT_ct_merge_extensions,
    BIOMECHANICS_OT_ct_merge_atlas_strings,
    BIOMECHANICS_OT_ct_release_bone,
    BIOMECHANICS_OT_ct_store_neutral,
    BIOMECHANICS_OT_ct_reset_neutral,
    BIOMECHANICS_OT_ct_precompute_fields,
    BIOMECHANICS_OT_ct_derive_attachments,
    BIOMECHANICS_OT_ct_build_strings,
    BIOMECHANICS_OT_ct_start_solver,
    BIOMECHANICS_OT_ct_stop_solver,
)

PROPERTIES = (
    "biomechanics_ct_attachments_path",
    "biomechanics_ct_solver_python",
    "biomechanics_ct_deform_discs",
    "biomechanics_ct_disc_bulge",
    "biomechanics_ct_show_pairs",
    "biomechanics_ct_muscle_strength_mm",
    "biomechanics_ct_joint_limits",
    "biomechanics_ct_pose_predictor",
    "biomechanics_ct_base",
    "biomechanics_ct_passive_tone",
    "biomechanics_ct_settle_mm",
    "biomechanics_ct_move_bones",
    "biomechanics_ct_max_solves",
    "biomechanics_ct_test_muscle",
    "biomechanics_ct_test_activation",
)


def register_ct_properties():
    scene = bpy.types.Scene
    scene.biomechanics_ct_attachments_path = bpy.props.StringProperty(
        name="Attachments File",
        description="Reviewable muscle attachment JSON (// is the .blend folder)",
        default="//muscle_attachments_ct.json",
        subtype="FILE_PATH",
    )
    scene.biomechanics_ct_solver_python = bpy.props.StringProperty(
        name="Solver Python",
        description="Python that runs the solver process; empty uses the repository's .venv",
        default="",
        subtype="FILE_PATH",
    )
    scene.biomechanics_ct_deform_discs = bpy.props.BoolProperty(
        name="Deform Discs",
        description="Disc meshes follow both vertebrae: wedge when bent, bulge where squeezed",
        default=True,
    )
    scene.biomechanics_ct_disc_bulge = bpy.props.FloatProperty(
        name="Disc Bulge", description="Scale of the outward bulge where a disc is squeezed", default=1.0, min=0.0, soft_max=3.0
    )
    scene.biomechanics_ct_show_pairs = bpy.props.BoolProperty(name="Show Contact Pairs", default=False)
    scene.biomechanics_ct_passive_tone = bpy.props.FloatProperty(
        name="Passive Tone",
        description="Compliance of a very soft hold of every free limb and girdle bone toward its start pose (larger is softer; "
        "0 is off). Keeps bones that only muscles hold (scapulae, limbs) from drifting; the trunk has none",
        default=PASSIVE_TONE_COMPLIANCE,
        min=0.0,
        soft_max=1000.0,
    )
    scene.biomechanics_ct_move_bones = bpy.props.BoolProperty(
        name="Move Bones",
        description="Grab any bone with G (move) or R (rotate): the solver holds it where you put it and the "
        "rest of the skeleton follows through its joints, ligaments, and muscles",
        default=False,
        update=_update_move_bones,
    )
    scene.biomechanics_ct_settle_mm = bpy.props.FloatProperty(
        name="Settle (mm)", description="The solver stops once no bone moves more than this per solve", default=0.01, min=0.001, soft_max=0.1,
        precision=3,
    )
    scene.biomechanics_ct_max_solves = bpy.props.IntProperty(
        name="Max Solves", description="Solves per change before a still-creeping pose is held and reported", default=400, min=10, soft_max=2000,
    )
    scene.biomechanics_ct_base = bpy.props.EnumProperty(
        name="Base",
        description="Which bones stay fixed in the solver",
        items=(
            ("none", "None (all bones move)", "Every bone moves; a soft hold on the sacrum keeps the skeleton in place"),
            ("feet", "Feet", "Both feet fixed: standing"),
            ("pelvis", "Pelvis", "Sacrum, hips, and femurs fixed (the original spine rig)"),
        ),
        default="none",
    )
    scene.biomechanics_ct_pose_predictor = bpy.props.BoolProperty(
        name="Pose Predictor",
        description="On every activation change, jump to the learned equilibrium pose "
        "(biomechanics_cache/ct_pose_predictor_fullbody_4) and let the solver correct it",
        default=False,
    )
    scene.biomechanics_ct_joint_limits = bpy.props.BoolProperty(
        name="Learned Joint Limits",
        description="Learned per-joint limits (biomechanics_cache/ct_joint_limits) replace sampled bone contact in the solver; "
        "the exact contact is still measured after each settle",
        default=False,
    )
    scene.biomechanics_ct_muscle_strength_mm = bpy.props.FloatProperty(
        name="Muscle Strength",
        description="Pull of one whole muscle at full activation, in mm per solver round, shared by its strings",
        default=3.0,
        min=0.0,
        soft_max=5.0,
    )
    scene.biomechanics_ct_test_muscle = bpy.props.StringProperty(
        name="Muscle", description="Muscle mesh whose activation the slider sets (test until click-to-contract)", update=_update_test_activation
    )
    scene.biomechanics_ct_test_activation = bpy.props.FloatProperty(
        name="Activation", default=0.0, min=0.0, max=1.0, update=_update_test_activation
    )


def unregister_ct_properties():
    for name in PROPERTIES:
        if hasattr(bpy.types.Scene, name):
            delattr(bpy.types.Scene, name)


def _remove_move_handler():
    for handler in list(bpy.app.handlers.depsgraph_update_post):
        if getattr(handler, "__name__", "") == "_ct_move_bones":
            bpy.app.handlers.depsgraph_update_post.remove(handler)


def register_ct():
    from . import play_lab

    register_ct_properties()
    _remove_move_handler()
    bpy.app.handlers.depsgraph_update_post.append(_ct_move_bones)
    play_lab.register()
    ct_poses.register()


def unregister_ct():
    from . import play_lab

    try:
        ct_poses.unregister()
    except Exception as error:
        print(f"Biomechanics CT: poses unregister failed: {error}")

    try:
        play_lab.unregister()
    except Exception as error:
        print(f"Biomechanics CT: Play/Lab unregister failed: {error}")
    try:
        stop_solver(restore=True)
    except Exception as error:  # a reload must not leave a stray process
        print(f"Biomechanics CT: stop on unregister failed: {error}")
    _remove_move_handler()
    unregister_ct_properties()
