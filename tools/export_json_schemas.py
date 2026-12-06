"""Export the versioned contracts in `biomechanics_addon/schemas.py` as JSON Schema files.

Usage:
    python tools/export_json_schemas.py            # write schemas/*.schema.json
    python tools/export_json_schemas.py --check    # exit 1 if the files are out of date

`schemas.py` stays the single source of truth: versions, required keys, and enums are
read from its constants, so a change there changes these files on the next export.
The JSON Schemas describe what the Python validators (`validate_package_v2`,
`validate_dataset_row`, `validate_model_manifest`) accept, and also pin the JSON
types the `build_*` writers produce, which the validators assume but do not check.
Rules the validators check across fields are listed in each schema's `description`;
for those the Python validator is authoritative. Rules only the `build_*` writers enforce (positive limits,
non-negative clearance for valid poses) are listed there too and are not part of the
reader-side contract. No `bpy` is needed.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _addon_import import load_addon_module  # noqa: E402

schemas = load_addon_module("schemas")

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_DIR = REPOSITORY_ROOT / "schemas"
DIALECT = "https://json-schema.org/draft/2020-12/schema"
ID_BASE = "https://github.com/chencohensolutions/blender-biomechanics/schemas/"


def _number_array(length, description):
    return {
        "type": "array",
        "items": {"type": "number"},
        "minItems": length,
        "maxItems": length,
        "description": description,
    }


def _pose_transform_version():
    return {
        "enum": [1, 2],
        "default": 1,
        "description": "Absent in files written before cursor-pivot support; the validator fills in 1.",
    }


def _rotation_center_world(source):
    return _number_array(
        3,
        f"World-space rotation pivot. When absent the validator fills in the translation column of "
        f"{source} (elements 3, 7, 11).",
    )


def _required_object_block(role):
    return {
        "type": "object",
        "required": ["name", "matrix_world", "fingerprint"],
        "properties": {
            "name": {"type": "string", "description": f"Rigid {role} mesh object name."},
            "matrix_world": _number_array(16, "Neutral world matrix, row-major, 16 values."),
            "fingerprint": {
                "type": "string",
                "description": "geometry_fingerprint() of the evaluated mesh (SHA-256 hex digest).",
            },
        },
    }


def package_schema():
    version = schemas.PACKAGE_SCHEMA_VERSION
    return {
        "$schema": DIALECT,
        "$id": f"{ID_BASE}package.v{version}.schema.json",
        "title": f"Training package v{version}",
        "description": (
            "Geometry and settings exported from interactive Blender for one fixed/moving Rigid pair. "
            "Generated from biomechanics_addon/schemas.py by tools/export_json_schemas.py; do not edit by hand. "
            "Python-only rules (validate_package_v2 is authoritative): fixed_object.name and moving_object.name "
            "must differ. Writer-only rules (build_package_v2): scale_length, translation_limit_mm, "
            "rotation_limit_degrees and joint_radius_mm are positive. Lengths are millimeters, angles degrees."
        ),
        "type": "object",
        "required": list(schemas.REQUIRED_PACKAGE_KEYS),
        "properties": {
            "package_version": {"const": version},
            "collection": {"type": "string", "description": "Rigid collection name."},
            "fixed_object": _required_object_block("fixed"),
            "moving_object": _required_object_block("moving"),
            "scale_length": {"type": "number", "description": "Blender scene unit scale_length."},
            "pose_transform_version": _pose_transform_version(),
            "rotation_center_world": _rotation_center_world("moving_object.matrix_world"),
            "range": {
                "type": "object",
                "required": ["translation_limit_mm", "rotation_limit_degrees", "joint_radius_mm"],
                "properties": {
                    "translation_limit_mm": {"type": "number"},
                    "rotation_limit_degrees": {"type": "number"},
                    "joint_radius_mm": {"type": "number", "default": schemas.JOINT_RADIUS_MM},
                },
            },
            "sampling": {
                "type": "object",
                "properties": {
                    "seed": {"type": "integer"},
                    "proxy_max_faces": {"type": "integer"},
                    "use_full_mesh_for_holdout": {"type": "boolean"},
                },
            },
            "pose_distance_target_mm": {"type": "number", "default": schemas.POSE_DISTANCE_TARGET_MM},
        },
    }


def dataset_row_schema():
    version = schemas.DATASET_SCHEMA_VERSION
    return {
        "$schema": DIALECT,
        "$id": f"{ID_BASE}dataset-row.v{version}.schema.json",
        "title": f"Dataset row v{version}",
        "description": (
            "One labeled local 6-DOF pose. Generated from biomechanics_addon/schemas.py by "
            "tools/export_json_schemas.py; do not edit by hand. Writer-only rule (build_dataset_row): "
            "clearance_mm is non-negative when valid is true. Translation in millimeters, Euler XYZ "
            "rotation in degrees."
        ),
        "type": "object",
        "required": list(schemas.DATASET_ROW_KEYS),
        "properties": {
            "dataset_version": {"const": version},
            "pose_id": {"type": "string"},
            "translation_mm": _number_array(3, "Neutral-local translation [x, y, z] in millimeters."),
            "rotation_degrees": _number_array(3, "Neutral-local Euler XYZ rotation in degrees."),
            "valid": {"type": "boolean"},
            "clearance_mm": {"type": "number", "description": "Non-overlap clearance in millimeters."},
            "overlap_pairs": {"type": "integer", "minimum": 0},
            "label_source": {"enum": list(schemas.VALID_LABEL_SOURCES)},
            "split": {"enum": list(schemas.VALID_SPLITS)},
            "group_id": {"type": "string", "description": "Leakage-safe split group."},
        },
    }


def model_manifest_schema():
    version = schemas.MODEL_MANIFEST_SCHEMA_VERSION
    return {
        "$schema": DIALECT,
        "$id": f"{ID_BASE}model-manifest.v{version}.schema.json",
        "title": f"Model manifest v{version}",
        "description": (
            "Describes an exported ONNX constraint-model bundle for Blender import. Generated from "
            "biomechanics_addon/schemas.py by tools/export_json_schemas.py; do not edit by hand. "
            "Python-only rules (check_model_compatibility is authoritative): object names, geometry "
            "fingerprints, scene scale_length and the fixed object's neutral matrix must match the live "
            "scene before a model is activated. Writer-only rules (build_model_manifest_v1): opset and "
            "scale_length are positive."
        ),
        "type": "object",
        "required": list(schemas.MODEL_MANIFEST_KEYS),
        "properties": {
            "model_version": {"const": version},
            "onnx_filename": {"type": "string", "description": "Sibling ONNX file name."},
            "opset": {"type": "integer"},
            "input_name": {"type": "string", "description": "Name of the [batch, 6] float32 input."},
            "output_names": {
                "type": "object",
                "required": ["validity_logit", "clearance_mm"],
                "properties": {
                    "validity_logit": {"type": "string"},
                    "clearance_mm": {"type": "string"},
                },
            },
            "normalization": {"type": "object"},
            "fixed_object": {"type": "object", "properties": {"name": {"type": "string"}}},
            "moving_object": {"type": "object", "properties": {"name": {"type": "string"}}},
            "fixed_fingerprint": {"type": "string"},
            "moving_fingerprint": {"type": "string"},
            "scale_length": {"type": "number"},
            "pose_transform_version": _pose_transform_version(),
            "neutral_fixed_matrix": _number_array(16, "Fixed object's neutral world matrix, row-major."),
            "neutral_moving_matrix": _number_array(16, "Moving object's neutral world matrix, row-major."),
            "rotation_center_world": _rotation_center_world("neutral_moving_matrix"),
            "range": {
                "type": "object",
                "properties": {
                    "translation_limit_mm": {"type": "number"},
                    "rotation_limit_degrees": {"type": "number"},
                    "joint_radius_mm": {"type": "number", "default": schemas.JOINT_RADIUS_MM},
                },
            },
            "validity_threshold": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
                "description": "Calibrated probability threshold; 1.0 is the most conservative.",
            },
            "pose_distance_target_mm": {"type": "number", "default": schemas.POSE_DISTANCE_TARGET_MM},
            "metrics": {"type": "object"},
        },
    }


def schema_documents():
    """Return {file name: schema dict} for every exported contract."""
    return {
        f"package.v{schemas.PACKAGE_SCHEMA_VERSION}.schema.json": package_schema(),
        f"dataset-row.v{schemas.DATASET_SCHEMA_VERSION}.schema.json": dataset_row_schema(),
        f"model-manifest.v{schemas.MODEL_MANIFEST_SCHEMA_VERSION}.schema.json": model_manifest_schema(),
    }


def render(schema):
    return json.dumps(schema, indent=2) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail if schemas/ differs from schemas.py")
    parser.add_argument("--output-dir", type=Path, default=SCHEMA_DIR)
    args = parser.parse_args(argv)

    stale = []
    for name, schema in schema_documents().items():
        path = args.output_dir / name
        text = render(schema)
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                stale.append(name)
            continue
        args.output_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path.relative_to(REPOSITORY_ROOT) if path.is_relative_to(REPOSITORY_ROOT) else path}")

    if stale:
        print(f"out of date: {', '.join(stale)}; run python tools/export_json_schemas.py", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
