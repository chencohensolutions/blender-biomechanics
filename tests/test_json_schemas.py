"""Keep schemas/*.schema.json in step with biomechanics_addon/schemas.py.

The generated JSON Schema files and the Python validators must reach the same verdict
on the fixtures from test_schemas.py and on mutations of them. Needs `jsonschema`
(requirements-dev.txt); the drift check alone runs without it:
    python -m pytest tests/test_json_schemas.py
"""

import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_json_schemas  # noqa: E402
import test_schemas  # noqa: E402
from _addon_import import load_addon_module  # noqa: E402

try:
    import jsonschema
except ImportError:  # pragma: no cover - CI installs requirements-dev.txt
    jsonschema = None

schemas = load_addon_module("schemas")
SCHEMA_DIR = Path(__file__).resolve().parents[1] / "schemas"
EXAMPLE_PACKAGE = Path(__file__).resolve().parents[1] / "training" / "package.json"


def _as_json(document):
    # Builders return tuples in places; compare what would actually be written to disk.
    return json.loads(json.dumps(document))


def _package():
    return _as_json(test_schemas.PackageV2Test()._build())


def _row():
    return _as_json(test_schemas.DatasetRowTest()._build())


def _manifest():
    return _as_json(test_schemas.ModelManifestTest()._build())


def _mutated(document, mutate):
    document = copy.deepcopy(document)
    mutate(document)
    return document


def _python_accepts(validator, document):
    try:
        validator(copy.deepcopy(document))
    except schemas.SchemaError:
        return False
    return True


class SchemaFilesUpToDateTest(unittest.TestCase):
    def test_committed_files_match_generator(self):
        for name, schema in export_json_schemas.schema_documents().items():
            with self.subTest(name=name):
                path = SCHEMA_DIR / name
                self.assertTrue(path.is_file(), f"{path} missing; run python tools/export_json_schemas.py")
                self.assertEqual(
                    path.read_text(encoding="utf-8"),
                    export_json_schemas.render(schema),
                    f"{name} is stale; run python tools/export_json_schemas.py",
                )

    def test_file_names_carry_schema_versions(self):
        names = set(export_json_schemas.schema_documents())
        self.assertIn(f"package.v{schemas.PACKAGE_SCHEMA_VERSION}.schema.json", names)
        self.assertIn(f"dataset-row.v{schemas.DATASET_SCHEMA_VERSION}.schema.json", names)
        self.assertIn(f"model-manifest.v{schemas.MODEL_MANIFEST_SCHEMA_VERSION}.schema.json", names)


@unittest.skipIf(jsonschema is None, "jsonschema is not installed (pip install -r requirements-dev.txt)")
class ValidatorAgreementTest(unittest.TestCase):
    def _json_validator(self, prefix):
        (path,) = SCHEMA_DIR.glob(f"{prefix}.v*.schema.json")
        schema = json.loads(path.read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator.check_schema(schema)
        return jsonschema.Draft202012Validator(schema)

    def _assert_agree(self, prefix, python_validator, document, expected):
        json_accepts = self._json_validator(prefix).is_valid(document)
        python_accepts = _python_accepts(python_validator, document)
        self.assertEqual(python_accepts, expected, "Python validator verdict")
        self.assertEqual(json_accepts, expected, "JSON Schema verdict")

    def _check_cases(self, prefix, python_validator, valid, invalid):
        for label, document in valid.items():
            with self.subTest(case=label):
                self._assert_agree(prefix, python_validator, document, True)
        for label, document in invalid.items():
            with self.subTest(case=label):
                self._assert_agree(prefix, python_validator, document, False)

    def test_package_v2(self):
        package = _package()
        legacy = _mutated(package, lambda d: (d.pop("rotation_center_world"), d.pop("pose_transform_version")))
        valid = {"built": package, "legacy defaults": legacy}
        if EXAMPLE_PACKAGE.is_file():
            valid["training/package.json"] = json.loads(EXAMPLE_PACKAGE.read_text(encoding="utf-8"))

        def drop_scale(d):
            del d["scale_length"]

        def drop_joint_radius(d):
            del d["range"]["joint_radius_mm"]

        def drop_fingerprint(d):
            del d["moving_object"]["fingerprint"]

        invalid = {
            "missing scale_length": _mutated(package, drop_scale),
            "package_version 1": _mutated(package, lambda d: d.update(package_version=1)),
            "short matrix_world": _mutated(package, lambda d: d["fixed_object"].update(matrix_world=[0.0] * 15)),
            "missing fingerprint": _mutated(package, drop_fingerprint),
            "missing joint_radius_mm": _mutated(package, drop_joint_radius),
            "pose_transform_version 3": _mutated(package, lambda d: d.update(pose_transform_version=3)),
            "short rotation_center_world": _mutated(package, lambda d: d.update(rotation_center_world=[0.0, 0.0])),
            "not an object": [],
        }
        self._check_cases("package", schemas.validate_package_v2, valid, invalid)

    def test_dataset_row_v1(self):
        row = _row()

        def drop_group(d):
            del d["group_id"]

        invalid = {
            "label_source guess": _mutated(row, lambda d: d.update(label_source="guess")),
            "split test": _mutated(row, lambda d: d.update(split="test")),
            "two-value translation": _mutated(row, lambda d: d.update(translation_mm=[1.0, 2.0])),
            "four-value rotation": _mutated(row, lambda d: d.update(rotation_degrees=[0.0] * 4)),
            "dataset_version 2": _mutated(row, lambda d: d.update(dataset_version=2)),
            "missing group_id": _mutated(row, drop_group),
        }
        valid = {
            "built": row,
            "full_mesh holdout": _mutated(row, lambda d: d.update(label_source="full_mesh", split="holdout")),
            "invalid pose with overlap": _mutated(row, lambda d: d.update(valid=False, clearance_mm=0.0, overlap_pairs=4)),
        }
        self._check_cases("dataset-row", schemas.validate_dataset_row, valid, invalid)

    def test_model_manifest_v1(self):
        manifest = _manifest()

        def drop_clearance_output(d):
            del d["output_names"]["clearance_mm"]

        def drop_metrics(d):
            del d["metrics"]

        valid = {
            "built": manifest,
            "threshold 1.0": _mutated(manifest, lambda d: d.update(validity_threshold=1.0)),
            "threshold 0.0": _mutated(manifest, lambda d: d.update(validity_threshold=0.0)),
            "legacy defaults": _mutated(
                manifest, lambda d: (d.pop("rotation_center_world"), d.pop("pose_transform_version"))
            ),
        }
        invalid = {
            "threshold 1.5": _mutated(manifest, lambda d: d.update(validity_threshold=1.5)),
            "threshold -0.1": _mutated(manifest, lambda d: d.update(validity_threshold=-0.1)),
            "missing clearance output": _mutated(manifest, drop_clearance_output),
            "missing metrics": _mutated(manifest, drop_metrics),
            "model_version 2": _mutated(manifest, lambda d: d.update(model_version=2)),
            "short rotation_center_world": _mutated(manifest, lambda d: d.update(rotation_center_world=[1.0])),
        }
        self._check_cases("model-manifest", schemas.validate_model_manifest, valid, invalid)

    def test_cross_field_rule_is_python_only(self):
        # JSON Schema cannot compare two fields; the description says Python is authoritative.
        package = _package()
        package["moving_object"]["name"] = package["fixed_object"]["name"]
        self.assertTrue(self._json_validator("package").is_valid(package))
        self.assertFalse(_python_accepts(schemas.validate_package_v2, package))
        (path,) = SCHEMA_DIR.glob("package.v*.schema.json")
        self.assertIn("must differ", json.loads(path.read_text(encoding="utf-8"))["description"])

    def test_writer_only_rule_is_enforced_by_builder(self):
        # A valid pose with negative clearance is refused when written, not when read.
        row = _mutated(_row(), lambda d: d.update(valid=True, clearance_mm=-1.0))
        self.assertTrue(self._json_validator("dataset-row").is_valid(row))
        self.assertTrue(_python_accepts(schemas.validate_dataset_row, row))
        with self.assertRaises(schemas.SchemaError):
            test_schemas.DatasetRowTest()._build(valid=True, clearance_mm=-1.0)


if __name__ == "__main__":
    unittest.main()
