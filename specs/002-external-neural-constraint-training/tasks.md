# Tasks: External Neural Constraint Training

**Input**: [spec.md](spec.md), [plan.md](plan.md)

**Format**: `- [x] T### [P?] [Story] Description (FR-xxx)`. A task is checked only where the
code shows it done (checked 2026-11-05); notes say where, or what is missing.

## Phase 1: Contracts and environment gates

- [x] T001 [US1] Versioned package v2, dataset row v1, and model manifest v1 builders and validators, bpy-free (FR-001) — `biomechanics_addon/schemas.py`, `tests/test_schemas.py`
- [x] T002 [P] [US1] Language-neutral JSON Schema export of the three contracts, kept in step by tests and CI (FR-001) — `tools/export_json_schemas.py`, `schemas/`, `tests/test_json_schemas.py`
- [x] T003 [P] [US2] Pinned external environment and diagnostic: Python, CUDA availability, package versions, ONNX parity (FR-002) — `requirements-neural.txt`, `tools/check_neural_environment.py`
- [x] T004 [P] [US3] Blender ONNX compatibility gate and CPU `onnxruntime` installer into a Blender-specific module directory (FR-003) — `biomechanics_addon/onnx_compat.py`, `tools/install_blender_onnxruntime.ps1`
- [ ] T005 [US3] Disable neural controls when ONNX Runtime is unavailable (FR-004) — partial: the External Neural Model panel always shows Import/Validate; import rejects a missing runtime instead

## Phase 2: Reliable external label generation

- [x] T006 [US2] Reusable geometry, proxy, pose-evaluation, and fingerprint helpers; sources never mutated; baselines recorded (FR-005) — `biomechanics_addon/neural_geometry.py`, `schemas.geometry_fingerprint`
- [x] T007 [US1] `BIOMECHANICS_OT_export_training_package` writes package v2 and `training_input.blend`; rejects identical objects (via `build_package_v2`), an active interaction (stale transform), near-zero scale axes, and unwritable folders (FR-006) — `biomechanics_addon/operators.py`
- [x] T008 [US2] Deterministic anchors, Latin-hypercube tiers, balancing, and bounded refinement; chunked NPZ with atomic per-stage checkpoints and resume (FR-007) — `biomechanics_addon/sampling.py`, `biomechanics_addon/dataset_io.py`, `tools/generate_neural_dataset.py`
- [x] T009 [US2] Clearance separate from overlap; full-mesh holdout and boundary labels; every row tagged `proxy` or `full_mesh` (FR-008)
- [x] T010 [US2] Bounded active-learning loop (rounds, new samples, runtime, seed) with stage-prefixed pose ids (FR-009) — `tools/active_learning_loop.py`

## Phase 3: External PyTorch training

- [x] T011 [US2] Leakage-safe split grouping, train-only normalization, class/authority/boundary weighting, two-head MLP (FR-010) — `tools/train_constraint_model.py`
- [x] T012 [US2] Weighted BCE + masked smooth-L1 clearance loss; conservative false-safe threshold calibration on the full-mesh holdout (FR-011)
- [ ] T013 [US2] Save checkpoints, loss curves, confusion matrices, boundary errors, and config (FR-012) — partial: loss curve, confusion matrix, and config go into `metrics.json`; no training checkpoints and no boundary-localization error metric
- [x] T014 [US2] ONNX export with `[batch, 6]` input and named outputs, PyTorch/ONNX parity gate, atomic bundle publish with the manifest written last (FR-013) — parity set is random plus range-extreme poses

## Phase 4: Blender model import and inference

- [x] T015 [US3] Model import operator validating schema, ONNX sibling, names, fingerprints, scale, fixed transform, I/O, runtime (FR-014) — `BIOMECHANICS_OT_import_neural_model`, `schemas.check_model_compatibility`
- [x] T016 [US3] Lazy ONNX Runtime, one cached CPU session per path, cache invalidation, bpy kept in callers (FR-015) — `biomechanics_addon/neural_constraints.py`, `tests/test_neural_constraints.py`
- [x] T017 [US3] Out-of-range rejection, first-invalid scan, slerp, conservative bisection to ≤0.5 mm (FR-016) — `neural_constraints.project_pose`
- [ ] T018 [US3] Target stays at request, bone constrained, followers excluded from validity, fallback without a model (FR-017) — partial: per DEVELOPMENT_PLAN.md the bone follows the target without limits when no model is active; the format-v1 discrete trainer was removed in 5ec570b, so there is no discrete fallback
- [x] T019 [US4] `Validate Current Pose` exact full-mesh check; status shows source, confidence, predicted clearance, projection (FR-018) — `BIOMECHANICS_OT_validate_neural_pose`

## Phase 5: UI, orchestration, and lifecycle

- [x] T020 [US3] Separate Geometric Dataset and External Neural Model panels; ONNX sessions cleared on unregister (FR-019) — the legacy Discrete Training panel no longer exists
- [x] T021 [US2] Resumable orchestrator with Blender discovery, venv reuse, stage exits, atomic status (FR-020) — `tools/run_neural_training.ps1`, `biomechanics_addon/neural_training.py`
- [ ] T022 [P] Docs and source-control hygiene (FR-021) — partial: README and DEVELOPMENT_PLAN document the pipeline; `training/dataset/chunks/*.npz` and `training/training_input.blend` are committed despite the "small fixtures only" rule

## Verification (see plan.md; the open items are the Phase 4 checks in DEVELOPMENT_PLAN.md)

- [x] V001 Host tests for schemas, fingerprints, pose metric, projection, out-of-range rejection, manifest validation; CI runs them (`.github/workflows/ci.yml`)
- [ ] V002 Export L5/sacrum and confirm package fields and unchanged sources (US1)
- [ ] V003 Interrupt/resume dataset generation and confirm determinism and provenance (US2)
- [ ] V004 Full-mesh acceptance set: zero false-valid, confidence intervals, p95 boundary error ≤0.5 mm (SC-001, SC-002)
- [ ] V005 Reject every malformed or incompatible bundle in Blender (SC-003)
- [ ] V006 Single-axis and coupled drag paths, disconnected-valid-region behavior, target versus constrained movement (US3)
- [ ] V007 Exact checks on neutral, interior, projected, invalid, and random trajectory poses (US4) — one live neutral sacrum/L5 check passed (≈0.74 mm clearance, zero overlap pairs); the rest are open
- [ ] V008 Profile CPU inference and batched bisection; confirm the missing-runtime state (FR-004)
- [ ] V009 Repeat the DEVELOPMENT_PLAN.md alignment/comparison checks; Original meshes never used
