# Feature Specification: External Neural Constraint Training

**Feature**: `002-external-neural-constraint-training`

**Created**: 2026-08-16

**Status**: Mostly implemented; four tasks partial and the Blender runtime verification open (see [tasks.md](tasks.md))

**Input**: The original plan, now [plan.md](plan.md). Everything below is derived from that
text; nothing is added beyond it.

**Contracts**: [schemas/](../../schemas/) (JSON Schema, generated from
`biomechanics_addon/schemas.py`)

## User Scenarios & Testing

### User Story 1 - Export a pair and get versioned, checkable artifacts (Priority: P1)

A user selects a fixed and a moving Rigid mesh (first model: sacrum fixed, L5 moving) and
exports a training package. Every artifact downstream (package, dataset rows, model
manifest) follows a versioned schema, so stale or mismatched data is caught.

**Why this priority**: Contracts come before behavior; every later stage reads them.

**Independent Test**: Export L5/sacrum and inspect the package; run the host schema tests.

**Acceptance Scenarios**:

1. **Given** a Rigid fixed/moving pair, **When** the user exports, **Then** package v2
   records names, matrices, scale, fingerprints, the ±10 mm/±10° range, and the 50 mm joint
   radius, and the source Rigid objects are unchanged.
2. **Given** identical objects, stale transforms, an unsupported scale, or an unwritable
   folder, **When** the user exports, **Then** export is rejected before writing.

---

### User Story 2 - Generate labels and train a model outside the UI (Priority: P1)

Background Blender labels poses with authoritative geometry, and ordinary Python/PyTorch
trains a small model and exports it to ONNX, resumably and reproducibly.

**Why this priority**: Without a trustworthy model nothing can be imported.

**Independent Test**: Interrupt and resume dataset generation; train; check parity and
holdout metrics.

**Acceptance Scenarios**:

1. **Given** an interrupted dataset run, **When** it is resumed, **Then** pose ids are
   deterministic, there are no duplicates, chunks are atomic, sample counts are bounded,
   classes are balanced, and proxy/full-mesh provenance is kept.
2. **Given** a trained model, **When** it is exported, **Then** PyTorch and ONNX Runtime
   agree on random, boundary, and extreme poses before the bundle is published atomically.
3. **Given** an independently generated full-mesh holdout, **When** the threshold is
   calibrated, **Then** there are no false-valid predictions on the acceptance set,
   confidence intervals are reported, and the 95th-percentile boundary localization error
   is ≤0.5 mm; otherwise the model is not accepted.

---

### User Story 3 - Import a model and move the bone continuously (Priority: P2)

The user imports `model_manifest.json` in Blender and drags the target; L5 follows to the
farthest conservatively valid pose along the path instead of snapping between samples.

**Why this priority**: This is the user-visible result, but it depends on stories 1 and 2.

**Independent Test**: Import good and bad bundles; drag L5 along single-axis and coupled
paths.

**Acceptance Scenarios**:

1. **Given** a malformed, partial, stale-fingerprint, wrong-pair, wrong-scale, out-of-range,
   or missing-ONNX bundle, **When** it is imported, **Then** it is rejected without
   disturbing legacy interaction.
2. **Given** an active model, **When** the target moves along an axis or a coupled path,
   **Then** motion is smooth and monotonic, there is no 5 mm snapping, no predicted-invalid
   interval is crossed, the target stays at the request, and L5 stays constrained.
3. **Given** a request outside ±10 mm/±10°, **When** it is evaluated, **Then** it is rejected
   rather than extrapolated.
4. **Given** no ONNX Runtime, **When** the panel is used, **Then** neural controls are
   disabled with a clear state and the fallback behavior remains.

---

### User Story 4 - Verify a pose exactly on demand (Priority: P3)

The user runs an exact full-mesh check on the current pose and sees the model's source,
confidence, predicted clearance, and whether projection happened.

**Why this priority**: Interactive inference is not a collision proof; users need a way to
check.

**Independent Test**: Exact-check neutral, interior, projected boundary, invalid, and random
trajectory poses.

**Acceptance Scenarios**:

1. **Given** any current pose, **When** the user requests exact validation, **Then** a
   full-mesh Blender check reports the result; disagreements lead to recalibration or
   retraining, not special cases.

---

### Edge Cases

- A disconnected valid region lies beyond an invalid interval: projection must not jump to it.
- Neutral already overlaps: the baseline-overlap rule is kept for compatibility, and
  clearance is distinguished from overlap/contact state.
- Attached followers move after the moving bone and never affect model validity.
- Original meshes never take part in neural training or constrained movement.

## Requirements

### Functional Requirements

**Contracts and environment gates**

- **FR-001**: Package, dataset, and model-manifest schemas MUST be versioned and defined
  before behavior changes. Package v2: object names, neutral matrices, scene scale,
  per-axis bounds, joint radius, deterministic seed, proxy/full-mesh settings, geometry
  fingerprints. Dataset v1: one row per local 6-DOF pose with translation (mm), Euler XYZ
  rotation (degrees), validity, non-overlap clearance (mm), overlap metrics, label source,
  and split/group id. Model manifest v1: normalization, ONNX filename/opset, input/output
  names, object/fingerprint compatibility, thresholds, metrics, and the 0.5 mm target.
- **FR-002**: The external training environment MUST pin `numpy`, `torch`, `onnx`, and
  `onnxruntime`, with a diagnostic that reports Python, CPU/GPU availability, package
  versions, and ONNX export/runtime parity. Exported inference MUST pass on CPU ONNX Runtime.
- **FR-003**: A Blender ONNX compatibility gate MUST report embedded Python version,
  architecture, runtime/import failures, and execution providers; CPU `onnxruntime` is
  installed into a Blender-specific user module directory by a helper script, never bundled
  in the add-on ZIP, and GPU inference is not required.
- **FR-004**: Without ONNX Runtime, neural controls MUST be disabled and the non-neural
  behavior retained.

**Label generation**

- **FR-005**: Geometry packaging, proxy building, pose evaluation, fingerprinting, and
  serialization MUST be reusable functions; source Rigid meshes and the open `.blend` are
  never mutated; actual proxy counts and neutral overlap/contact baselines are recorded.
- **FR-006**: Export MUST emit package v2 plus `training_input.blend` and run commands, and
  MUST reject identical objects, stale transforms, unsupported scales, and unwritable
  output folders before export.
- **FR-007**: The background-Blender generator MUST use deterministic Sobol/Latin-hypercube
  coverage, neutral and axis anchors, balanced valid/invalid sampling, and bounded local
  refinement where labels differ, writing chunked compressed NPZ data and progress metadata
  atomically so interrupted jobs resume.
- **FR-008**: Labels MUST distinguish non-overlap clearance from overlap/contact state, use
  full Rigid geometry for all holdout samples and uncertain/boundary samples, and mark every
  row `proxy` or `full_mesh`.
- **FR-009**: Optional active learning MUST score candidates in normal Python, label
  uncertain poses with full geometry in background Blender, merge without duplicate pose
  ids, and retrain, with bounded rounds, samples, runtime, and seed.

**External training**

- **FR-010**: The trainer MUST validate schemas/fingerprints, group nearby/refined samples
  to prevent split leakage, fit normalization on the training split only, and balance
  boundary/valid/invalid examples, using a small CPU-friendly two-head MLP (validity logit,
  non-negative clearance).
- **FR-011**: Training MUST use weighted binary cross-entropy for validity and masked robust
  regression for clearance, weight full-mesh and boundary samples higher, and calibrate a
  conservative threshold on the full-mesh holdout that favors avoiding false-safe errors.
- **FR-012**: Training MUST save checkpoints, loss curves, confusion matrices, boundary
  errors, and configuration.
- **FR-013**: Export MUST produce ONNX with a fixed `[batch, 6]` float32 input and named
  validity-logit/clearance outputs, pass PyTorch/ONNX parity on random, boundary, and
  extreme poses, and publish `constraint_model.onnx`, `model_manifest.json`, and
  `metrics.json` atomically as one bundle.

**Blender import and inference**

- **FR-014**: A model-import operator MUST validate the schema, sibling ONNX file, object
  names, fingerprints, neutral transforms, scene scale, range, model I/O, and ONNX Runtime
  availability, and MUST never activate a stale or incompatible model.
- **FR-015**: `neural_constraints.py` MUST lazily import ONNX Runtime, cache one CPU session
  per model path, invalidate the cache on reload/model change, and keep `bpy` access in
  callers so core helpers are host-testable.
- **FR-016**: Interaction MUST reject requests outside the trained range, accept confidently
  valid requests, and otherwise project from the last accepted pose (linear translation,
  quaternion slerp, batched bisection) to the farthest conservative valid point, stopping
  when the remaining combined interval is ≤0.5 mm with rotation measured as
  `radius_mm * angle_radians` at 50 mm; it MUST NOT jump across an invalid interval.
- **FR-017**: The target Empty MUST stay at the requested pose while the moving bone takes
  the inferred pose; Live Solve, reset/commit, point drag, and follower movement are kept;
  followers never affect validity; without a compatible model, interaction falls back to
  format-v1 discrete candidates or scalar limits.
- **FR-018**: An exact-validation action and a status display MUST show model source,
  confidence, predicted clearance, whether projection occurred, and compatibility errors;
  interactive inference is not presented as an exact collision proof.

**UI, orchestration, lifecycle**

- **FR-019**: The UI MUST separate `Geometric Dataset`, `External Neural Model`, and legacy
  `Discrete Training`; grid step controls are not exposed as neural resolution; ONNX
  sessions and temporary state are cleared on unregister/reload.
- **FR-020**: An orchestrator script MUST discover Blender, create/reuse the virtual
  environment, run label generation, training, and optional bounded active learning, and
  print artifact paths and metrics; each stage is independently runnable/resumable,
  propagates nonzero exits, and never writes partial final artifacts.
- **FR-021**: README and DEVELOPMENT_PLAN MUST document setup, commands, schemas, inference
  semantics, the 0.5 mm metric, compatibility/fallback, and learned feasibility versus
  anatomical truth; generated datasets, checkpoints, and model binaries stay out of source
  control except small test fixtures.

### Key Entities

- **Package v2**, **Dataset row v1**, **Model manifest v1**: see [schemas/](../../schemas/).
- **Model bundle**: `constraint_model.onnx`, `model_manifest.json`, `metrics.json`,
  published together.
- **Pose**: neutral-local `[tx, ty, tz, rx, ry, rz]` in mm and degrees.

## Success Criteria

- **SC-001**: No false-valid predictions at the calibrated threshold on the full-mesh
  acceptance set, with confidence intervals reported.
- **SC-002**: 95th-percentile boundary localization error ≤0.5 mm in the combined metric.
- **SC-003**: Every malformed or incompatible bundle in US3 scenario 1 is rejected.
- **SC-004**: Source Rigid objects are byte-for-byte/transform unchanged after export and
  labeling.

## Assumptions

- First model: fixed sacrum, moving L5, Rigid collection only, ±10 mm and ±10° per local axis.
- 0.5 mm (≈0.573° at 50 mm) is an empirical acceptance target, not a guarantee between
  sampled poses.
- Background Blender is used only for geometry labels; training runs in ordinary Python.
- Output is validity plus non-overlap clearance; correction is conservative path projection,
  not a corrected-pose network.
- Results describe geometric compatibility under the label rule; ligaments, cartilage,
  loads, pain-free range, and anatomical stability are out of scope.
- Three-bone pelvic models, spring constraints, and multi-joint networks are deferred; the
  manifest and inference API stay generic over parent/fixed and child/moving joints.
