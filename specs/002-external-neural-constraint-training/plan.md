# Implementation Plan: External Neural Constraint Training

**Feature**: `002-external-neural-constraint-training` | **Created**: 2026-08-16 | **Spec**: [spec.md](spec.md) | **Tasks**: [tasks.md](tasks.md)

**Status**: Mostly implemented; four tasks partial and the Blender runtime verification open, see [tasks.md](tasks.md)

This is the original technical plan, moved from `.github/prompts/` without edits to its steps. Its file paths (`c:/src/...`) are from the Windows checkout where it was written. Requirements (FR-xxx) are in `spec.md`; tasks and their state in `tasks.md`. Constitution: [.specify/memory/constitution.md](../../.specify/memory/constitution.md).

## Summary

Build a hybrid L5/sacrum constraint system in which interactive Blender only exports geometry and runs a small ONNX model, background Blender produces authoritative geometric labels, and ordinary Python/PyTorch performs all neural-network training. Replace discrete nearest-sample snapping with continuous, path-conservative inference over a ±10 mm/±10° domain, using a 50 mm joint radius and a 0.5 mm combined pose-distance target. Preserve format-v1 discrete training as a fallback until the neural path passes holdout and Blender runtime validation.

**Steps**

### Phase 1: Contracts and environment gates
1. Define versioned package, dataset, and model-manifest schemas before changing behavior. Package v2 records fixed/moving object names, neutral matrices, scene scale, per-axis ±10 mm/±10° bounds, 50 mm joint radius, deterministic seed, proxy/full-mesh settings, and geometry fingerprints. Dataset v1 stores one row per local 6-DOF pose with translation in mm, Euler XYZ rotation in degrees, validity, non-overlap clearance in mm, overlap metrics, label source, and split/group id. Model manifest v1 stores normalization, ONNX filename/opset, input/output names, object/fingerprint compatibility, thresholds, training/validation metrics, and the 0.5 mm acceptance target.
2. Add a checked external Python environment for model development with pinned `numpy`, `torch`, `onnx`, and `onnxruntime` dependencies. Add a diagnostic command that reports Python, CPU/GPU availability, package versions, and ONNX export/runtime parity. Training may use CPU or GPU; exported inference must pass CPU ONNX Runtime.
3. Add a Blender ONNX compatibility gate that reports Blender's embedded Python version, architecture, Visual C++ runtime/import failures, and available execution providers. Install CPU `onnxruntime` into a Blender-specific user module directory through a dedicated PowerShell helper; do not bundle native wheels in the add-on ZIP or require GPU inference. If ONNX Runtime is unavailable, disable neural controls and retain format-v1 discrete/scalar behavior.

### Phase 2: Reliable external label generation
4. Refactor `biomechanics_addon/training.py` into reusable geometry-package, proxy-build, pose-evaluation, fingerprint, and serialization functions while preserving the existing UI trainer. Never mutate source Rigid meshes or the open `.blend`; record actual proxy counts and neutral overlap/contact baselines.
5. Extend `BIOMECHANICS_OT_export_training_package` to emit package v2 for the selected Rigid fixed/moving pair. Keep `training_input.blend`, but add immutable fingerprints and neural sampling settings; generate commands for dataset generation and complete pipeline execution. Reject identical objects, stale transforms, unsupported scales, and unwritable output folders before export.
6. Add a background-Blender dataset generator that loads only the exported objects and labels poses. Replace the Cartesian `steps^6` grid with deterministic Sobol/Latin-hypercube coverage, explicit neutral and axis anchors, balanced valid/invalid sampling, and bounded local refinement around cells or pose pairs whose labels differ. Write chunked/compressed NPZ data plus progress/checkpoint metadata atomically so interrupted jobs can resume.
7. Improve labels before treating them as neural ground truth. Preserve the current baseline-overlap rule for compatibility, but distinguish non-overlap clearance from overlap/contact state instead of calling overlap clearance zero. Use proxy geometry for broad sampling and full Rigid geometry for all holdout samples plus uncertain/boundary samples. Mark every row `proxy` or `full_mesh`; never silently mix their accuracy claims.
8. Add an optional active-learning loop: train an initial model, score an unlabeled candidate pool in normal Python, write uncertain/near-threshold poses, invoke background Blender to label those poses with full geometry, merge without duplicate pose ids, and retrain. Bound rounds, samples, runtime, and random seed so runs are reproducible and stoppable.

### Phase 3: External PyTorch training
9. Add a normal-Python trainer that validates schemas/fingerprints, groups nearby/refined samples to prevent train/validation leakage, fits normalization from the training split only, and balances boundary/valid/invalid examples. Use a small CPU-friendly MLP with shared hidden layers and two heads: a validity logit and nonnegative clearance estimate for non-overlapping poses.
10. Train with weighted binary cross-entropy for validity and masked robust regression loss for clearance. Give full-mesh and boundary samples higher authority than proxy interior samples. Calibrate a conservative validity threshold on the full-mesh holdout, prioritizing false-safe errors over false-invalid errors; save checkpoints, loss curves, confusion matrices, boundary errors, and configuration.
11. Export the best model to ONNX with fixed `[batch, 6]` float32 input and named validity-logit/clearance outputs. Run PyTorch-versus-ONNX parity tests over random, boundary, and extreme poses before publishing `constraint_model.onnx`, `model_manifest.json`, and `metrics.json` atomically as one model bundle.

### Phase 4: Blender model import and inference
12. Add a model-import operator because the current add-on cannot import terminal artifacts. The operator selects `model_manifest.json`, validates schema, sibling ONNX file, object names, fingerprints, neutral transforms, scene scale, range, model I/O, and ONNX Runtime availability, then stores a portable model path and concise status on the scene. Never activate stale/incompatible models.
13. Add `biomechanics_addon/neural_constraints.py` with lazy ONNX Runtime import, one cached CPU `InferenceSession` per model path, manifest parsing, normalization, batched prediction, cache invalidation on reload/model change, and actionable errors. Keep all `bpy` access in callers so core manifest/math helpers can be tested in host Python.
14. Replace neural interaction snapping with path-conservative projection. Convert the requested target to the trained neutral-local 6-DOF representation; reject extrapolation outside ±10 mm/±10°. If the request is confidently valid, accept it. Otherwise interpolate translation linearly and rotation with quaternion slerp from the last accepted pose toward the request, use batched bisection/model queries to find the farthest conservative valid point, and stop when the remaining combined pose interval is ≤0.5 mm, where rotational distance is `radius_mm * angle_radians` with radius 50 mm. Do not jump across an invalid interval to a disconnected valid region.
15. Keep the target Empty at the requested pose and move L5 to the inferred constrained pose. Preserve Live Solve, reset/commit, point drag, and explicit follower movement. Model inference constrains only the trained fixed/moving pair; attachment followers move afterward and never affect model validity. Fall back to format-v1 discrete candidates or scalar limits when no compatible neural model is active.
16. Add an explicit exact-validation action for the current pose and a diagnostic overlay/status showing model source, confidence, predicted clearance, whether projection occurred, and compatibility errors. Do not claim every interactive inference is an exact collision proof; reserve full-mesh Blender checks for validation, uncertain poses, and user-requested verification unless profiling proves they are fast enough for live use.

### Phase 5: UI, orchestration, and lifecycle
17. Update properties/panels/operators to separate `Geometric Dataset`, `External Neural Model`, and legacy `Discrete Training` workflows. Show fixed/moving pair, range, joint radius, export folder, model path/status, and import/clear/verify commands; avoid exposing grid step controls as neural resolution. Register new operators in dependency order and clear ONNX sessions/temporary state during unregister/reload.
18. Add a PowerShell orchestrator that discovers Blender, creates/reuses the external virtual environment, runs background label generation, launches PyTorch training, optionally performs bounded active-learning rounds, and prints artifact paths and metrics. Each stage must be independently runnable/resumable, propagate nonzero exits, and avoid writing partial final artifacts.
19. Update `README.md` with setup and exact commands; update `DEVELOPMENT_PLAN.md` with schemas, inference semantics, 0.5 mm metric, compatibility/fallback behavior, and the distinction between learned geometric feasibility and anatomical truth. Keep generated datasets, checkpoints, and model binaries out of source control by default; commit only small fixtures if tests need them.

**Relevant files**
- `c:/src/blender-biomechanics/biomechanics_addon/training.py` — split and strengthen geometry labeling, fingerprints, and schemas while retaining legacy compatibility.
- `c:/src/blender-biomechanics/biomechanics_addon/operators.py` — export package v2; add model import, clear, and exact-pose verification operators.
- `c:/src/blender-biomechanics/biomechanics_addon/interaction.py` — route compatible models through continuous path projection and retain discrete/scalar fallback.
- `c:/src/blender-biomechanics/biomechanics_addon/neural_constraints.py` — new lazy ONNX session, manifest, normalization, inference, and projection helpers.
- `c:/src/blender-biomechanics/biomechanics_addon/properties.py` — model path/status, neural settings, callbacks, and cleanup.
- `c:/src/blender-biomechanics/biomechanics_addon/panels.py` — separate export/model/legacy workflows and display compatibility/inference state.
- `c:/src/blender-biomechanics/biomechanics_addon/__init__.py` — register new operators and preserve lifecycle ordering.
- `c:/src/blender-biomechanics/tools/headless_train.py` — retain legacy worker; reuse loading helpers where practical.
- `c:/src/blender-biomechanics/tools/generate_neural_dataset.py` — new background-Blender adaptive label generator with resume/checkpoints.
- `c:/src/blender-biomechanics/tools/train_constraint_model.py` — new normal-Python PyTorch training, calibration, metrics, and ONNX export.
- `c:/src/blender-biomechanics/tools/run_neural_training.ps1` — new resumable end-to-end orchestration.
- `c:/src/blender-biomechanics/tools/install_blender_onnxruntime.ps1` — new embedded-Python compatibility/install diagnostic.
- `c:/src/blender-biomechanics/requirements-neural.txt` — pinned external training dependencies.
- `c:/src/blender-biomechanics/tests/` — new host-Python schema, normalization, projection, trainer, and ONNX parity tests using small fixtures.
- `c:/src/blender-biomechanics/README.md` and `c:/src/blender-biomechanics/DEVELOPMENT_PLAN.md` — workflow, contracts, guarantees, and limitations.

**Verification**
1. Run host-Python unit tests for schema round trips, fingerprints, normalization, grouped splits, 6-DOF pose metric, conservative path projection, out-of-range rejection, manifest validation, and PyTorch/ONNX parity; run `python -m compileall biomechanics_addon tools`.
2. Export L5/sacrum and confirm package v2 names, matrices, scale, fingerprints, ±10 mm/±10° range, 50 mm radius, and source Rigid objects remain byte-for-byte/transform unchanged.
3. Interrupt and resume dataset generation; verify deterministic pose ids, no duplicates, atomic chunks, bounded sample counts, balanced classes, and proxy/full-mesh provenance.
4. Hold out independently generated full-mesh poses, especially near the boundary. Require no false-valid predictions at the calibrated threshold on the acceptance set, report (not hide) confidence intervals, and require 95th-percentile boundary localization error ≤0.5 mm in the combined metric. Failure blocks model activation as an accepted model.
5. Verify malformed, partial, stale-fingerprint, wrong-pair, wrong-scale, out-of-range, and missing-ONNX bundles are rejected in Blender without disturbing legacy interaction.
6. In Blender, compare requested versus constrained L5 poses along all translation/rotation axes and mixed coupled paths. Confirm smooth monotonic motion, no 5 mm snapping, no crossing of predicted-invalid intervals, target remains requested while L5 remains constrained, and reset/commit/reload work.
7. Run exact full-mesh checks on neutral, accepted interior, projected boundary, intentionally invalid, and random trajectory poses; record disagreements and tighten calibration/retrain rather than special-casing individual poses.
8. Profile CPU ONNX inference and batched bisection in Blender; target responsive viewport updates and cache one session. Verify ONNX Runtime absence produces a clear disabled state and format-v1/scalar fallback.
9. Repeat existing alignment/comparison/manual checks in `DEVELOPMENT_PLAN.md`; verify Original meshes never participate in neural training or constrained movement and attached bones do not alter L5/sacrum validity.

**Decisions**
- First model: fixed sacrum, moving L5, Rigid collection only, ±10 mm and ±10° on every local axis.
- Resolution metric: 0.5 mm translation and 0.5 mm equivalent rotational arc using a stored 50 mm radius (`0.5 / 50` rad ≈ 0.573°). This is an empirical acceptance target, not a mathematical guarantee between all sampled poses.
- Background Blender is allowed only for authoritative geometry labeling; neural training and model evaluation tooling run in an ordinary external Python environment.
- Model output is validity plus non-overlap clearance. Correction uses conservative path projection, not a direct corrected-pose network.
- Blender inference uses CPU ONNX Runtime; training may use CPU or GPU. Native ONNX dependencies are installed separately and are not bundled with the add-on.
- Neural results describe geometric compatibility under the chosen label rule. Ligaments, cartilage, loads, pain-free range, and anatomical stability are excluded from this milestone.
- Three-bone pelvic-ring models, spring constraints, and generalized multi-joint networks are deferred until the two-bone L5/sacrum pipeline meets acceptance criteria.
- Preserve future constrained-IK compatibility: model manifests define parent/fixed and child/moving joint frames without hard-coding L5/sacrum in neural core APIs; inference exposes batched validity, clearance, and pose-range queries through a generic joint-constraint interface. A later chain solver will optimize all joint poses toward an end-effector target while querying one model per trained joint, enforcing non-adjacent collision and closed-loop constraints globally. Pairwise neural models do not themselves propagate a chain or guarantee a globally feasible pose.
