# Tasks: Bounded Two-Bone Movement Training

**Input**: [spec.md](spec.md), [plan.md](plan.md)

**Format**: `- [ ] T### [P?] [Story] Description (FR-xxx)`. `[P]` can run in parallel with
the task before it.

## Code state (checked 2026-11-05)

No task here is done. The plan refines the synchronous format-v1 trainer in
`biomechanics_addon/training.py` (`train_two_objects`), which existed from commit a99c904
(2026-08-16) and was removed with `tools/headless_train.py` in 5ec570b (2026-08-23). There is
no `BIOMECHANICS_OT_train_two_objects` operator, no modal training timer, no format-v2
Text-datablock result, and no `Re-score Constraints` action in the current add-on.

Related work that does exist, but does not meet these requirements as written:

- Bounded deterministic pose sampling, proxy/full-mesh provenance, and full-mesh boundary
  labels: the external neural pipeline, [002](../002-external-neural-constraint-training/tasks.md)
  (`biomechanics_addon/sampling.py`, `tools/generate_neural_dataset.py`).
- Tension-only springs with local attachment points, rest length, slack, and compliance:
  distance constraints in `biomechanics_addon/chain_solver.py` and the ligament data in
  `biomechanics_addon/ligament_atlas.py`. They act inside the interactive chain solver, not
  as a re-scoring evaluator over saved geometric samples (FR-018, FR-019, FR-021).

## Phase 1: Geometry and data contracts

- [ ] T001 [US1] Split proxy construction, pose generation, pose evaluation, serialization, and UI orchestration into separate units; never move Rigid sources (FR-001, FR-002)
- [ ] T002 [US1] Bounded proxy builder: verify face count, retry coarser, abort before sampling when over the hard budget; record proxy counts and settings (FR-003, FR-004)
- [ ] T003 [US1] Training format v2 with identity/fingerprint, transform, settings, proxy, per-pose, constraint-score, and summary sections in mm and degrees (FR-005, FR-006)
- [ ] T004 [US1] Neutral contact baseline and configurable overlap-growth tolerance (FR-007)

## Phase 2: Bounded and cancellable execution

- [ ] T005 [US1] Modal timer operator evaluating time-bounded batches per tick (FR-008)
- [ ] T006 [US1] Cancel via `Esc` and panel button with full cleanup and transform restore (FR-009)
- [ ] T007 [US1] Workload guard: planned count, proxy complexity, hard cap, explicit start; small coarse default (FR-010, FR-011)
- [ ] T008 [US1] Neutral first, coarse coupled 6-DOF grid, deterministic bounded boundary refinement (FR-012)

## Phase 3: Geometric evaluation and saved output

- [ ] T009 [US1] Cache the fixed proxy BVH once; per-pose metrics and failure reason without full-resolution meshes (FR-013, FR-014)
- [ ] T010 [US2] Final-validation action on selected boundary poses; mark proxy-only vs full-mesh; record mismatches (FR-015)
- [ ] T011 [US1] Save version-2 JSON to a Text datablock with completion, timing, counts, baseline, fingerprints, settings (FR-016)
- [ ] T012 [P] [US1] Properties and panel: defaults, planned count, progress, Start/Cancel, summary, Rigid-only selection (FR-017)

## Phase 4: Spring-ready constraint layer

- [ ] T013 [US3] Constraint-evaluator interface returning named energy, strain, and hard limits (FR-018)
- [ ] T014 [US3] Tension-only ligament springs in local attachment coordinates (FR-019)
- [ ] T015 [P] [US3] Pubic-symphysis 6-DOF spring evaluator for the later three-body pelvic ring (FR-020)
- [ ] T016 [US3] `Re-score Constraints` action; geometry cache invalidated by mesh or neutral-transform changes (FR-021)
- [ ] T017 [US3] Interaction queries the nearest valid low-energy pose once spring data is validated (FR-022)

## Phase 5: Documentation and cleanup

- [ ] T018 [P] README and DEVELOPMENT_PLAN updates for the workflow, format v2, invariants, and re-scoring (FR-023)
- [ ] T019 Remove or migrate format-v1 assumptions; clear errors for stale or partial data (FR-024)
- [ ] T020 Clean temporary objects, meshes, handlers, and timers on unregister/reload (FR-025)

## Verification (manual, in Blender; see plan.md)

- [ ] V001 `python -m compileall biomechanics_addon` after each phase
- [ ] V002 Repeated reloads leave no timers, handlers, proxy objects, or orphan meshes (FR-025)
- [ ] V003 Neutral-only run: transforms and mesh datablocks unchanged, proxy cap obeyed, baseline serialized (FR-001, FR-003, FR-007)
- [ ] V004 Small coupled grid: responsive, progress advances, cancel cleans up, counts match (FR-008, FR-009)
- [ ] V005 Oversized grid rejected before work begins (FR-010)
- [ ] V006 Full-mesh validation of boundary poses records mismatches (FR-015)
- [ ] V007 Two-stiffness re-score leaves collision metrics byte-for-byte unchanged (FR-019, FR-021)
