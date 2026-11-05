# Blender Biomechanics Constitution

Every rule below is already stated in [AGENTS.md](../../AGENTS.md),
[DEVELOPMENT_PLAN.md](../../DEVELOPMENT_PLAN.md), `biomechanics_addon/schemas.py`, or the
feature plans under [specs/](../../specs/); the source is named after each one. Where this
file and those disagree, those files win and this one is corrected.

## Core Principles

### I. Rigid sources are never changed by training or interaction

- Training never moves the Rigid source objects; source meshes and neutral transforms are
  preserved (specs/001 plan step 1). Neural labeling never mutates source Rigid meshes or the
  open `.blend` (specs/002 plan step 4).
- Only Original moves during alignment; Rigid never moves. Alignment includes rotation and
  translation, never scale, and Original objects move as one rigid group (DEVELOPMENT_PLAN
  Invariants).
- Constrained interaction accepts mesh objects from Rigid only. Movement, collision,
  contact, and spring calculations use Rigid meshes; Original remains alignment and
  comparison data (DEVELOPMENT_PLAN Invariants, AGENTS.md).

### II. Versioned contracts first, bpy-free

- Package, dataset, and model-manifest schemas are versioned and defined before behavior
  changes (specs/002 plan step 1).
- `biomechanics_addon/schemas.py` has no `bpy` dependency, so the add-on and external tools
  share it. External tools load bpy-free modules through `tools/_addon_import.py`, not
  `import biomechanics_addon`, which runs `__init__.py` and needs `bpy` (schemas.py,
  DEVELOPMENT_PLAN External Neural Constraint Pipeline).
- A trained model is activated only when its object names, geometry fingerprints, scene
  scale, and fixed transform match; stale or incompatible models are never activated
  (specs/002 plan step 12, DEVELOPMENT_PLAN Training workflow).
- `schemas/*.schema.json` are generated from `schemas.py` by
  `tools/export_json_schemas.py`; Python is authoritative for cross-field rules (README
  Contracts).

### III. Bounded, deterministic, resumable runs

- No dense unbounded `steps^6` grids: coarse deterministic sampling plus bounded refinement
  (specs/001 Decisions). Sampling uses fixed seeds and deterministic ordering; active
  learning bounds rounds, samples, runtime, and seed (specs/002 plan steps 6, 8).
- Long jobs checkpoint atomically and resume; a partial model bundle is never treated as
  publishable (specs/002 plan steps 6, 11, 18; README One-Click Neural Training).

### IV. Units: millimeters and degrees

- User-facing linear measurements use millimeters and are converted through the Blender
  scene unit scale for transform calculations (DEVELOPMENT_PLAN Invariants).
- Stored poses use translation in millimeters and rotation in degrees (specs/001 plan
  step 3; specs/002 plan step 1).

### V. Geometric feasibility is not anatomical truth

- Learned and sampled results describe geometric feasibility under the stated label rule,
  not validated physiology, anatomical stability, or an exact collision proof (specs/001
  plan step 4; specs/002 Decisions; DEVELOPMENT_PLAN External Neural Constraint Pipeline).
- Proxy and full-mesh labels are always marked and never silently mixed (specs/002 plan
  step 7).
- `BONE_NEAREST_NEIGHBORS.md` is geometric reference data, not an anatomical attachment or
  joint graph (AGENTS.md).

## Blender Add-on Constraints (AGENTS.md)

- `biomechanics_addon/` is the source of truth; `biomechanics_addon.zip` is a generated
  install artifact.
- Keep `bl_info` and the `bpy`-driven `register()`/`unregister()` lifecycle. Operators are
  `BIOMECHANICS_OT_*` with `bl_idname` under `biomechanics.*`; panels are
  `BIOMECHANICS_PT_*`. Every registerable class is in `CLASSES` in dependency order,
  registered in that order and unregistered in reverse.
- No production fallbacks that mock `bpy`.
- `bpy`, evaluated-mesh, modifier, and BVH work stays on Blender's main thread. Expensive
  neural training runs in a separate process (`tools/run_neural_training.ps1`), not a
  Python thread in the UI process.
- Every temporary display change is reversible and leaves no `_biomechanics_previous_*`
  properties behind (DEVELOPMENT_PLAN Invariants).

## Development Workflow

- `DEVELOPMENT_PLAN.md` is the behavioral handoff for controls, invariants, core functions,
  validation, and next priorities (AGENTS.md).
- Validation: `python -m compileall biomechanics_addon` for a host-independent syntax check;
  host tests for bpy-free modules; for Blender runtime, UI, registration, or training
  changes, the manual checks in DEVELOPMENT_PLAN.md and README.md (AGENTS.md). CI runs the
  host tests and the schema drift check (`.github/workflows/ci.yml`).
- Feature work is specified under `specs/NNN-name/` as `spec.md` (what and why, FR-xxx),
  `plan.md` (how), and `tasks.md` (checked only where the code shows the task done).

## Governance

Amend this file in the same change as the rule it reflects in AGENTS.md or
DEVELOPMENT_PLAN.md. Plans and reviews check new work against these principles.

**Version**: 1.0.0 | **Ratified**: 2026-11-05 | **Last Amended**: 2026-11-05
