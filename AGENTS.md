# Project Guidelines

## Project Shape

- This repository is a Blender 3.6+ Python add-on, not a standalone Python application.
- Treat `biomechanics_addon/` as the source of truth. `biomechanics_addon.zip` is a generated install artifact; update it only when a task requires a distributable package.
- Use [DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md) as the behavioral handoff for current controls, invariants, core functions, validation, and next priorities.
- Follow [README.md](README.md) for source launch, reload, Blender MCP, packaging, and terminal-training workflows.

## Add-on Conventions

- Keep Blender metadata in `bl_info` and preserve the `bpy`-driven `register()`/`unregister()` lifecycle.
- Name operators `BIOMECHANICS_OT_*` with `bl_idname` values under `biomechanics.*`; name panels `BIOMECHANICS_PT_*`.
- Add every registerable Blender class to `CLASSES` in dependency order. Register in that order and unregister in reverse order.
- Use Blender properties and APIs for runtime behavior. Do not add production fallbacks that mock `bpy`; it is supplied by Blender.
- Keep alignment and comparison behavior on Original meshes; constrained interaction and training operate on Rigid meshes. Preserve the detailed invariants in [DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md).
- Treat [BONE_NEAREST_NEIGHBORS.md](BONE_NEAREST_NEIGHBORS.md) as geometric reference data, not an anatomical attachment or joint graph.
- Keep `bpy`, evaluated-mesh, modifier, and BVH work on Blender's main thread. Run expensive neural training in a separate Blender process through `tools/run_neural_training.ps1`, not a Python thread in the UI process.

## Contracts and Specs

- `biomechanics_addon/schemas.py` is the source of truth for package v2, dataset row v1, and model manifest v1. After changing it, run `python tools/export_json_schemas.py` and commit the regenerated `schemas/*.schema.json`; never edit those files by hand. Bump the schema version for any incompatible change.
- Start feature work from a spec: `specs/NNN-name/spec.md` (requirements `FR-xxx`), `plan.md`, and `tasks.md`. Check a task only when the code does it, and cite the `FR-xxx` it serves.
- Check plans against [.specify/memory/constitution.md](.specify/memory/constitution.md); update it in the same change when a rule here or in [DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md) changes.

## Validation

- Run `python -m compileall biomechanics_addon` for a host-independent syntax check. A normal Python import is not a valid test when `bpy` is unavailable.
- Run `python -m pytest -m "not blender"` (dependencies in `requirements-dev.txt`) for the bpy-free modules; CI runs it on every push. Tests load modules through `tools/_addon_import.py`; mark a test that needs `bpy` with `@pytest.mark.blender` so CI deselects it.
- Use the `Blender: Run Add-on from Source` VS Code task for development checks; reload an open Blender session with `tools/dev_load.py`.
- For Blender runtime, UI, registration, or training changes, run the relevant manual checks in [DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md) and [README.md](README.md). There is currently no automated Blender test suite.
## Local CI

`scripts/check.sh` runs what CI runs, on this Mac. `.githooks/pre-push` runs it before any push that updates `main`
and stops the push if a check fails; turn it on once per clone with `git config core.hooksPath .githooks`. The hook
checks this checkout, so it must be at the commit being pushed with nothing uncommitted. `git push --no-verify` skips
it.
