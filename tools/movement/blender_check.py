"""Check the Movement box against a real .blend, without the Blender window.

    /Applications/Blender.app/Contents/MacOS/Blender -b "<file.blend>" --python tools/movement/blender_check.py -- [--from Scan] [--to "pose"] [--solver]

Loads the add-on from this checkout, picks the two poses under Compare, and runs every piece
of the Movement box once: the rig data, breakdown colours, key joints and their slider, the
mixer, the joint gap map, the panel (drawn into a stand-in layout that checks property and
operator names), and the report. With --solver it also runs the solver tests in the repo's
.venv (a few minutes), loads their poses and writes the report again with them in.

Nothing is saved to the .blend. Prints one CHECK line per piece and the main numbers; the exit
code is the number of failed pieces. The report lands in biomechanics_cache/movement_report.html.
"""

import argparse
import json
import runpy
import subprocess
import sys
import traceback
from pathlib import Path

import bpy  # pyright: ignore[reportMissingImports]

REPO = Path(__file__).resolve().parents[2]
failed = []


def check(name):
    def wrap(function):
        try:
            note = function()
            print(f"CHECK ok    {name}" + (f": {note}" if note else ""), flush=True)
        except Exception:  # noqa: BLE001 - every piece is tried, failures are listed at the end
            failed.append(name)
            print(f"CHECK FAIL  {name}\n{traceback.format_exc()}", flush=True)
        return function

    return wrap


ICONS = set(bpy.types.UILayout.bl_rna.functions["label"].parameters["icon"].enum_items.keys())


class Layout:
    """Stand-in for a UILayout: accepts the calls panels make and checks the names and icons they use."""

    def __init__(self, counts=None):
        self.counts = counts if counts is not None else {"prop": 0, "operator": 0, "label": 0}

    @staticmethod
    def _icon(kwargs):
        assert kwargs.get("icon", "NONE") in ICONS, f"no icon {kwargs.get('icon')!r} in this Blender"

    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)

    def _child(self, *_args, **_kwargs):
        return Layout(self.counts)

    box = row = column = split = grid_flow = column_flow = _child

    def separator(self, *_args, **_kwargs):
        return None

    def label(self, *_args, **kwargs):
        self.counts["label"] += 1
        self._icon(kwargs)
        assert isinstance(kwargs.get("text", ""), str)

    def prop(self, data, name, **kwargs):
        self.counts["prop"] += 1
        self._icon(kwargs)
        assert hasattr(data, name), f"no property {name!r}"

    def operator(self, idname, **kwargs):
        self.counts["operator"] += 1
        self._icon(kwargs)
        category, _dot, function = idname.partition(".")
        operator = getattr(getattr(bpy.ops, category), function)
        operator.get_rna_type()  # raises when the operator is not registered
        return type("OperatorProperties", (), {})()


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--from", dest="start", default=None)
    parser.add_argument("--to", dest="target", default=None)
    parser.add_argument("--solver", action="store_true")
    args = parser.parse_args(argv)

    runpy.run_path(str(REPO / "tools" / "dev_load.py"))
    from biomechanics_addon import ct_movement, ct_poses, ct_rig  # pyright: ignore[reportMissingImports]
    from biomechanics_addon import movement_math as mm  # pyright: ignore[reportMissingImports]

    scene = bpy.context.scene
    names = ct_poses.pose_names(scene)
    print(f"file: {bpy.data.filepath}\nposes: {names}", flush=True)
    if len(names) < 2:
        print("CHECK FAIL  fewer than two saved poses in this file")
        sys.exit(1)
    start = args.start or ("Scan" if "Scan" in names else names[0])
    saved_to = getattr(scene, "biomechanics_pose_b", "")
    target = args.target or (saved_to if saved_to in names and saved_to != start else next(n for n in reversed(names) if n != start))
    scene.biomechanics_pose_a = start
    scene.biomechanics_pose_b = target
    print(f"pair: {start} -> {target}", flush=True)
    state = {}

    @check("rig data")
    def _():
        s = ct_movement.static(scene, refresh=True)
        rig = s["rig"]
        state["rig"] = rig
        return (f"{len(rig.names)} bones, {len(s['lefts'])} mirror planes, {len(s['ups'])} disc normals, {len(s['joint_points'])} joint centres, "
                f"{len(s['rib_joints'])} rib joints, {len(s['strings'])} strings, {s['mm']:g} mm per unit")

    @check("pose pair")
    def _():
        first, second, pose_a, pose_b = ct_movement.compare_poses(scene)
        rows = mm.decompose(state["rig"], pose_a, pose_b)
        top = sorted(rows, key=lambda r: -r["degrees"])[:5]
        return "largest turns " + ", ".join(f"{r['label']} {r['degrees']:.1f} deg" for r in top)

    @check("breakdown colours")
    def _():
        scene.biomechanics_move_breakdown = True
        for part, _label, _tip in ct_movement.PARTS:
            scene.biomechanics_move_part = part
        scene.biomechanics_move_breakdown = False

    @check("key joints and slider")
    def _():
        assert bpy.ops.biomechanics.move_key_rank() == {"FINISHED"}
        key = ct_movement._state["key"]
        scene.biomechanics_move_key_count = min(3, len(key["rows"]))
        scene.biomechanics_move_key_count = 0
        return f"{len(key['rows'])} ranked, first three " + ", ".join(f"{r['label']} ({r['explained'] * 100:.0f}%)" for r in key["rows"][:3])

    @check("mixer")
    def _():
        scene.biomechanics_mix_on = True
        assert bpy.ops.biomechanics.mix_set(value=1.0) == {"FINISHED"}
        assert bpy.ops.biomechanics.mix_solo(region=1, column=0) == {"FINISHED"}
        assert bpy.ops.biomechanics.mix_solo(region=5, column=-1) == {"FINISHED"}
        assert bpy.ops.biomechanics.mix_set(value=0.0) == {"FINISHED"}
        scene.biomechanics_mix_pelvis = 1.0
        scene.biomechanics_mix_on = False

    @check("joint gap map")
    def _():
        scene.biomechanics_move_gaps = True
        assert bpy.ops.biomechanics.move_gaps_refresh() == {"FINISHED"}
        gaps = ct_movement._state["gaps"]
        scene.biomechanics_move_gaps = False
        return None if gaps is None else f"{len(gaps)} entries" if hasattr(gaps, "__len__") else "measured"

    @check("panel")
    def _():
        for name in ("breakdown", "key", "mixer", "gaps", "solver"):
            setattr(scene, f"biomechanics_move_show_{name}", True)
        counts = {"prop": 0, "operator": 0, "label": 0}
        for breakdown, mix, gaps in ((False, False, False), (True, True, True)):
            scene.biomechanics_move_breakdown = breakdown
            scene.biomechanics_mix_on = mix
            scene.biomechanics_move_gaps = gaps
            ct_movement.draw(Layout(counts), scene)
        scene.biomechanics_move_breakdown = scene.biomechanics_mix_on = scene.biomechanics_move_gaps = False
        return f"{counts['prop']} properties, {counts['operator']} buttons, {counts['label']} labels drawn"

    @check("poses box still draws")
    def _():
        context = type("Context", (), {"scene": scene})()
        ct_poses.draw_poses(Layout(), context)

    @check("report")
    def _():
        path, result = ct_movement.build_report(scene)
        state["result"] = result
        return f"{path} ({Path(path).stat().st_size // 1024} KB)"

    if args.solver:
        @check("solver tests")
        def _():
            cache = str(Path(ct_movement.export_path(scene)).parent)
            command = [ct_rig.solver_python(scene), str(REPO / "tools" / "movement" / "solver_tests.py"), "--cache", cache, "--from", start, "--to", target]
            done = subprocess.run(command, cwd=str(REPO), capture_output=True, text=True)
            print(done.stdout[-6000:], flush=True)
            if done.returncode != 0:
                raise RuntimeError(done.stderr[-4000:])

        @check("load solver poses")
        def _():
            before = set(ct_poses.pose_names(scene))
            added = ct_movement.load_solver_poses(scene)
            assert added and set(added) <= set(ct_poses.pose_names(scene))
            for name in added:  # the file is not saved, but leave the pose list as it was anyway
                if name not in before:
                    ct_poses.delete_pose(scene, name)
            return ", ".join(added)

        @check("report with solver tests")
        def _():
            path, result = ct_movement.build_report(scene)
            state["result"] = result
            assert "followers" in result and "fit" in result, "the solver results did not reach the report"
            return path

    result = state.get("result")
    if result:
        summary = {
            "pair": [result["from"], result["to"]],
            "top_joints": [[r["label"], round(r["degrees"], 1), [[p[0], round(p[1], 1), p[2]] for p in r["parts"]]] for r in sorted(result["breakdown"], key=lambda r: -r["degrees"])[:12]],
            "key": [[r["label"], round(r["explained"], 3)] for r in result["key"]["rows"][:10]],
            "posture": {side: {k: v for k, v in result["posture"][side].items() if k not in ("levels", "rib_hump")} for side in ("from", "to")},
            "muscles": [[m["muscle"], {k: round(v["change"], 3) for k, v in m.items() if isinstance(v, dict)}] for m in (result.get("muscles") or [])[:10]],
            "followers": [[t["title"], [[g["group"], round(g["arrived"], 2), round(g["needed_mm"], 1), round(g["left_mm"], 1)] for g in t["groups"]]] for t in result.get("followers") or []],
            "fit": None if not result.get("fit") else {"lead": result["fit"]["lead"], "muscles": [[m["muscle"], round(m["level"], 2)] for m in result["fit"]["muscles"]]},
        }
        print("SUMMARY " + json.dumps(summary), flush=True)
    print(f"\n{len(failed)} failed" + (": " + ", ".join(failed) if failed else ""), flush=True)
    sys.exit(len(failed))


main()
