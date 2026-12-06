"""Write the Movement Report page outside Blender, from the data Blender exported.

    python tools/movement/report.py --from Scan --to "L3 apex" --out report.html

Reads biomechanics_cache/movement_export.npz (written by Movement > Movement Report or
Run Solver Tests in Blender) and, when they were made for the same pose pair, the solver
test results movement_followers.json and movement_fit.json. Needs NumPy only. The joint
gap section needs the bone distance fields and is only filled in by Blender.
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _addon_import import load_addon_module  # noqa: E402

mm = load_addon_module("movement_math")
movement_report = load_addon_module("movement_report")

CACHE = Path(__file__).resolve().parents[2] / "biomechanics_cache"


def build(cache, start=None, target=None, export=None):
    """The report's numbers (a plain dict) for one pose pair."""
    data = mm.load_export(export or os.path.join(cache, "movement_export.npz"))
    names = list(data["poses"])
    start = start or ("Scan" if "Scan" in names else names[0])
    target = target or next(n for n in reversed(names) if n != start)
    for name in (start, target):
        if name not in data["poses"]:
            raise SystemExit(f"no pose named {name!r}; the export has: {', '.join(names)}")
    result = mm.analyse(mm.rig_from_export(data), data, start, target)
    for key, filename in (("followers", "movement_followers.json"), ("fit", "movement_fit.json")):
        path = os.path.join(cache, filename)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as handle:
                document = json.load(handle)
            if document.get("from") == start and document.get("to") == target:
                result[key] = document[key]
    return mm.plain(result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", default=str(CACHE))
    parser.add_argument("--export", default=None)
    parser.add_argument("--from", dest="start", default=None)
    parser.add_argument("--to", dest="target", default=None)
    parser.add_argument("--out", default=None, help="the .html to write (default: <cache>/movement_report.html)")
    parser.add_argument("--json", default=None, help="also write the numbers as JSON here")
    parser.add_argument("--fragment", action="store_true", help="write the page without the <html> shell (for publishing)")
    args = parser.parse_args(argv)
    result = build(args.cache, args.start, args.target, args.export)
    out = args.out or os.path.join(args.cache, "movement_report.html")
    with open(out, "w", encoding="utf-8") as handle:
        handle.write(movement_report.build_html(result, standalone=not args.fragment))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(result, handle)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
