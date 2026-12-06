"""Run both solver tests for one pose pair: leaders and followers, then the muscle recipe.

    .venv/bin/python tools/movement/solver_tests.py --from Scan --to "L3 apex"

This is what Movement > Run Solver Tests starts from Blender. See followers.py and
fit_muscles.py for what each test does and writes.
"""

import argparse
import sys

import fit_muscles
import followers


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=("followers", "fit"), default=None, help="run one of the two tests")
    args, rest = parser.parse_known_args(argv)
    if args.only != "fit":
        followers.main(rest)
        sys.stdout.flush()
    if args.only != "followers":
        fit_muscles.main(rest)


if __name__ == "__main__":
    main()
