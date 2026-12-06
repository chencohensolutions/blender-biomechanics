#!/bin/sh
# The checks CI runs (.github/workflows/ci.yml), on this Mac: a syntax check, the JSON Schemas against schemas.py and
# the tests that don't need Blender. With uv, they run in a throwaway environment from requirements-dev.txt (the
# project's .venv is left alone); without it, in python3, which then needs requirements-dev.txt installed.
# .githooks/pre-push runs this before a push to main.
set -eu
cd "$(dirname "$0")/.."
step() { printf '\n==> %s\n' "$*"; }

if command -v uv >/dev/null; then
    py() { uv run --quiet --no-project --python 3.13 --with-requirements requirements-dev.txt python "$@"; }
else
    py() { python3 "$@"; }
fi

step "Syntax check"
py -m compileall -q biomechanics_addon tools

step "JSON Schemas match schemas.py"
py tools/export_json_schemas.py --check

step "Host tests"
py -m pytest -q -m "not blender"

printf '\nAll checks passed.\n'
