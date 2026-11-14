#!/usr/bin/env python
"""Fit each thoracic vertebra's left-right mirror plane (scan pose) and store it in the vertebra's
local frame: biomechanics_cache/vertebra_mirror_planes.json {name: {"normal": xyz, "point": xyz}}.

    .venv/bin/python tools/ct/vertebra_mirror_planes.py SPINE_VERTS.npz VERT_NEUTRAL.json OUT.json

The plane minimises the distance between the vertebra and its own mirror image (Nelder-Mead over
two tilt angles and an offset, nearest-point residuals capped at 10 mm), the same fit used for
aligning the spine. Blender has no scipy, so the planes are fitted here once.
"""

import json
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def mirror_plane(v):
    rng = np.random.default_rng(0)
    if len(v) > 6000:
        v = v[rng.choice(len(v), 6000, replace=False)]
    c = v.mean(0)
    p = v - c
    tree = cKDTree(p)

    def cost(x):
        n = Rotation.from_rotvec([0, x[1], x[0]]).apply([1.0, 0, 0])
        q = p - 2 * np.outer(p @ n - x[2], n)
        d, _ = tree.query(q)
        return np.mean(np.minimum(d, 0.01) ** 2)

    best = min((minimize(cost, [y0, 0, 0], method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-13, maxiter=600)) for y0 in np.radians([-15, 0, 15])), key=lambda r: r.fun)
    n = Rotation.from_rotvec([0, best.x[1], best.x[0]]).apply([1.0, 0, 0])
    return n, c + best.x[2] * n, np.sqrt(best.fun) * 1000


def main(argv):
    verts = np.load(argv[0])
    neutral = json.load(open(argv[1]))
    out = {}
    for level, matrix in neutral.items():
        n, point, rms = mirror_plane(verts[level])
        inv = np.linalg.inv(np.array(matrix))
        out[f"vertebrae_{level}"] = {"normal": (inv[:3, :3] @ n).tolist(), "point": (inv[:3, :3] @ point + inv[:3, 3]).tolist(), "rms_mm": rms}
        print(f"{level}: mirror rms {rms:.1f} mm")
    json.dump(out, open(argv[2], "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
