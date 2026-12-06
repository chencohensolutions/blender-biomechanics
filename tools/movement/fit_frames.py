#!/usr/bin/env python
"""Fit the left-right mirror plane of every midline bone (vertebrae, sacrum, sternum, skull) on the
scan and store its normal in the bone's local frame: biomechanics_cache/anatomical_frames.json
{bone: {"left": xyz, "rms_mm": r}}. The movement views (biomechanics_addon/ct_movement.py) use it
as each bone's own left-right axis, so a turn can be split into bend, side-bend and twist.

    .venv/bin/python tools/movement/fit_frames.py [PACKAGE_DIR] [OUT.json]

Reads the bones' decimated proxies named by the chain package (local coordinates), so Blender is
not needed. Same fit as tools/ct/vertebra_mirror_planes.py: the plane that lays the bone on its own
mirror image (Nelder-Mead over two tilt angles and an offset, nearest-point residuals capped at
10 mm). Needs scipy (Blender has none), so the frames are fitted here once and cached.
"""

import json
import os
import re
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

MIDLINE = re.compile(r"^(vertebrae_[CTL]\d+|sacrum|sternum|skull|mandible|hyoid)$")


def mirror_normal(vertices, guess):
    """(unit normal, rms mm) of the plane that best mirrors the points onto themselves."""
    rng = np.random.default_rng(0)
    v = np.asarray(vertices, dtype=np.float64)
    if len(v) > 6000:
        v = v[rng.choice(len(v), 6000, replace=False)]
    p = v - v.mean(0)
    tree = cKDTree(p)
    guess = np.asarray(guess, dtype=np.float64) / np.linalg.norm(guess)
    helper = np.array([0.0, 0.0, 1.0]) if abs(guess[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(guess, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(guess, e1)

    def normal(x):
        return Rotation.from_rotvec(x[0] * e1 + x[1] * e2).apply(guess)

    def cost(x):
        n = normal(x)
        q = p - 2 * np.outer(p @ n - x[2], n)
        d, _ = tree.query(q)
        return np.mean(np.minimum(d, 0.01) ** 2)

    starts = [np.radians([a, b, 0.0]) for a in (-15, 0, 15) for b in (-15, 0, 15)]
    best = min((minimize(cost, s, method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-13, maxiter=600)) for s in starts), key=lambda r: r.fun)
    return normal(best.x), float(np.sqrt(best.fun) * 1000)


def main(argv):
    package = argv[0] if argv else "biomechanics_cache/ct_chain_package_fullbody_8"
    out_path = argv[1] if len(argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(package)), "anatomical_frames.json")
    meta = json.load(open(os.path.join(package, "chain.json")))
    arrays = np.load(os.path.join(package, "chain.npz"))
    cache = os.path.dirname(os.path.abspath(package))
    out = {}
    for index, name in enumerate(meta["bodies"]):
        if not MIDLINE.match(name):
            continue
        proxy = os.path.join(cache, os.path.basename(meta["field_paths"][str(index)]).replace("_1mm", ""))
        with np.load(proxy) as data:
            vertices = data["vertices"]
        w, x, y, z = arrays["body_quaternion"][index]
        rotation = Rotation.from_quat([x, y, z, w]).as_matrix()  # local -> world at the scan
        guess = rotation.T @ np.array([1.0, 0.0, 0.0])  # the body's left in local coordinates
        n, rms = mirror_normal(vertices, guess)
        if n @ guess < 0:
            n = -n
        out[name] = {"left": [round(float(c), 6) for c in n], "rms_mm": round(rms, 2), "off_world_deg": round(float(np.degrees(np.arccos(min(1.0, n @ guess)))), 1)}
        print(f"{name:14s} mirror rms {rms:4.1f} mm, {out[name]['off_world_deg']:5.1f} deg off the scan's left-right")
    json.dump(out, open(out_path, "w"), indent=1)
    print("wrote", out_path)


if __name__ == "__main__":
    main(sys.argv[1:])
