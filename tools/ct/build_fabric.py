#!/usr/bin/env python
"""Build a fabric-like envelope around the skeleton at the scan pose, with skinning weights.

    .venv/bin/python tools/ct/build_fabric.py BONES.npz OUT.npz [--offset-mm 14] [--voxel-mm 5]

BONES.npz: {bone name: (N,3) neutral world points in metres} (exported from Blender).
The envelope is the iso-surface at `offset` from the nearest bone point (marching cubes on a
voxel grid), smoothed, so it drapes over the skeleton like a tight sleeve. Each envelope vertex
gets up to 3 bones with weights (inverse distance^4 to each bone's nearest point), for linear
blend skinning. OUT.npz: vertices, faces, bones (names), bone_index (V,3), weight (V,3).
"""

import sys

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from skimage import measure


def main(argv):
    src, out = argv[0], argv[1]
    opt = lambda key, default: float(argv[argv.index(key) + 1]) if key in argv else default  # noqa: E731
    offset, voxel = opt("--offset-mm", 14.0) / 1000.0, opt("--voxel-mm", 5.0) / 1000.0
    data = np.load(src)
    names = sorted(data.files)
    points = np.vstack([data[n] for n in names])
    owner = np.concatenate([np.full(len(data[n]), i) for i, n in enumerate(names)])
    tree = cKDTree(points)
    lo, hi = points.min(0) - 2 * offset, points.max(0) + 2 * offset
    shape = np.ceil((hi - lo) / voxel).astype(int) + 1
    axes = [lo[k] + voxel * np.arange(shape[k]) for k in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    dist = tree.query(grid, distance_upper_bound=3 * offset)[0]
    dist[~np.isfinite(dist)] = 3 * offset
    verts, faces, _n, _v = measure.marching_cubes(dist.reshape(shape), level=offset, spacing=(voxel,) * 3)
    verts += lo
    mesh = trimesh.Trimesh(verts, faces, process=True)
    # keep the big piece (drop small islands), smooth like cloth over the bones
    parts = mesh.split(only_watertight=False)
    mesh = max(parts, key=lambda m: len(m.faces))
    trimesh.smoothing.filter_taubin(mesh, iterations=20)
    print(f"envelope: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
    # skinning: nearest points per bone
    k = 24
    d, j = tree.query(mesh.vertices, k=k)
    bone_index = np.zeros((len(mesh.vertices), 3), dtype=np.int32)
    weight = np.zeros((len(mesh.vertices), 3))
    for v in range(len(mesh.vertices)):
        best = {}
        for dd, jj in zip(d[v], j[v]):
            b = owner[jj]
            if b not in best:
                best[b] = dd
        items = sorted(best.items(), key=lambda kv: kv[1])[:3]
        w = np.array([1.0 / max(dd, 1e-4) ** 4 for _b, dd in items])
        w /= w.sum()
        for c, ((b, _dd), ww) in enumerate(zip(items, w)):
            bone_index[v, c] = b
            weight[v, c] = ww
    np.savez_compressed(out, vertices=mesh.vertices, faces=mesh.faces, bones=np.array(names), bone_index=bone_index, weight=weight)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1:])
