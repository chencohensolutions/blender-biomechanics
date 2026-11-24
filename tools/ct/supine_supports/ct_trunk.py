"""Trunk tissue mass, back skin and CT table from the scan (supine supports, step 1).

    .venv/bin/python tools/ct/supine_supports/ct_trunk.py RIG_EXPORT.npz OUT.npz [--ct DIR]

RIG_EXPORT.npz holds the bone meshes (local vertices) and the saved pose matrices
(export from Blender; see README.md). The CT series are the 3 mm abdomen/pelvis axial (601)
and the 1 mm chest axial (404) of the 2021 scan, already converted to NIfTI by pipeline.py.
Scene coordinates are the scanner's LPS axes in metres (x = left, y = posterior, z = superior),
so voxels and bones share one frame.

Writes:
  seg_mass[k], seg_com[k]   tissue mass (kg) and centre (m) of every voxel whose nearest bone
                            belongs to body k (bodies as in the rig; 0 where no CT voxel)
  skin_x, skin_z, skin_y    posterior skin height map on a 5 mm (x, z) grid (nan = no body)
  table_y                   CT table top on the same grid (nan = no table seen)
  crop_z                    slices where the body touches the left/right edge of the field
Density from HU: rho = 1 + HU/1000 g/cm3, clipped to [0, 2]; lungs and bowel gas are inside
the body outline and count with their low density.
"""

import sys

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as nd
from scipy.spatial import cKDTree

GRID_MM = 5.0
VOX_MM = 3.0


def load(path):
    img = sitk.ReadImage(path)
    arr = sitk.GetArrayFromImage(img).astype(np.float32)  # z, y, x
    return arr, np.array(img.GetOrigin()), np.array(img.GetSpacing())


def resample(arr, origin, spacing, step):
    """Down-sample to `step` mm in-plane (block mean), keep z if already coarser."""
    fy = max(1, int(round(step / spacing[1])))
    fz = max(1, int(round(step / spacing[2])))
    z, y, x = (arr.shape[0] // fz) * fz, (arr.shape[1] // fy) * fy, (arr.shape[2] // fy) * fy
    a = arr[:z, :y, :x].reshape(z // fz, fz, y // fy, fy, x // fy, fy).mean(axis=(1, 3, 5))
    sp = np.array([spacing[0] * fy, spacing[1] * fy, spacing[2] * fz])
    org = origin + 0.5 * (sp - spacing)
    return a, org, sp


def body_and_table(hu):
    """Per slice: the largest connected tissue blob (holes filled) is the body; the table is
    the tissue below it (posterior) that is separate from the body."""
    body = np.zeros(hu.shape, bool)
    table = np.zeros(hu.shape, bool)
    for k in range(hu.shape[0]):
        tissue = hu[k] > -400
        lab, n = nd.label(tissue)
        if n == 0:
            continue
        sizes = nd.sum(tissue, lab, range(1, n + 1))
        main = lab == (int(np.argmax(sizes)) + 1)
        body[k] = nd.binary_fill_holes(main)
        others = tissue & ~main
        # table parts: wide thin blobs posterior to the body
        lab2, n2 = nd.label(others)
        for i in range(1, n2 + 1):
            ys, xs = np.nonzero(lab2 == i)
            if np.ptp(xs) > 0.5 * hu.shape[2] and ys.mean() > np.nonzero(main)[0].mean():
                table[k] |= lab2 == i
    return body, table


def main(argv):
    rig_path, out_path = argv[0], argv[1]
    ct_dir = argv[argv.index("--ct") + 1] if "--ct" in argv else "/Users/hencohen/Projects/ct_runs/ct2021/series"
    rig = np.load(rig_path)
    names = [str(n) for n in rig["names"]]
    poses = [str(p) for p in rig["poses"]]
    scan = rig["mats"][poses.index("Scan")]
    pts, owner = [], []
    for i, n in enumerate(names):
        v = rig["v_" + n]
        pts.append(v @ scan[i, :3, :3].T + scan[i, :3, 3])
        owner.append(np.full(len(v), i))
    tree = cKDTree(np.concatenate(pts) * 1000.0)
    owner = np.concatenate(owner)

    seg_mass = np.zeros(len(names))
    seg_moment = np.zeros((len(names), 3))
    skin = {}
    table_top = {}
    crop_z = []
    # abdomen/pelvis below the chest series' lowest slice, chest above it
    pieces = [("601_axial.nii.gz", None), ("404_axial.nii.gz", None)]
    loaded = [resample(*load(f"{ct_dir}/{f}"), VOX_MM) for f, _ in pieces]
    chest_lo = loaded[1][1][2]
    for idx, (hu, org, sp) in enumerate(loaded):
        zs = org[2] + np.arange(hu.shape[0]) * sp[2]
        keep = zs < chest_lo if idx == 0 else np.ones(len(zs), bool)
        body, table = body_and_table(hu)
        rho = np.clip(1.0 + hu / 1000.0, 0.0, 2.0) * 1000.0  # kg/m3
        dv = np.prod(sp) * 1e-9  # m3
        ys = org[1] + np.arange(hu.shape[1]) * sp[1]
        xs = org[0] + np.arange(hu.shape[2]) * sp[0]
        for k in np.nonzero(keep)[0]:
            if not body[k].any():
                continue
            if body[k][:, 0].any() or body[k][:, -1].any():
                crop_z.append(zs[k])
            jy, jx = np.nonzero(body[k])
            p = np.stack([xs[jx], ys[jy], np.full(len(jx), zs[k])], axis=1)
            m = rho[k][jy, jx] * dv
            _, near = tree.query(p, k=1)
            who = owner[near]
            np.add.at(seg_mass, who, m)
            np.add.at(seg_moment, who, m[:, None] * p)
            # posterior skin (largest y) and table top (smallest table y) per x column
            for c in np.unique(jx):
                skin[(xs[c], zs[k])] = ys[jy[jx == c]].max()
            ty, tx = np.nonzero(table[k])
            for c in np.unique(tx):
                table_top[(xs[c], zs[k])] = ys[ty[tx == c]].min()
    seg_com = np.where(seg_mass[:, None] > 0, seg_moment / np.maximum(seg_mass, 1e-12)[:, None], 0.0) / 1000.0
    # grid the skin and table
    keys = np.array(list(skin.keys()))
    gx = np.arange(np.floor(keys[:, 0].min() / GRID_MM), np.ceil(keys[:, 0].max() / GRID_MM) + 1) * GRID_MM
    gz = np.arange(np.floor(keys[:, 1].min() / GRID_MM), np.ceil(keys[:, 1].max() / GRID_MM) + 1) * GRID_MM
    skin_y = np.full((len(gz), len(gx)), np.nan)
    table_y = np.full((len(gz), len(gx)), np.nan)
    for (x, z), y in skin.items():
        i, j = int(round((z - gz[0]) / GRID_MM)), int(round((x - gx[0]) / GRID_MM))
        skin_y[i, j] = y if np.isnan(skin_y[i, j]) else max(skin_y[i, j], y)
    for (x, z), y in table_top.items():
        i, j = int(round((z - gz[0]) / GRID_MM)), int(round((x - gx[0]) / GRID_MM))
        table_y[i, j] = y if np.isnan(table_y[i, j]) else min(table_y[i, j], y)
    np.savez(out_path, names=np.array(names), seg_mass=seg_mass, seg_com=seg_com, skin_x=gx / 1000, skin_z=gz / 1000,
             skin_y=skin_y / 1000, table_y=table_y / 1000, crop_z=np.array(crop_z) / 1000)
    print("CT tissue mass %.1f kg in %.0f-%.0f mm" % (seg_mass.sum(), gz[0], gz[-1]))
    for i in np.argsort(seg_mass)[::-1][:20]:
        print("  %-16s %5.2f kg  com %s" % (names[i], seg_mass[i], (seg_com[i] * 1000).round(0)))
    print("cropped slices: %d (z %.0f..%.0f mm)" % (len(crop_z), min(crop_z, default=0), max(crop_z, default=0)))


if __name__ == "__main__":
    main(sys.argv[1:])
