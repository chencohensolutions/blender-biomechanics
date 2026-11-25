"""One continuous support surface from head to heels, from mould.py's contact points.

    .venv/bin/python tools/ct/supine_supports/continuous_surface.py OUT_DIR [--cell-mm 5] [--smooth-mm 8] [--tile-mm 250]

mould.py leaves separate pieces with gaps (thighs, neck, between the legs). Here every contact
point's free height (shell + lattice, above the bed) is interpolated onto a fine grid over the whole
body footprint, the gaps are bridged, and the field is smoothed, so the result is a single
landscape with no steps or edges inside it. Where the body carries no load (thighs) the surface
simply follows the skin of the target pose.

Writes OUT_DIR/stl/continuous.stl (whole surface, mm, x = left, y = up from the bed, z = to the head),
OUT_DIR/stl/continuous_tile_<n>.stl (the same surface cut straight across every --tile-mm so it fits
a printer bed; the tiles butt together with no step), OUT_DIR/continuous.npz (grid) and prints how
far the smoothed surface moved from the checked contact heights.
"""

import json
import os
import sys

import numpy as np
from scipy import ndimage as nd
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from mould import heightfield_mesh  # noqa: E402


def main(argv):
    out_dir = argv[0]
    opt = lambda k, d: type(d)(argv[argv.index(k) + 1]) if k in argv else d
    cell = opt("--cell-mm", 5.0) / 1000
    smooth = opt("--smooth-mm", 8.0) / 1000
    tile = opt("--tile-mm", 250.0) / 1000
    d = np.load(os.path.join(out_dir, "mould.npz"))
    pts, h, force = d["points"], d["height"], d["force"]
    if "strip" in d["pieces"]:  # a single strip (mould.py --strip-mm): the legs lie on the bed, not on the print
        keep = d["pieces"] == "strip"
        pts, h, force = pts[keep], h[keep], force[keep]
    xz = pts[:, [0, 2]]
    pad = 0.03
    gx = np.arange(xz[:, 0].min() - pad, xz[:, 0].max() + pad, cell)
    gz = np.arange(xz[:, 1].min() - pad, xz[:, 1].max() + pad, cell)
    X, Z = np.meshgrid(gx, gz, indexing="ij")
    lin = LinearNDInterpolator(xz, h)(X, Z)
    near = NearestNDInterpolator(xz, h)(X, Z)
    H = np.where(np.isfinite(lin), lin, near)
    # footprint: within 25 mm of a contact point, gaps up to ~14 cm bridged (between the legs,
    # thigh to pelvis, neck), holes filled
    from scipy.spatial import cKDTree

    dist, _ = cKDTree(xz).query(np.stack([X.ravel(), Z.ravel()], axis=1))
    mask = (dist < 0.025).reshape(X.shape)
    r = int(round(0.07 / cell))
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    disk = xx * xx + yy * yy <= r * r
    grown = np.pad(mask, r)
    grown = nd.binary_erosion(nd.binary_dilation(grown, disk), disk)[r:-r, r:-r]
    mask = nd.binary_fill_holes(grown | mask)
    lab, n = nd.label(mask)
    if n > 1:
        sizes = nd.sum(mask, lab, range(1, n + 1))
        print("separate islands:", n, "(cells: %s)" % sizes.astype(int).tolist())
    # smooth inside the footprint only (normalised, so the rim is not dragged down)
    sig = smooth / cell
    w = nd.gaussian_filter(mask.astype(float), sig)
    Hs = nd.gaussian_filter(np.where(mask, H, 0.0), sig) / np.maximum(w, 1e-6)
    Hs = np.where(mask, Hs, np.nan)
    # how far did the surface move from the checked contact heights?
    ii = np.clip(np.round((xz[:, 0] - gx[0]) / cell).astype(int), 0, len(gx) - 1)
    jj = np.clip(np.round((xz[:, 1] - gz[0]) / cell).astype(int), 0, len(gz) - 1)
    diff = (Hs[ii, jj] - h) * 1000
    loaded = force > 0.05
    print("surface vs checked heights: rms %.1f mm, max %.1f mm (loaded spots: rms %.1f, max %.1f)" % (
        np.sqrt(np.nanmean(diff ** 2)), np.nanmax(np.abs(diff)), np.sqrt(np.nanmean(diff[loaded] ** 2)), np.nanmax(np.abs(diff[loaded]))))
    os.makedirs(os.path.join(out_dir, "stl"), exist_ok=True)
    cells = np.nonzero(mask)
    cxz = np.stack([gx[cells[0]], gz[cells[1]]], axis=1)
    ch = Hs[cells]
    mesh = heightfield_mesh(cxz, ch, cell)
    path = os.path.join(out_dir, "stl", "continuous.stl")
    mesh.export(path)
    print("continuous.stl: %d x %d mm, height %.0f-%.0f mm, %.1f litres, watertight %s" % (
        np.ptp(cxz[:, 0]) * 1000, np.ptp(cxz[:, 1]) * 1000, ch.min() * 1000, ch.max() * 1000, mesh.volume / 1e6, mesh.is_watertight))
    tiles = []
    z0 = cxz[:, 1].min()
    k = 0
    while z0 + k * tile <= cxz[:, 1].max():
        sel = (cxz[:, 1] >= z0 + k * tile - 1e-9) & (cxz[:, 1] < z0 + (k + 1) * tile - 1e-9)
        if sel.sum() > 4:
            m = heightfield_mesh(cxz[sel], ch[sel], cell)
            p = os.path.join(out_dir, "stl", f"continuous_tile_{k + 1}.stl")
            m.export(p)
            tiles.append({"tile": k + 1, "stl": p, "z_from_mm": round((z0 + k * tile) * 1000), "watertight": bool(m.is_watertight),
                          "width_mm": round(float(np.ptp(cxz[sel][:, 0]) * 1000)), "height_max_mm": round(float(ch[sel].max() * 1000))})
        k += 1
    np.savez(os.path.join(out_dir, "continuous.npz"), gx=gx, gz=gz, height=Hs, mask=mask)
    json.dump({"stl": path, "tiles": tiles, "cell_mm": cell * 1000, "smooth_mm": smooth * 1000}, open(os.path.join(out_dir, "continuous.json"), "w"), indent=1)
    print("tiles:", [(t["tile"], t["width_mm"], t["height_max_mm"], t["watertight"]) for t in tiles])


if __name__ == "__main__":
    main(sys.argv[1:])
