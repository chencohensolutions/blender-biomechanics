"""Renders of the chair back support: side view sitting, and the backrest's height map.

    .venv/bin/python tools/ct/supine_supports/plot_chair.py RIG_EXPORT.npz OUT_DIR OUT.png [--scale 1.0]
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LightSource  # noqa: E402


def cloud(rig, mats, names, step=5):
    out = []
    for i, n in enumerate(names):
        if np.all(np.isfinite(mats[i])) and not n.startswith(("humerus", "ulna", "radius", "hand")):  # arms are not modelled
            v = rig["v_" + n][::step]
            out.append(v @ mats[i][:3, :3].T + mats[i][:3, 3])
    return np.concatenate(out)


def main(argv):
    rig = np.load(argv[0])
    out_dir, png = argv[1], argv[2]
    scale = argv[argv.index("--scale") + 1] if "--scale" in argv else "1.0"
    info = json.load(open(os.path.join(out_dir, "chair.json")))
    d = np.load(os.path.join(out_dir, "mould.npz"))
    g = np.load(os.path.join(out_dir, "continuous.npz"))
    names = [str(n) for n in d["names"]]
    up = np.array(info["up"])
    back = np.array([0.0, up[2], -up[1]])
    floor = np.array(info["floor_point"]) @ up
    side = lambda p: ((p @ back) * 1000, (p @ up - floor) * 1000)
    fig = plt.figure(figsize=(16, 9))
    a1 = fig.add_axes([0.04, 0.07, 0.50, 0.86])
    a2 = fig.add_axes([0.58, 0.07, 0.36, 0.86])
    for c, col, lab, s in ((cloud(rig, d["target"], names), "#9aa5b1", "target spine pose", 0.8), (cloud(rig, d[f"mats_{scale}"], names), "#c0392b", "settled in the chair", 0.3)):
        a1.scatter(*side(c), s=s, c=col, lw=0, label=lab)
    gx, gz, H = g["gx"], g["gz"], g["height"]
    by = info["board_y_m"]
    # backrest: the profile along the spine line, the highest and lowest across, and the board
    ok = np.isfinite(H)
    mid = int(np.argmin(np.abs(gx - np.nanmean(np.where(ok, gx[:, None], np.nan)))))
    zs = gz
    for prof, col, lab, lw in ((H[mid], "#1f618d", "backrest surface (centre line)", 2.2), (np.nanmax(H, axis=0), "#5dade2", "highest across (side edges)", 0.8)):
        P = np.stack([np.zeros(len(zs)), by - prof, zs], axis=1)
        a1.plot(*side(P), color=col, lw=lw, label=lab)
    cover = np.isfinite(np.nanmax(H, axis=0))
    Bz = zs[cover]
    board = np.stack([np.zeros(2), [by, by], [Bz.min(), Bz.max()]], axis=1)
    a1.plot(*side(board), color="k", lw=3, label="backrest board")
    sp, sn = np.array(info["seat_point"]), np.array(info["seat_normal"])
    sdir = np.cross([1.0, 0, 0], sn)
    seat = np.stack([sp + sdir * t for t in (-0.22, 0.30)])
    a1.plot(*side(seat), color="#7e5109", lw=4, label=f"seat (tilted {info['seat_tilt_deg']:.0f}°)")
    a1.axhline(0, color="k", lw=1)
    a1.set_aspect("equal")
    a1.set_xlabel("backwards (mm)")
    a1.set_ylabel("height above the floor (mm)")
    a1.legend(loc="upper left", markerscale=10, fontsize=8)
    a1.set_title(f"{info['pose']} sitting, backrest reclined {info['recline_deg']:.0f}°, {info['weight_kg']:.0f} kg body")
    a1.set_xlim(*np.array(a1.get_xlim()))
    Hm = H * 1000
    ls = LightSource(azdeg=315, altdeg=40)
    filled = np.where(np.isfinite(Hm), Hm, np.nanmin(Hm))
    rgb = ls.shade(filled.T, cmap=plt.cm.viridis, vert_exag=2.0, dx=5, dy=5, blend_mode="soft")
    rgb[~np.isfinite(Hm.T)] = (1, 1, 1, 1)
    # seen from the front of the chair: the sitter's left is on the viewer's right
    a2.imshow(rgb, origin="lower", extent=(gx[0] * 1000, gx[-1] * 1000, gz[0] * 1000, gz[-1] * 1000), aspect="equal")
    cs = a2.contour(gx * 1000, gz * 1000, Hm.T, levels=np.arange(20, 200, 10), colors="k", linewidths=0.35, alpha=0.6)
    a2.clabel(cs, levels=cs.levels[::2], fontsize=6, fmt="%d")
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(np.nanmin(Hm), np.nanmax(Hm)))
    fig.colorbar(sm, ax=a2, label="how far the surface stands out from the board (mm)", shrink=0.7)
    a2.set_xlabel("sitter's right (-)  /  left (+)  (mm)")
    a2.set_ylabel("up the backrest (mm)")
    a2.set_title("the backrest from the front (contours every 10 mm)")
    fig.savefig(png, dpi=130)


if __name__ == "__main__":
    main(sys.argv[1:])
