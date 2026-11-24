"""Side and top view of the cushions, the target pose on them and where the body settles.

    .venv/bin/python tools/ct/supine_supports/plot_supports.py RIG_EXPORT.npz SUPPORTS.json FORWARD.npz OUT.png [--scale 1]
"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

FOOT = {"back": (0.30, 0.08), "head": (0.12, 0.10), "neck": (0.10, 0.06), "leg": (0.10, 0.12), "side": (0.03, 0.10)}


def cloud(rig, mats, names, step=6):
    pts = []
    for i, n in enumerate(names):
        M = mats[i]
        if not np.all(np.isfinite(M)):
            continue
        v = rig["v_" + n][::step]
        pts.append(v @ M[:3, :3].T + M[:3, 3])
    return np.concatenate(pts)


def main(argv):
    rig_path, sup_path, fw_path, out_path = argv[:4]
    scale = argv[argv.index("--scale") + 1] if "--scale" in argv else "1.0"
    rig, sol, fw = np.load(rig_path), json.load(open(sup_path)), np.load(fw_path)
    names = [str(n) for n in fw["names"]]
    target = cloud(rig, fw["target"], names)
    settled = cloud(rig, fw[f"mats_{scale}"], names)
    bed = sol["bed_y_m"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 9.5), gridspec_kw={"height_ratios": [1.1, 1]})
    # side view: along the body (z) left to right = feet .. head, height above the bed up
    for pts, color, label, size in ((target, "#9aa5b1", "target pose", 0.6), (settled, "#c0392b", "settled on the cushions", 0.25)):
        ax1.scatter(pts[:, 2] * 1000, (bed - pts[:, 1]) * 1000, s=size, c=color, label=label, lw=0)
    for s in sol["supports"]:
        if s["kind"] == "side":
            continue
        w, l = FOOT[s["kind"]]
        z = s["skin_point_m"][2] * 1000
        ax1.add_patch(Rectangle((z - l * 500, 0), l * 1000, s["height_mm"], fc="#f5b041", ec="#7e5109", alpha=0.85, zorder=3))
        ax1.text(z, s["height_mm"] + 6, f"{s['height_mm']:.0f} mm\n{s['force_kg']:.1f} kg", ha="center", va="bottom", fontsize=7, zorder=4)
    ax1.axhline(0, color="k", lw=1)
    ax1.set_ylim(-10, 330)
    ax1.set_xlabel("along the body (mm, head to the right)")
    ax1.set_ylabel("height above the bed (mm)")
    ax1.set_aspect("equal")
    ax1.legend(loc="upper left", markerscale=12, fontsize=8)
    ax1.set_title(f"{sol['pose']}: cushions (orange), side view, body {sol['weight_kg']:.0f} kg")
    # top view: footprints
    ax2.scatter(settled[:, 2] * 1000, settled[:, 0] * 1000, s=0.2, c="#d5d8dc", lw=0)
    for s in sol["supports"]:
        w, l = FOOT[s["kind"]]
        z, x = s["skin_point_m"][2] * 1000, s["skin_point_m"][0] * 1000
        if s["kind"] == "side":
            x += -np.sign(s["direction"][0]) * 15
        ax2.add_patch(Rectangle((z - l * 500, x - w * 500), l * 1000, w * 1000, fc="#f5b041", ec="#7e5109", alpha=0.85))
        ax2.text(z, x, f"{s['force_kg']:.1f} kg", ha="center", va="center", fontsize=7)
    ax2.set_aspect("equal")
    ax2.set_xlabel("along the body (mm)")
    ax2.set_ylabel("left (+) / right (-) (mm)")
    ax2.set_title("from above: where each cushion goes and the weight it carries")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)


if __name__ == "__main__":
    main(sys.argv[1:])
