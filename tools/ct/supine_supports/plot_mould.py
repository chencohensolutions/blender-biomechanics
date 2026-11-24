"""Side view and top height map of the printed supports (mould.py output).

    .venv/bin/python tools/ct/supine_supports/plot_mould.py RIG_EXPORT.npz OUT_DIR OUT.png [--scale 1.0]
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def cloud(rig, mats, names, step=6):
    out = []
    for i, n in enumerate(names):
        if np.all(np.isfinite(mats[i])):
            v = rig["v_" + n][::step]
            out.append(v @ mats[i][:3, :3].T + mats[i][:3, 3])
    return np.concatenate(out)


def main(argv):
    rig = np.load(argv[0])
    out_dir, png = argv[1], argv[2]
    scale = argv[argv.index("--scale") + 1] if "--scale" in argv else "1.0"
    info = json.load(open(os.path.join(out_dir, "mould.json")))
    d = np.load(os.path.join(out_dir, "mould.npz"))
    names = [str(n) for n in d["names"]]
    keep = np.isin(d["pieces"], [p["piece"] for p in info["pieces"]])
    pts, h = d["points"][keep], d["height"][keep]
    bed = 0.300
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(15, 9.5))
    for c, col, lab, s in ((cloud(rig, d["target"], names), "#9aa5b1", "target pose", 0.6), (cloud(rig, d[f"mats_{scale}"], names), "#c0392b", "settled on the prints", 0.25)):
        a1.scatter(c[:, 2] * 1000, (bed - c[:, 1]) * 1000, s=s, c=col, lw=0, label=lab)
    a1.scatter(pts[:, 2] * 1000, h * 1000, s=1.5, c="#2e86c1", lw=0, label="printed surface")
    a1.axhline(0, color="k", lw=1)
    a1.set_ylim(-10, 330)
    a1.set_aspect("equal")
    a1.legend(loc="upper left", markerscale=10, fontsize=8)
    a1.set_xlabel("along the body (mm, head to the right)")
    a1.set_ylabel("height above the bed (mm)")
    a1.set_title(f"{info['pose']}: printed supports, side view ({info['weight_kg']:.0f} kg body, {info['lattice_mm']:.0f} mm soft lattice on top)")
    sc = a2.scatter(pts[:, 2] * 1000, pts[:, 0] * 1000, c=h * 1000, s=4, marker="s", cmap="viridis", lw=0)
    for p in info["pieces"]:
        sel = d["pieces"][keep] == p["piece"]
        c = pts[sel].mean(axis=0)
        a2.text(c[2] * 1000, c[0] * 1000, f"{p['piece']}\n{p['load_kg']:.1f} kg", ha="center", va="center", fontsize=7, color="w")
    a2.set_aspect("equal")
    plt.colorbar(sc, ax=a2, label="height above the bed (mm)", shrink=0.8)
    a2.set_xlabel("along the body (mm)")
    a2.set_ylabel("left (+) / right (-) (mm)")
    a2.set_title("from above: height of each printed piece")
    fig.tight_layout()
    fig.savefig(png, dpi=130)


if __name__ == "__main__":
    main(sys.argv[1:])
