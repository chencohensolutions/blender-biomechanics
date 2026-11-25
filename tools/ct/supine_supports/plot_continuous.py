"""Picture of the continuous support surface: shaded relief from above and the midline profile.

    .venv/bin/python tools/ct/supine_supports/plot_continuous.py OUT_DIR OUT.png
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LightSource  # noqa: E402


def main(argv):
    g = np.load(os.path.join(argv[0], "continuous.npz"))
    gx, gz, H = g["gx"] * 1000, g["gz"] * 1000, g["height"] * 1000
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(15, 8), gridspec_kw={"height_ratios": [1.6, 1]})
    ls = LightSource(azdeg=315, altdeg=40)
    filled = np.where(np.isfinite(H), H, np.nanmin(H))
    rgb = ls.shade(filled, cmap=plt.cm.viridis, vert_exag=2.0, dx=5, dy=5, blend_mode="soft")
    rgb[~np.isfinite(H)] = (1, 1, 1, 1)
    a1.imshow(rgb, origin="lower", extent=(gz[0], gz[-1], gx[0], gx[-1]), aspect="equal")
    cs = a1.contour(gz, gx, H, levels=np.arange(20, 170, 10), colors="k", linewidths=0.3, alpha=0.5)
    a1.clabel(cs, levels=cs.levels[::2], fontsize=6, fmt="%d")
    a1.set_xlabel("along the body (mm, head to the right)")
    a1.set_ylabel("left (+) / right (-) (mm)")
    a1.set_title("continuous support surface from above (contours: height above the bed, mm)")
    for x0, col in ((0, "#1f618d"), (100, "#b03a2e"), (-100, "#239b56")):
        i = int(np.argmin(np.abs(gx - x0)))
        a2.plot(gz, H[i], color=col, label=f"{x0:+d} mm from the midline")
    a2.fill_between(gz, 0, np.nan_to_num(H[int(np.argmin(np.abs(gx)))], nan=0.0), color="#aed6f1", alpha=0.5)
    a2.axhline(0, color="k", lw=1)
    a2.set_aspect("equal")
    a2.set_ylim(0, 180)
    a2.legend(fontsize=8, loc="upper left")
    a2.set_xlabel("along the body (mm)")
    a2.set_ylabel("height above the bed (mm)")
    a2.set_title("lengthwise profiles")
    fig.tight_layout()
    fig.savefig(argv[1], dpi=130)


if __name__ == "__main__":
    main(sys.argv[1:])
