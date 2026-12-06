"""Overview picture of every bone's density-stress map: python render_all.py biomechanics_cache/density_stress out.png"""
import glob, json, numpy as np, matplotlib, sys
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
cmap = plt.get_cmap('RdBu')
Vs, Fs, Cs = [], [], []
off = 0
for p in sorted(glob.glob(sys.argv[1] + '/*.npz')):
    d = np.load(p); V = d['vertices_scan_m'] * 1000; F = d['triangles']; v = d['value']
    Vs.append(V); Fs.append(F + off); Cs.append(v[F].mean(1)); off += len(V)
V = np.concatenate(Vs); F = np.concatenate(Fs); C = np.concatenate(Cs)
tri = V[F]; nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
cen = (V.min(0) + V.max(0)) / 2; R = (V.max(0) - V.min(0)).max() * 0.5
views = [('Front', 0, -90), ('Back', 0, 90), ('Left side', 0, 0)]
fig = plt.figure(figsize=(18, 11))
for k, (title, el, az) in enumerate(views):
    ax = fig.add_subplot(1, 3, k + 1, projection='3d')
    e, a = np.radians(el), np.radians(az); cam = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    vis = nrm @ cam > 0.0   # back-face cull keeps it light
    col = cmap((C[vis] + 1) / 2); col[:, :3] *= (0.5 + 0.5 * (nrm[vis] @ cam))[:, None]
    ax.add_collection3d(Poly3DCollection(tri[vis], facecolors=col, edgecolors='none', linewidths=0))
    ax.set_xlim(cen[0] - R, cen[0] + R); ax.set_ylim(cen[1] - R, cen[1] + R); ax.set_zlim(cen[2] - R, cen[2] + R)
    ax.view_init(el, az); ax.set_box_aspect((1, 1, 1), zoom=1.25); ax.axis('off'); ax.set_title(title, fontsize=16)
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-1, 1)); cb = fig.colorbar(sm, ax=fig.axes, shrink=0.4, pad=0.01)
cb.set_ticks([-1, 0, 1]); cb.set_ticklabels(['most compressed', 'neutral', 'most stretched'])
fig.suptitle('Every CT bone: compressed (red) and stretched (blue), read from its density', fontsize=18, y=0.98); plt.subplots_adjust(wspace=0, left=0, right=0.9, top=1.0, bottom=-0.05)
plt.savefig(sys.argv[2], dpi=80, bbox_inches='tight')
