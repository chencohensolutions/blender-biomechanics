#!/usr/bin/env python
"""Wolff's law in reverse for every CT bone: where each bone is habitually compressed and where stretched.

For each bone of the CT rig (chain package bodies that come from the scan, not the atlas):
  1. density   fuse the scan's axial, coronal and sagittal series at 0.5 mm (edge-direction weights, as tools/ct/fuse_planes.py), average inside each element of the bone's distance field; HU -> rho
               (0.8 mg/cm3 per HU, no phantom) -> E = 3230 rho - 34.7 MPa (Kopperdahl & Keaveny)
  2. loads     one candidate load per rig attachment, with its anatomical direction fixed:
               ligaments, capsules and muscles PULL the bone toward their other end; joints, discs and
               bone-on-bone contacts (chain contact samples: facets, rib heads ...) PUSH into the surface
               (joints: from six directions). Each load is balanced by inertia relief (the opposite
               force and moment spread over the bone by its mass), so no support has to be invented.
  3. sign      the fit below may only choose how strong each load is (>= 0), never flip it, so whether
               a spot ends up compressed or stretched comes from anatomy, how much from the density
  4. FE        linear hexahedra (1-2.5 mm), one factorisation, all load cases
  5. inverse   non-negative least squares: the mix of loads whose strain energy best matches density^2
               (inverse remodelling, Bachmann/Pahr/Synek 2023 style), element rows weighted 1/target
  6. map       superpose the fitted loads, principal stresses, signed value per element
               (-1 most compressed .. +1 most stretched), carried onto the bone surface
Writes <out>/<bone>.npz (surface vertices in scan metres + value) and <out>/summary.json. The add-on's
"Bone Load from Density" toggle (Play tab, Poses box) paints them on the bones.

    .venv/bin/python tools/ct/density_stress/density_stress_all.py                       # every CT bone
    .venv/bin/python tools/ct/density_stress/density_stress_all.py --bones vertebrae_L3,rib_left_6
Defaults: --run ~/Projects/ct_runs/ct2021, --package fullbody_8, --out biomechanics_cache/density_stress.
About a minute per bone, up to ~5 GB of memory. Needs numpy, scipy and pynrrd or SimpleITK.
"""
import json, sys, time, os
import numpy as np
from scipy.ndimage import map_coordinates, label
from scipy.spatial import cKDTree
from scipy.optimize import nnls
import scipy.sparse as sp, scipy.sparse.linalg as spl

import argparse
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument('--run', default=os.path.expanduser('~/Projects/ct_runs/ct2021'), help='CT pipeline run folder (has series/)')
ap.add_argument('--cache', default=os.path.join(REPO, 'biomechanics_cache'), help='biomechanics_cache folder')
ap.add_argument('--package', default='fullbody_8', help='chain package: biomechanics_cache/ct_chain_package_<this>')
ap.add_argument('--out', default=None, help='output folder (default: <cache>/density_stress)')
ap.add_argument('--bones', default=None, help='comma-separated bone names (default: every CT bone)')
ARGS = ap.parse_args()
CACHE = ARGS.cache.rstrip('/') + '/'
SER = os.path.join(ARGS.run, 'series') + '/'
OUT = ARGS.out or os.path.join(CACHE, 'density_stress')
ONLY = ARGS.bones.split(',') if ARGS.bones else None
MAX_CASES, MAX_ELEMS, D_EXP = 72, 30000, 2.0
ESTIMATED = {'femur_left_extension', 'femur_right_extension', 'fibula_left', 'fibula_right', 'foot_left', 'foot_right', 'hand_left', 'hand_right',
             'humerus_left_extension', 'humerus_right_extension', 'hyoid', 'mandible', 'patella_left', 'patella_right', 'radius_left', 'radius_right',
             'skull', 'tibia_left', 'tibia_right', 'ulna_left', 'ulna_right', 'vertebrae_C1', 'vertebrae_C2', 'vertebrae_C3', 'vertebrae_C4',
             'vertebrae_C5', 'vertebrae_C6_extension'}
os.makedirs(OUT, exist_ok=True)
chain = np.load(CACHE + f'ct_chain_package_{ARGS.package}/chain.npz')
cj = json.load(open(CACHE + f'ct_chain_package_{ARGS.package}/chain.json'))
BODIES = cj['bodies']
cnames = cj['constraint_names']; mnames = cj['muscle_names']

def read_nrrd(path):
    """(array indexed i,j,k; 3x3 whose rows are the index steps in LPS mm; origin LPS mm)"""
    try:
        import nrrd
        a, h = nrrd.read(path)
        return a, np.asarray(h['space directions'], float), np.asarray(h['space origin'], float)
    except ImportError:
        import SimpleITK as sitk
        img = sitk.ReadImage(path)
        a = sitk.GetArrayFromImage(img).transpose(2, 1, 0)
        D = (np.array(img.GetDirection()).reshape(3, 3) * np.array(img.GetSpacing())[None, :]).T
        return a, D, np.array(img.GetOrigin(), float)


SERIES = {}
CHEST = ['404_axial', '406_coronal']                    # 1 mm axial + 2 mm coronal, 0.45 mm in plane
ABDOMEN = ['601_axial', '602_coronal', '603_sagittal']  # 3 mm slices, 0.45-0.68 mm in plane
def series():
    if not SERIES:
        for s in CHEST + ABDOMEN:
            a, D, o = read_nrrd(SER + s + '.nrrd')
            steps = np.linalg.norm(D, axis=1)
            k = int(steps.argmax())
            SERIES[s] = (a, D, o, D[k] / steps[k], float(steps.max()))
    return SERIES

def fused_hu(lo, hi, fine=0.5):
    """Fuse the planes the way tools/ct/fuse_planes.py does: on a `fine` mm grid, each series is
    weighted by how well it resolves the local edge direction (a series whose thick axis runs
    along the edge normal is blurred there) and by its slice thickness."""
    from scipy.ndimage import gaussian_filter
    shape = np.ceil((hi - lo) / fine).astype(int) + 1
    grid = lo + np.indices(shape).reshape(3, -1).T * fine
    def sample(names):
        out = []
        for nm in names:
            a, D, o, axis, thick = series()[nm]
            ijk = np.linalg.solve(D.T, (grid - o).T)
            ok = np.all((ijk >= 0) & (ijk <= np.array(a.shape)[:, None] - 1), axis=0)
            v = np.full(len(grid), np.nan, np.float32)
            if ok.any():
                v[ok] = map_coordinates(a, ijk[:, ok], order=1)
            out.append((v.reshape(shape), axis, thick))
        return out
    for names in (CHEST, ABDOMEN, CHEST + ABDOMEN):
        vols = sample(names)
        cov = np.mean([np.isfinite(v).mean() for v, _a, _t in vols])
        if cov > 0.97 or names == CHEST + ABDOMEN:
            break
    thin = min(t for _v, _a, t in vols)
    stack = np.stack([np.nan_to_num(v, nan=0.0) for v, _a, _t in vols]); valid = np.stack([np.isfinite(v) for v, _a, _t in vols])
    rw = np.array([thin / t for _v, _a, t in vols], np.float32)[:, None, None, None] * valid
    mean = (rw * stack).sum(0) / np.maximum(rw.sum(0), 1e-6)
    g = np.stack(np.gradient(gaussian_filter(mean, 0.6 / fine)), -1)
    gn = np.linalg.norm(g, axis=-1) + 1e-6
    w = np.stack([((1 - np.abs(g @ ax.astype(np.float32)) / gn) ** 2 + 0.05) for _v, ax, _t in vols]) * rw
    fused = (w * stack).sum(0) / np.maximum(w.sum(0), 1e-6)
    fused[rw.sum(0) == 0] = np.nan
    return fused, lo, fine, '+'.join(names)

# reference hex8
NU = 0.3
def hex_ref(H):
    lam = NU / ((1 + NU) * (1 - 2 * NU)); mu = 0.5 / (1 + NU)
    D = np.zeros((6, 6)); D[:3, :3] = lam; D[np.arange(3), np.arange(3)] += 2 * mu; D[3:, 3:] = np.eye(3) * mu
    s = np.array([-1, 1, 1, -1, -1, 1, 1, -1]); t = np.array([-1, -1, 1, 1, -1, -1, 1, 1]); r = np.array([-1, -1, -1, -1, 1, 1, 1, 1])
    def Bm(xi, eta, ze):
        dN = np.stack([s * (1 + t * eta) * (1 + r * ze), t * (1 + s * xi) * (1 + r * ze), r * (1 + s * xi) * (1 + t * eta)], 0) / 8 * (2 / H)
        B = np.zeros((6, 24))
        for a in range(8):
            dx, dy, dz = dN[:, a]; c = 3 * a
            B[0, c] = dx; B[1, c + 1] = dy; B[2, c + 2] = dz; B[3, c] = dy; B[3, c + 1] = dx; B[4, c + 1] = dz; B[4, c + 2] = dy; B[5, c] = dz; B[5, c + 2] = dx
        return B
    g = 1 / np.sqrt(3); K = np.zeros((24, 24))
    for a in (-g, g):
        for b in (-g, g):
            for c in (-g, g):
                B = Bm(a, b, c); K += B.T @ D @ B * (H / 2) ** 3
    return K, Bm(0, 0, 0), D

def _merge(items, radius, cos_min=None):
    """Greedy merge of attachment points closer than `radius` mm (and, for pulls, pointing alike)."""
    out = []
    for it in items:
        for o in out:
            if np.linalg.norm(o['p'] - it['p']) < radius and (cos_min is None or o['d'] @ it['d'] > cos_min):
                o['n'] += 1; o['p'] += (it['p'] - o['p']) / o['n']
                if cos_min is not None:
                    o['d'] = o['d'] * (o['n'] - 1) + it['d']; o['d'] /= np.linalg.norm(o['d'])
                if it['name'] not in o['names']: o['names'].append(it['name'])
                break
        else:
            out.append(dict(it, n=1, names=[it['name']], p=it['p'].copy()))
    return out


def attachments(bi, sdf_at):
    """The bone's rig attachments as candidate loads: (kind, point mm, direction, names)."""
    P = chain['body_position'] * 1000
    pulls, pushes, joints = [], [], []
    def short(nm):
        return nm.split(' 0')[0].split(' rim')[0].split(' ->')[0]
    for a_, b_, la, lb, names, modes in ((chain['c_a'], chain['c_b'], chain['c_local_a'], chain['c_local_b'], cnames, chain['c_mode']),
                                         (chain['m_a'], chain['m_b'], chain['m_local_a'], chain['m_local_b'], mnames, None)):
        for mine, other, lm, lo in ((a_, b_, la, lb), (b_, a_, lb, la)):
            for k in np.where(mine == bi)[0]:
                p = lm[k] * 1000 + P[bi]; q = lo[k] * 1000 + P[other[k]]
                nm = short(names[k]); mode = 1 if modes is None else int(modes[k])
                if mode == 0:
                    joints.append({'p': p, 'd': None, 'name': nm}); continue
                if abs(sdf_at(p[None])[0]) > 6: continue
                d = q - p; L = np.linalg.norm(d)
                if L > 1.0:
                    pulls.append({'p': p, 'd': d / L, 'name': nm})
                if nm.startswith('Disc'):
                    pushes.append({'p': p, 'd': None, 'name': nm})
    for k in range(len(chain['pair_a'])):
        for side, body in (('a', chain['pair_a'][k]), ('b', chain['pair_b'][k])):
            if body != bi: continue
            other = BODIES[chain['pair_b'][k] if side == 'a' else chain['pair_a'][k]]
            pts = chain[f'pair_samples_{side}_{k}'] * 1000 + P[bi]
            pts = pts[np.abs(sdf_at(pts)) < 4]
            if len(pts) < 5: continue
            # a few contact patches per neighbour (farthest-point seeds, nearest assignment)
            seeds = [pts[0]]
            dd = np.linalg.norm(pts - seeds[0], axis=1)
            while len(seeds) < 4 and dd.max() > 12:
                seeds.append(pts[dd.argmax()]); dd = np.minimum(dd, np.linalg.norm(pts - seeds[-1], axis=1))
            lab = np.argmin(np.linalg.norm(pts[:, None] - np.array(seeds)[None], axis=2), axis=1)
            for c in range(len(seeds)):
                pushes.append({'p': pts[lab == c].mean(0), 'd': None, 'name': f'contact with {other}'})
    r = 6.0
    while True:
        pl, ps, jt = _merge(pulls, r, 0.8), _merge(pushes, r), _merge(joints, 3.0)
        if len(pl) + len(ps) + 6 * len(jt) <= MAX_CASES or r > 40: break
        r *= 1.4
    return pl, ps, jt


def run(name):
    t0 = time.time()
    bi = BODIES.index(name)
    fpath = cj['field_paths'][str(bi)].split('/')[-1]
    f = np.load(CACHE + fpath); org = f['origin'] * 1000; vox = float(f['voxel']) * 1000; sdf = f['values'] * 1000
    def sdf_at(p):
        return map_coordinates(sdf, ((p - org) / vox).T, order=1, cval=99)
    vol = (sdf < 0).sum() * vox ** 3
    H = max(1.0, (vol / MAX_ELEMS) ** (1 / 3)); H = max(1.0, round(H * 4) / 4)
    n = np.floor((np.array(sdf.shape) - 1) * vox / H).astype(int)
    ijk = np.indices(n).reshape(3, -1).T
    cent = org + (ijk + 0.5) * H
    inside = (sdf_at(cent) < 0).reshape(n)
    lab, _ = label(inside); sz = np.bincount(lab.ravel()); sz[0] = 0; inside = lab == sz.argmax()
    E_idx = np.argwhere(inside); ne = len(E_idx); ec = org + (E_idx + 0.5) * H
    lo = ec.min(0) - H; hi = ec.max(0) + H
    fhu, flo, fine, used = fused_hu(lo, hi)
    fpts = flo + np.indices(fhu.shape).reshape(3, -1).T * fine
    fin = sdf_at(fpts) < 0
    eidx = np.floor((fpts - org) / H).astype(int)
    lut = -np.ones(n, np.int64); lut[tuple(E_idx.T)] = np.arange(ne)
    ei = eidx[fin]; inb = np.all((ei >= 0) & (ei < n), axis=1)
    owner = -np.ones(len(ei), np.int64); owner[inb] = lut[tuple(ei[inb].T)]
    fv = fhu.ravel()[fin]; okv = (owner >= 0) & np.isfinite(fv)
    ssum = np.bincount(owner[okv], fv[okv], minlength=ne); cnt = np.bincount(owner[okv], minlength=ne)
    hu = np.where(cnt > 0, ssum / np.maximum(cnt, 1), np.nan)
    if (cnt == 0).any():   # tiny elements with no fine voxel inside: centre sample
        miss = np.where(cnt == 0)[0]
        hu[miss] = map_coordinates(np.nan_to_num(fhu, nan=np.nanmedian(fhu)), ((ec[miss] - flo) / fine).T, order=1)
    good = np.isfinite(hu)
    if good.mean() < 0.7 or np.nanmedian(hu) < 150:   # bone mostly outside the scan, or not lined up with it
        return {'bone': name, 'skipped': f'only {good.mean():.0%} of the bone is in the scan (median {np.nanmedian(hu):.0f} HU)'}
    hu = np.where(good, hu, np.nanmedian(hu))
    rho = np.clip(0.0008 * hu, 0.02, 1.4)
    E = np.clip(-34.7 + 3230 * rho, 20, None)
    sd = sdf_at(ec)
    corner = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]])
    uniq, inv = np.unique((E_idx[:, None, :] + corner[None]).reshape(-1, 3), axis=0, return_inverse=True)
    conn = inv.reshape(ne, 8); nn = len(uniq); X = org + uniq * H
    Ke, B0, Dm = hex_ref(H)
    dofs = (3 * conn[:, :, None] + np.arange(3)).reshape(ne, 24)
    K = sp.coo_matrix(((E[:, None, None] * Ke[None]).ravel(), (np.repeat(dofs, 24, 1).ravel(), np.tile(dofs, (1, 24)).ravel())), shape=(3 * nn, 3 * nn)).tocsc()
    K = K + sp.identity(3 * nn, format='csc') * (np.median(E) * H * 1e-5)   # weak foundation (rigid modes only)
    # surface nodes and sites
    nd_sd = map_coordinates(sdf, ((X - org) / vox).T, order=1, cval=99)
    surf = np.where(nd_sd > -1.5 * H)[0]
    pl, ps, jt = attachments(bi, sdf_at)
    # outward surface normal at every node from the distance field
    eps_ = 0.5
    grad = np.stack([(map_coordinates(sdf, ((X + eps_ * np.eye(3)[k] - org) / vox).T, order=1, cval=99)
                      - map_coordinates(sdf, ((X - eps_ * np.eye(3)[k] - org) / vox).T, order=1, cval=99)) / (2 * eps_) for k in range(3)], 1)
    nrm = grad / np.maximum(np.linalg.norm(grad, axis=1, keepdims=True), 1e-9)
    st = cKDTree(X[surf])
    def patch(p, r):
        idx = st.query_ball_point(p, r)
        if len(idx) < 3: idx = list(st.query(p, k=6)[1])
        return surf[np.array(idx)]
    # inertia relief: lumped node masses from element density
    mnode = np.zeros(nn); np.add.at(mnode, conn.ravel(), np.repeat(rho / 8, 8))
    cm = (mnode[:, None] * X).sum(0) / mnode.sum(); rX = X - cm
    J = (mnode[:, None, None] * ((rX ** 2).sum(1)[:, None, None] * np.eye(3) - rX[:, :, None] * rX[:, None, :])).sum(0)
    Jinv = np.linalg.inv(J)
    def balanced(nodes, f):     # f: (len(nodes),3) applied forces -> balanced global load vector
        F = np.zeros((nn, 3)); np.add.at(F, nodes, f)
        R = F.sum(0); M = np.cross(rX, F).sum(0)
        acc = R / mnode.sum(); alp = Jinv @ M
        F -= mnode[:, None] * (acc + np.cross(alp, rX))
        return F.ravel()
    cases, labels = [], []
    rp = max(4.0, 1.6 * H)
    for it in pl:
        nodes = patch(it['p'], rp)
        cases.append(balanced(nodes, np.tile(it['d'] / len(nodes), (len(nodes), 1))))
        labels.append(('pull', ', '.join(it['names'][:3])))
    for it in ps:
        nodes = patch(it['p'], rp)
        f = -nrm[nodes]; f /= len(nodes)
        cases.append(balanced(nodes, f)); labels.append(('push', ', '.join(it['names'][:3])))
    for it in jt:
        dsurf = st.query(it['p'])[0]
        nodes = patch(it['p'], max(8.0, dsurf + 6.0))
        for d in np.vstack([np.eye(3), -np.eye(3)]):
            sel = nodes[(-nrm[nodes]) @ d > 0.3]
            if len(sel) < 3: continue
            cases.append(balanced(sel, np.tile(d / len(sel), (len(sel), 1))))
            labels.append(('joint', ', '.join(it['names'][:2]) + f' pushing {"+-"[int(d.sum() < 0)]}{"xyz"[int(np.abs(d).argmax())]}'))
    if len(cases) < 2:
        return {'bone': name, 'skipped': 'fewer than 2 attachments'}
    S = np.array([it['p'] for it in pl + ps + jt]); snames = [', '.join(it['names'][:3]) for it in pl + ps + jt]
    Fm = np.stack(cases, 1)
    big = np.abs(Fm).max(1).reshape(nn, 3).max(1)
    allp = np.where(big > np.percentile(big, 90))[0]
    t1 = time.time()
    print(name, 'dof', 3 * nn, 'cases', Fm.shape[1], 'H', H, flush=True)
    lu = spl.splu(K, permc_spec='COLAMD')
    Um = lu.solve(Fm)
    t2 = time.time()
    nc = Fm.shape[1]
    sig = np.zeros((ne, 6, nc), np.float32); sed = np.zeros((ne, nc))
    for c0 in range(0, nc, 16):
        ue = Um[dofs, c0:c0 + 16]
        eps = np.einsum('ij,ejc->eic', B0, ue)
        sg = E[:, None, None] * np.einsum('ij,ejc->eic', Dm, eps)
        sig[:, :, c0:c0 + 16] = sg; sed[:, c0:c0 + 16] = 0.5 * np.einsum('eic,eic->ec', sg, eps)
    del Um, Fm
    dl = cKDTree(X[allp]).query(ec)[0]
    use = (dl > 2.5 * H) & (sd < -0.75 * H) if ((dl > 2.5 * H) & (sd < -0.75 * H)).sum() > 200 else (dl > 1.5 * H)
    if use.sum() < 50:
        use = np.ones(ne, bool)
    t = rho ** D_EXP
    A = sed[use] / t[use, None]; sc = A.mean(0) + 1e-30
    beta = nnls(A / sc, np.ones(use.sum()), maxiter=50 * A.shape[1])[0] / sc
    pred = sed @ beta
    corr = float(np.corrcoef(np.log(pred[use] + 1e-30), np.log(t[use]))[0, 1])
    alpha = np.sqrt(beta)
    Sg = np.einsum('eic,c->ei', sig, alpha)
    T = np.zeros((ne, 3, 3)); T[:, 0, 0] = Sg[:, 0]; T[:, 1, 1] = Sg[:, 1]; T[:, 2, 2] = Sg[:, 2]
    T[:, 0, 1] = T[:, 1, 0] = Sg[:, 3]; T[:, 1, 2] = T[:, 2, 1] = Sg[:, 4]; T[:, 0, 2] = T[:, 2, 0] = Sg[:, 5]
    w, v = np.linalg.eigh(T)
    s3, s1 = w[:, 0], w[:, 2]
    signed = np.where(-s3 >= s1, s3, s1)
    scale = np.percentile(np.abs(signed), 97) + 1e-30
    val = np.clip(signed / scale, -1, 1)
    mesh = np.load(CACHE + fpath.replace('_1mm.npz', '.npz'))
    V = mesh['vertices'] * 1000
    dd, jj = cKDTree(ec).query(V, k=4)
    wts = 1 / np.maximum(dd, 0.3); vval = (val[jj] * wts).sum(1) / wts.sum(1)
    share = alpha / max(alpha.sum(), 1e-30)
    top = []
    for k in np.argsort(-share)[:8]:
        if share[k] < 0.03: break
        top.append({'share': round(float(share[k]) * 100, 1), 'kind': labels[k][0], 'what': labels[k][1]})
    np.savez_compressed(f'{OUT}/{name}.npz', vertices_scan_m=mesh['vertices'].astype(np.float32), triangles=mesh['triangles'],
                        value=vval.astype(np.float32), elem_centre_scan_mm=ec.astype(np.float32), elem_value=val.astype(np.float32),
                        elem_compression_dir=v[:, :, 0].astype(np.float32), sites_scan_mm=S, site_names=np.array(snames))
    res = {'bone': name, 'element_mm': H, 'elements': int(ne), 'attachments': len(S), 'load_cases': len(labels), 'fit_log_corr': round(corr, 3),
           'compressed_surface_pct': round(float((vval < -0.1).mean()) * 100), 'stretched_surface_pct': round(float((vval > 0.1).mean()) * 100),
           'median_hu': round(float(np.median(hu))), 'ct_series': used, 'top_loads': top, 'seconds': round(time.time() - t0)}
    print(json.dumps({k: res[k] for k in ('bone', 'element_mm', 'elements', 'load_cases', 'fit_log_corr', 'seconds')}), flush=True)
    return res

if __name__ == '__main__':
    names = ONLY or [b for b in BODIES if b not in ESTIMATED]
    summ_path = f'{OUT}/summary.json'
    summary = json.load(open(summ_path)) if os.path.exists(summ_path) else {}
    for nm in names:
        try:
            summary[nm] = run(nm)
        except Exception as e:
            import traceback; traceback.print_exc()
            summary[nm] = {'bone': nm, 'error': repr(e)}
        json.dump(summary, open(summ_path, 'w'), indent=1)
