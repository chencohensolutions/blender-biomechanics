"""Automatic rib-cage alignment for any pose (bpy-free, numpy only).

Every rib gets a full rotation (3 DOF, rotation vector) about its own head, which keeps it
seated on the vertebral body by construction. The tubercle (costotransverse joint) may slide
TUBERCLE_SLACK_MM and is penalised beyond that, so the motion is the natural costovertebral
hinge plus the few degrees of play the real joint has.

Mirror measure (hen's main criterion): the left rib's centreline is mirrored across the
mid-sagittal plane of its level (pelvis lateral axis, through the vertebra centre) and
compared with the right rib's centreline point by point at equal arc-length fractions.
From that we report, per pair, the raw RMS distance, and the rigid offset (mm) and rotation
(deg) that would still have to be applied to the mirrored left rib to land on the right rib
(Kabsch fit), plus the RMS left over after that fit (pure shape difference of the scan).

The alignment runs in two stages:
  stage 1  each left/right pair on its own (6 DOF): minimise the mirror distance, with the
           seating slack, sternum closure and a small-rotation prior;
  stage 2  each pair moves as one symmetric unit (one rotation vector per pair, applied to
           the left rib and mirrored onto the right) against its neighbours: intercostal
           gaps smooth down the cage and equal left/right and never under GAP_MIN_MM,
           smooth declination profile, closure, seating; the mirror term is kept so the
           pair symmetry from stage 1 survives.
Both stages are bounded Levenberg-Marquardt with several starts (zero plus random hinge
offsets); the best run wins. The sternum is then fitted by Kabsch onto the new costal ends
of ribs 1-7, and the cartilage pieces ride with their ribs.

Inputs are plain arrays in world units (Blender units); see `RibCage`.
"""

import numpy as np

SAMPLES = 12
GAP_FRACTIONS = (0.3, 0.5, 0.7, 0.9)
GAP_MIN_MM = 6.0
TUBERCLE_SLACK_MM = 1.5
MIRROR_HUBER_MM = 12.0
GAP_SMOOTH_MAX_LEVEL = 11  # floating ribs 11-12 naturally hang lower
LARGE_TURN_DEG = 8.0
REFERENCE_LARGE_TURN_DEG = 20.0
MAX_ANGLE_DEG = 10.0
STAGE2_ANGLE_DEG = 8.0
REFERENCE_ANGLE_DEG = 25.0
TERMS = ("mirror", "reference", "gap", "decl", "closure", "seated", "small")
REFERENCE_HUBER_MM = 15.0


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def rotation_matrices(rotvecs):
    """(N,3) rotation vectors -> (N,3,3) matrices (Rodrigues)."""
    rotvecs = np.asarray(rotvecs, dtype=np.float64).reshape(-1, 3)
    theta = np.linalg.norm(rotvecs, axis=1)
    k = rotvecs / np.where(theta > 1e-12, theta, 1.0)[:, None]
    K = np.zeros((len(rotvecs), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -k[:, 2], k[:, 1], k[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 0], -k[:, 1], k[:, 0]
    s, c = np.sin(theta)[:, None, None], (1 - np.cos(theta))[:, None, None]
    return np.eye(3)[None] + s * K + c * (K @ K)


def rotation_about(axis, angle):
    return rotation_matrices([unit(axis) * angle])[0]


def body_frame(hip_left, hip_right):
    """(lateral, anterior, up) unit vectors of the pelvis: lateral left->right, up = world z."""
    lateral = unit(np.asarray(hip_right) - np.asarray(hip_left))
    up = np.array([0.0, 0.0, 1.0])
    anterior = unit(np.cross(lateral, up))
    up = unit(np.cross(anterior, lateral))
    return lateral, anterior, up


def centreline(points, head, end, bins=30):
    """Polyline (bins,3) from the head to the costal end through the middle of the rib.

    The rib is close to a planar arc: vertices are ordered by their angle about the arc's
    normal (PCA) measured from the head, binned, and each bin averaged.
    """
    points = np.asarray(points, dtype=np.float64)
    c = points.mean(axis=0)
    _u, _s, vt = np.linalg.svd(points - c, full_matrices=False)
    e1, e2 = vt[0], vt[1]
    xy = np.stack([(points - c) @ e1, (points - c) @ e2], axis=1)
    h = np.array([(head - c) @ e1, (head - c) @ e2])
    t = np.array([(end - c) @ e1, (end - c) @ e2])
    a0, a1 = np.arctan2(h[1], h[0]), np.arctan2(t[1], t[0])
    angles = np.arctan2(xy[:, 1], xy[:, 0]) - a0
    # the rib arc from head to end may span more than 180 deg: take the way round that holds the vertices
    short = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
    best = None
    for span in (short, short - np.sign(short) * 2 * np.pi):
        if abs(span) < 1e-3:
            continue
        f = (angles % (2 * np.pi)) / (span % (2 * np.pi)) if span > 0 else ((-angles) % (2 * np.pi)) / ((-span) % (2 * np.pi))
        inside = ((f >= 0) & (f <= 1)).sum()
        if best is None or inside > best[0]:
            best = (inside, span, f)
    _n, span, frac = best
    idx = np.clip((frac * bins).astype(int), 0, bins - 1)
    inside = (frac >= -0.02) & (frac <= 1.02)
    line = np.full((bins, 3), np.nan)
    for b in range(bins):
        sel = inside & (idx == b)
        if sel.any():
            line[b] = points[sel].mean(axis=0)
    line[0], line[-1] = head, end
    ok = ~np.isnan(line[:, 0])
    for d in range(3):
        line[:, d] = np.interp(np.arange(bins), np.flatnonzero(ok), line[ok, d])
    return line


def resample(line, fractions):
    """Resample a polyline at the given arc-length fractions, (len(fractions),3)."""
    seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    s /= s[-1] if s[-1] > 0 else 1.0
    f = np.asarray(fractions, dtype=np.float64)
    return np.stack([np.interp(f, s, line[:, d]) for d in range(3)], axis=1)


def point_polyline_distance(p, line):
    """(K,3) points vs (M,3) polyline -> (K,) distance to the nearest segment."""
    a, b = line[:-1], line[1:]
    ab = b - a
    ab2 = np.maximum((ab * ab).sum(axis=1), 1e-18)
    ap = p[:, None, :] - a[None]
    t = np.clip((ap * ab[None]).sum(axis=2) / ab2[None], 0.0, 1.0)
    closest = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(p[:, None, :] - closest, axis=2).min(axis=1)


def kabsch(src, dst):
    """Rigid (R, t) with dst ~ R src + t; returns (R, t)."""
    ca, cb = src.mean(axis=0), dst.mean(axis=0)
    H = (src - ca).T @ (dst - cb)
    U, _s, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def rotation_angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


class RibCage:
    """Geometry of the cage in the current pose.

    ribs: {name: {"points": (N,3) world, "head": (3,), "tubercle": (3,), "vertebra": name, "end": (3,)}}
    vertebrae: {name: (3,) world centre}
    sternum: {"attach": {rib name: (3,) world sternal attachment}} or None
    closures: optional list of (rib_a, point_a, rib_b, point_b): world points on two bones
              (rib_b may be "sternum") whose distance must be kept (cartilage strings)
    """

    def __init__(self, ribs, vertebrae, sternum, hip_left, hip_right, units_per_mm, closures=None, reference=None):
        self.ribs = ribs
        self.closures = list(closures or [])
        self.reference = reference  # {rib name: (SAMPLES,3) centreline relative to the head, pelvis frame}
        self.tubercle_slack_mm = None  # None: TUBERCLE_SLACK_MM
        self.max_turn_deg = None  # None: the module caps
        self.vertebrae = vertebrae
        self.sternum = sternum
        self.lateral, self.anterior, self.up = body_frame(hip_left, hip_right)
        self.units_per_mm = float(units_per_mm)
        self.levels = sorted({int(n.rsplit("_", 1)[1]) for n in ribs})
        self.names = [n for _l, L, R in self.pairs() for n in (L, R)]
        self.index = {n: i for i, n in enumerate(self.names)}
        self.head = np.array([ribs[n]["head"] for n in self.names])
        self.tubercle = np.array([ribs[n]["tubercle"] for n in self.names])
        self.end = np.array([ribs[n]["end"] for n in self.names])
        self.vert = np.array([vertebrae[ribs[n]["vertebra"]] for n in self.names])
        lines = [centreline(ribs[n]["points"], ribs[n]["head"], ribs[n]["end"]) for n in self.names]
        self.line = np.array([resample(l, np.linspace(0.0, 1.0, SAMPLES)) for l in lines])
        self.gap_pts = np.array([resample(l, GAP_FRACTIONS) for l in lines])
        self.hinge = np.array([self.hinge_axis(n) for n in self.names])
        self.left = [self.index[L] for _l, L, _R in self.pairs()]
        self.right = [self.index[R] for _l, _L, R in self.pairs()]
        self.frame = np.stack([self.lateral, self.anterior, self.up], axis=1)  # world -> pelvis: v @ frame
        self.sagittal = self.frame[:, 1:]  # world -> (anterior, up): the lateral projection

    def relative_lines(self, rotvecs=None):
        """Centrelines relative to each head, in the pelvis frame: {name: (SAMPLES,3)}."""
        rot = np.zeros((len(self.names), 3)) if rotvecs is None else np.array([rotvecs.get(n, np.zeros(3)) for n in self.names])
        line = self.rotated(rot, self.line)
        return {n: (line[i] - self.head[i]) @ self.frame for i, n in enumerate(self.names)}

    def pairs(self):
        out = []
        for level in self.levels:
            L, R = f"rib_left_{level}", f"rib_right_{level}"
            if L in self.ribs and R in self.ribs:
                out.append((level, L, R))
        return out

    def hinge_axis(self, name):
        rib = self.ribs[name]
        axis = rib["tubercle"] - rib["head"]
        if np.linalg.norm(axis) < 1e-6:
            axis = self.lateral * (1.0 if "right" in name else -1.0)
        return unit(axis)

    def rotated(self, rotvecs, what):
        """Apply per-rib rotations about the heads to (R,3) or (R,K,3) arrays."""
        R = rotation_matrices(rotvecs)
        if what.ndim == 3:
            return np.einsum("rij,rkj->rki", R, what - self.head[:, None, :]) + self.head[:, None, :]
        return np.einsum("rij,rj->ri", R, what - self.head) + self.head

    def declination(self, ends):
        axis = ends - self.head
        return np.degrees(np.arctan2(-(axis @ self.up), np.hypot(axis @ self.anterior, axis @ self.lateral)))

    def mirror(self, pts, rib_index):
        """Mirror points across the sagittal plane through the rib's vertebra centre."""
        d = (pts - self.vert[rib_index]) @ self.lateral
        return pts - 2.0 * d[..., None] * self.lateral

    def mirror_rotvec(self, rotvec):
        """A rotation vector mirrored across the sagittal plane (pseudo-vector)."""
        n = self.lateral
        return -(rotvec - 2.0 * (rotvec @ n) * n)

    def pair_rotvecs(self, pair_rot):
        """(P,3) one rotation per pair -> (R,3) per rib: left gets it, right gets the mirror."""
        out = np.zeros((len(self.names), 3))
        for k, (li, ri) in enumerate(zip(self.left, self.right)):
            out[li] = pair_rot[k]
            out[ri] = self.mirror_rotvec(pair_rot[k])
        return out

    def rotvec_transform(self, name, rotvec):
        R = rotation_matrices([rotvec])[0]
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = self.ribs[name]["head"] - R @ self.ribs[name]["head"]
        return T


class Cost:
    """Residual terms of the cage for a full (R,3) rotation set."""

    def __init__(self, cage):
        self.cage = cage
        items = list(cage.closures)
        if not items and cage.sternum:
            items = [(n, cage.ribs[n]["end"], "sternum", p) for n, p in cage.sternum["attach"].items() if n in cage.index]
        self.cl_a = np.array([cage.index[a] for a, _pa, _b, _pb in items], dtype=int)
        self.cl_b = np.array([cage.index.get(b, -1) for _a, _pa, b, _pb in items], dtype=int)
        self.cl_pa = np.array([pa for _a, pa, _b, _pb in items]).reshape(-1, 3)
        self.cl_pb = np.array([pb for _a, _pa, _b, pb in items]).reshape(-1, 3)
        self.closure_base = np.linalg.norm(self.cl_pa - self.cl_pb, axis=1) if len(items) else np.zeros(0)
        self.closure_idx = list(self.cl_a)
        self.mm = 1.0 / cage.units_per_mm
        decl0 = cage.declination(cage.end)
        self.decl_base = 0.5 * (decl0[cage.left] + decl0[cage.right])

    def state(self, rot):
        cage = self.cage
        return {
            "rot": np.asarray(rot, dtype=np.float64).reshape(-1, 3),
            "line": cage.rotated(rot, cage.line),
            "gap_pts": cage.rotated(rot, cage.gap_pts),
            "ends": cage.rotated(rot, cage.end),
            "tub": cage.rotated(rot, cage.tubercle),
        }

    def mirror_term(self, st, pairs):
        cage, mm = self.cage, self.mm
        out = []
        for li, ri in pairs:
            # what a true lateral view shows: left and right centrelines projected on the sagittal plane
            diff = ((cage.mirror(st["line"][li], li) - st["line"][ri]) @ cage.sagittal) * mm
            dist = np.linalg.norm(diff, axis=1)
            scale = np.where(dist > MIRROR_HUBER_MM, np.sqrt(np.maximum(2 * MIRROR_HUBER_MM * dist - MIRROR_HUBER_MM**2, 0.0)) / np.maximum(dist, 1e-9), 1.0)
            out.append((diff * scale[:, None]).ravel() / 3.0)
        return np.concatenate(out) if out else np.zeros(0)

    def reference_term(self, st):
        """Each rib's orientation vs the reference cage (relative to the head, pelvis frame)."""
        ref = self.cage.reference
        if not ref:
            return np.zeros(0)
        out = []
        for i, n in enumerate(self.cage.names):
            if n not in ref:
                continue
            diff = ((st["line"][i] - self.cage.head[i]) @ self.cage.frame - ref[n]) * self.mm
            dist = np.linalg.norm(diff, axis=1)
            scale = np.where(dist > REFERENCE_HUBER_MM, np.sqrt(np.maximum(2 * REFERENCE_HUBER_MM * dist - REFERENCE_HUBER_MM**2, 0.0)) / np.maximum(dist, 1e-9), 1.0)
            out.append((diff * scale[:, None]).ravel() / 3.0)
        return np.concatenate(out)

    def gaps(self, st):
        mm = self.mm
        gaps = {}
        for side, idx in (("L", self.cage.left), ("R", self.cage.right)):
            for a, b in zip(idx, idx[1:]):
                gaps[(side, b)] = point_polyline_distance(st["gap_pts"][b], st["line"][a]) * mm
        return gaps

    def gap_term(self, st):
        gaps = self.gaps(st)
        g = []
        for side, idx in (("L", self.cage.left), ("R", self.cage.right)):
            seq = [gaps[(side, b)] for b in idx[1:]]
            levels = [self.cage.levels[k] for k in range(1, len(idx))]
            for (u, v), lv in zip(zip(seq, seq[1:]), levels[1:]):
                if lv <= GAP_SMOOTH_MAX_LEVEL:
                    g.append((u - v) / 3.0)
            for u in seq:
                g.append(np.maximum(0.0, GAP_MIN_MM - u))
        for lb, rb in zip(self.cage.left[1:], self.cage.right[1:]):
            g.append((gaps[("L", lb)] - gaps[("R", rb)]) / 3.0)
        return np.concatenate(g)

    def decl_term(self, st):
        decl = self.cage.declination(st["ends"])
        d = []
        for idx in (self.cage.left, self.cage.right):
            seq = decl[idx]
            d.append((seq[1:-1] - 0.5 * (seq[:-2] + seq[2:])) / 2.0)
        # keep each pair's mean declination where the pose had it: the alignment evens the
        # cage, it does not re-pose it
        if not self.cage.reference:
            pair_mean = 0.5 * (decl[self.cage.left] + decl[self.cage.right])
            d.append((pair_mean - self.decl_base) / 2.0)
        return np.concatenate(d)

    def closure_points(self, rot):
        R = rotation_matrices(rot)
        pa = np.einsum("nij,nj->ni", R[self.cl_a], self.cl_pa - self.cage.head[self.cl_a]) + self.cage.head[self.cl_a]
        pb = self.cl_pb.copy()
        on_rib = self.cl_b >= 0
        if on_rib.any():
            idx = self.cl_b[on_rib]
            pb[on_rib] = np.einsum("nij,nj->ni", R[idx], self.cl_pb[on_rib] - self.cage.head[idx]) + self.cage.head[idx]
        return pa, pb

    def closure_term(self, st, ribs=None):
        if not len(self.cl_a):
            return np.zeros(0)
        pa, pb = self.closure_points(st["rot"])
        d = (np.linalg.norm(pa - pb, axis=1) - self.closure_base) * self.mm / 1.0
        if ribs is not None:
            keep = np.isin(self.cl_a, list(ribs)) | np.isin(self.cl_b, list(ribs))
            d = d[keep]
        return d

    def seated_term(self, st, ribs=None):
        slide = np.linalg.norm(st["tub"] - self.cage.tubercle, axis=1) * self.mm
        if ribs is not None:
            slide = slide[list(ribs)]
        slack = TUBERCLE_SLACK_MM if self.cage.tubercle_slack_mm is None else self.cage.tubercle_slack_mm
        return np.maximum(0.0, slide - slack) / 0.5

    def small_term(self, rot, ribs=None):
        if ribs is not None:
            rot = rot[list(ribs)]
        deg = np.degrees(np.linalg.norm(rot, axis=1))
        cap = REFERENCE_LARGE_TURN_DEG if self.cage.reference else LARGE_TURN_DEG
        if self.cage.max_turn_deg is not None:
            cap = self.cage.max_turn_deg
        return np.concatenate([deg / 8.0, np.maximum(0.0, deg - cap) / 1.0])

    def terms(self, rot):
        st = self.state(rot)
        return {
            "mirror": self.mirror_term(st, list(zip(self.cage.left, self.cage.right))),
            "reference": self.reference_term(st),
            "gap": self.gap_term(st),
            "decl": self.decl_term(st),
            "closure": self.closure_term(st),
            "seated": self.seated_term(st),
            "small": self.small_term(rot),
        }

    def total(self, rot):
        t = self.terms(rot)
        return {k: float(v @ v) for k, v in t.items()} | {"all": float(sum(v @ v for v in t.values()))}


def levenberg_marquardt(fun, x0, bound, max_nfev=4000, damping=1e-2):
    """Bounded (box) LM with a forward-difference Jacobian. Returns (x, cost, evals)."""
    x = np.clip(np.asarray(x0, dtype=np.float64), -bound, bound)
    r = fun(x)
    cost = float(r @ r)
    lam = damping
    evals = 1
    h = 1e-5
    while evals < max_nfev:
        J = np.empty((len(r), len(x)))
        for i in range(len(x)):
            xp = x.copy()
            xp[i] += h
            J[:, i] = (fun(xp) - r) / h
        evals += len(x)
        g = J.T @ r
        if np.abs(g).max() < 1e-8:
            break
        H = J.T @ J
        improved = False
        for _ in range(15):
            delta = -np.linalg.solve(H + lam * (np.diag(np.diag(H)) + 1e-9 * np.eye(len(x))), g)
            xn = np.clip(x + delta, -bound, bound)
            rn = fun(xn)
            evals += 1
            cn = float(rn @ rn)
            if cn < cost:
                x, r, cost = xn, rn, cn
                lam = max(lam / 3.0, 1e-9)
                improved = True
                break
            lam *= 5.0
        if not improved or np.abs(delta).max() < 1e-6:
            break
    return x, cost, evals


def _multistart(fun, n_params, starts, rng, bound, hinge_dirs):
    best = (None, np.inf)
    costs = []
    for s in range(starts):
        if s == 0:
            x0 = np.zeros(n_params)
        else:
            x0 = (hinge_dirs * np.radians(rng.uniform(-10.0, 10.0, len(hinge_dirs)))[:, None] + np.radians(rng.normal(0.0, 1.5, hinge_dirs.shape))).ravel()
        x, c, _e = levenberg_marquardt(fun, x0, bound)
        costs.append(c)
        if c < best[1]:
            best = (x, c)
    return best[0], costs


def align_cage(cage, starts=5, seed=0, max_angle_deg=MAX_ANGLE_DEG, report=print):
    """Two-stage minimisation. Returns ({rib: rotvec}, summary)."""
    cost = Cost(cage)
    n = len(cage.names)
    rng = np.random.default_rng(seed)
    bound = np.radians(max_angle_deg)
    before = cost.total(np.zeros((n, 3)))
    # stage 1: each pair on its own
    rot = np.zeros((n, 3))
    stage1_costs = []
    for li, ri in zip(cage.left, cage.right):
        ribs = (li, ri)

        def fun(x, ribs=ribs, li=li, ri=ri):
            r = rot.copy()
            r[li], r[ri] = x[:3], x[3:]
            st = cost.state(r)
            return np.concatenate([cost.mirror_term(st, [(li, ri)]), cost.closure_term(st, ribs), cost.seated_term(st, ribs), cost.small_term(r, ribs)])

        x, costs = _multistart(fun, 6, starts, rng, bound, cage.hinge[list(ribs)])
        rot[li], rot[ri] = x[:3], x[3:]
        stage1_costs.append(min(costs))
    after1 = cost.total(rot)
    # stage 2: each pair as a symmetric unit against its neighbours
    base = rot.copy()
    P = len(cage.left)
    base_R = rotation_matrices(base)

    def compose(pair_rot):
        """Pair rotation applied after the stage-1 rotation of each rib (about the same head)."""
        extra = cage.pair_rotvecs(pair_rot.reshape(P, 3))
        R = rotation_matrices(extra) @ base_R
        # back to rotation vectors
        out = np.zeros((n, 3))
        for i in range(n):
            M = R[i]
            angle = np.arccos(np.clip((np.trace(M) - 1) / 2, -1, 1))
            if angle < 1e-9:
                continue
            axis = np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]]) / (2 * np.sin(angle))
            out[i] = axis * angle
        return out

    def fun2(x):
        return cost.residuals_from_terms(cost.terms(compose(x))) if hasattr(cost, "residuals_from_terms") else np.concatenate(list(cost.terms(compose(x)).values()))

    hinge_pairs = cage.hinge[cage.left]
    bound2 = np.radians(REFERENCE_ANGLE_DEG if cage.reference else STAGE2_ANGLE_DEG)
    if cage.max_turn_deg is not None:
        bound = bound2 = np.radians(cage.max_turn_deg + 5.0)
    x2, costs2 = _multistart(fun2, 3 * P, starts, rng, bound2, hinge_pairs)
    rot = compose(x2)
    after2 = cost.total(rot)
    summary = {"before": before, "stage1": after1, "stage2": after2, "stage1_pair_costs": stage1_costs, "stage2_run_costs": costs2}
    if report:
        report(f"rib alignment: cost {before['all']:.1f} -> stage 1 {after1['all']:.1f} -> stage 2 {after2['all']:.1f} "
               f"(stage-2 runs {', '.join(f'{c:.1f}' for c in costs2)}); terms after: " + ", ".join(f"{k} {after2[k]:.1f}" for k in TERMS)
               + f"; largest turn {np.degrees(np.linalg.norm(rot, axis=1).max()):.1f} deg")
    return {nm: rot[i].copy() for i, nm in enumerate(cage.names)}, summary


def fit_sternum(cage, rotvecs):
    """Rigid transform (4x4, world) that moves the sternum with the new costal ends of its attached ribs."""
    if not cage.sternum or not cage.sternum["attach"]:
        return np.eye(4)
    rot = np.array([rotvecs.get(n, np.zeros(3)) for n in cage.names])
    ends = cage.rotated(rot, cage.end)
    src, dst = [], []
    for n, point in cage.sternum["attach"].items():
        if n not in cage.index:
            continue
        i = cage.index[n]
        src.append(point)
        dst.append(point + (ends[i] - cage.end[i]))
    src, dst = np.array(src), np.array(dst)
    if len(src) < 3:
        return np.eye(4)
    R, t = kabsch(src, dst)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def rib_transform(cage, name, rotvec):
    return cage.rotvec_transform(name, np.asarray(rotvec, dtype=np.float64))


def _frame(line):
    """Orthonormal frame of a rib centreline: chord head->end, in-plane normal, plane normal."""
    chord = unit(line[-1] - line[0])
    c = line.mean(axis=0)
    _u, _s, vt = np.linalg.svd(line - c, full_matrices=False)
    normal = vt[2]
    normal = normal if normal @ np.cross(chord, c - line[0]) >= 0 else -normal
    return np.stack([chord, unit(np.cross(normal, chord)), unit(normal)], axis=1)


def mirror_table(cage, rotvecs=None):
    """Per pair, in the lateral projection (sagittal plane), left rib mirrored vs right rib:
    (level, raw RMS mm, centroid offset mm, chord tilt deg, head offset mm, shape RMS mm,
     head offset anterior mm, head offset up mm).
    The head offset is what rib rotation cannot remove (it comes from the vertebrae).

    offset / rotation: the rigid move that would still take the mirrored left rib onto the
    right rib (centroid shift, and the angle between the two ribs' chord/plane frames).
    head asymmetry: mirrored left head vs right head; a rotation about the head cannot
    remove it, so it bounds what the alignment can reach.
    """
    rot = np.array([(rotvecs or {}).get(n, np.zeros(3)) for n in cage.names])
    mm = 1.0 / cage.units_per_mm
    line = cage.rotated(rot, cage.line)
    rows = []
    for (level, _L, _R), li, ri in zip(cage.pairs(), cage.left, cage.right):
        src = (cage.mirror(line[li], li)) @ cage.sagittal
        dst = line[ri] @ cage.sagittal
        raw = float(np.sqrt(np.mean(np.sum((src - dst) ** 2, axis=1))) * mm)
        offset = float(np.linalg.norm(dst.mean(axis=0) - src.mean(axis=0)) * mm)
        cs, cd = unit(src[-1] - src[0]), unit(dst[-1] - dst[0])
        tilt = float(np.degrees(np.arctan2(cs[0] * cd[1] - cs[1] * cd[0], cs @ cd)))
        # shape: 2D rigid fit residual
        ca, cb = src.mean(axis=0), dst.mean(axis=0)
        H = (src - ca).T @ (dst - cb)
        U, _s, Vt = np.linalg.svd(H)
        D = np.diag([1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
        R2 = Vt.T @ D @ U.T
        shape = float(np.sqrt(np.mean(np.sum(((src - ca) @ R2.T + cb - dst) ** 2, axis=1))) * mm)
        head_sag = (cage.mirror(cage.head[li], li) - cage.head[ri]) @ cage.sagittal * mm
        rows.append((level, raw, offset, tilt, float(np.linalg.norm(head_sag)), shape, float(head_sag[0]), float(head_sag[1])))
    return rows


def evenness_table(cage, rotvecs=None):
    """Per level: (level, decl L, decl R, gap L mm, gap R mm, tubercle slide L, slide R)."""
    rot = np.array([(rotvecs or {}).get(n, np.zeros(3)) for n in cage.names])
    cost = Cost(cage)
    st = cost.state(rot)
    gaps = cost.gaps(st)
    decl = cage.declination(st["ends"])
    slide = np.linalg.norm(st["tub"] - cage.tubercle, axis=1) * cost.mm
    rows = []
    for (level, _L, _R), li, ri in zip(cage.pairs(), cage.left, cage.right):
        gl = float(gaps[("L", li)].mean()) if ("L", li) in gaps else float("nan")
        gr = float(gaps[("R", ri)].mean()) if ("R", ri) in gaps else float("nan")
        rows.append((level, float(decl[li]), float(decl[ri]), gl, gr, float(slide[li]), float(slide[ri])))
    return rows


def still_off(mirror_rows, even_rows, offset_mm=4.0, rotation_deg=3.0, gap_mm=4.0):
    """Levels whose mirrored partner is still offset / rotated, or whose gaps differ left/right."""
    out = []
    for (level, _raw, offset, tilt, _head, _shape, _ha, _hu), (_l, _dl, _dr, gl, gr, _sl, _sr) in zip(mirror_rows, even_rows):
        gap_diff = (gl - gr) if np.isfinite(gl) else 0.0
        rotation = abs(tilt)
        if offset > offset_mm or rotation > rotation_deg or abs(gap_diff) > gap_mm:
            out.append((level, offset, rotation, gap_diff))
    return out
