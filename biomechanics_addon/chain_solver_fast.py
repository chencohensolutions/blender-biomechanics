"""Numba-compiled twin of `chain_solver.ChainSolver.solve` (bpy-free, runs in the .venv worker).

`FastSolver(solver)` packs a ChainSolver's bodies, distance constraints, muscles,
collision pairs (with their distance fields), pose constraints and optional learned
joint limits (`joint_limits.JointLimit`) into flat arrays, and `solve()` runs the
same algorithm in compiled loops: the same Gauss-Seidel order over constraint
groups, the same per-batch multiplier sharing, the same step caps, screening and
warm start. Results are written back into the ChainSolver's bodies and multipliers
so everything built on the NumPy solver (packages, stats, Blender) keeps working.

The NumPy solver remains the reference: `tests/test_chain_solver_fast.py` checks
that both produce the same poses. Numba is only needed where this module is
imported; Blender never imports it.
"""

import fcntl
import glob
import hashlib
import os
import shutil
import sys

import numpy as np


def _select_cache_dir():
    """Give every version of this file its own Numba cache directory.

    Numba keys its on-disk cache on the source file's timestamp and size, which a
    rewrite can leave unchanged, and several processes compiling at once can leave
    an index that points at machine code built for an older argument layout; both
    showed up as a segfault inside `solve`. A directory named after the source hash
    cannot hold stale code. Older directories are removed. Must run before Numba
    compiles anything in this process; honours an explicit NUMBA_CACHE_DIR.
    """
    if os.environ.get("NUMBA_CACHE_DIR"):
        return
    source = os.path.abspath(__file__)
    try:
        with open(source, "rb") as handle:
            digest = hashlib.sha256(handle.read()).hexdigest()[:16]
    except OSError:
        return
    root = os.path.join(os.path.dirname(source), "__pycache__", "numba")
    target = os.path.join(root, digest)
    try:
        os.makedirs(target, exist_ok=True)
        for other in glob.glob(os.path.join(root, "*")):
            if other != target and os.path.isdir(other):
                shutil.rmtree(other, ignore_errors=True)
    except OSError:
        return
    if "numba" in sys.modules:
        sys.modules["numba"].config.CACHE_DIR = target
    else:
        os.environ["NUMBA_CACHE_DIR"] = target
    return target


_CACHE_DIR = _select_cache_dir()

try:
    from numba import njit, prange
except ImportError as error:  # pragma: no cover - only reached outside the .venv
    raise ImportError("chain_solver_fast needs numba (install requirements into the repository .venv)") from error


# ---------------------------------------------------------------------------
# Small compiled helpers


@njit(cache=True, fastmath=False)
def _quat_to_matrix(q, out):
    n = np.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    w, x, y, z = q[0] / n, q[1] / n, q[2] / n, q[3] / n
    out[0, 0] = 1 - 2 * (y * y + z * z)
    out[0, 1] = 2 * (x * y - z * w)
    out[0, 2] = 2 * (x * z + y * w)
    out[1, 0] = 2 * (x * y + z * w)
    out[1, 1] = 1 - 2 * (x * x + z * z)
    out[1, 2] = 2 * (y * z - x * w)
    out[2, 0] = 2 * (x * z - y * w)
    out[2, 1] = 2 * (y * z + x * w)
    out[2, 2] = 1 - 2 * (x * x + y * y)


@njit(cache=True)
def _all_rotations(quaternions, rotations):
    for i in range(quaternions.shape[0]):
        _quat_to_matrix(quaternions[i], rotations[i])


@njit(cache=True)
def _rotate(r, v, out):
    out[0] = r[0, 0] * v[0] + r[0, 1] * v[1] + r[0, 2] * v[2]
    out[1] = r[1, 0] * v[0] + r[1, 1] * v[1] + r[1, 2] * v[2]
    out[2] = r[2, 0] * v[0] + r[2, 1] * v[1] + r[2, 2] * v[2]


@njit(cache=True)
def _rotate_t(r, v, out):
    out[0] = r[0, 0] * v[0] + r[1, 0] * v[1] + r[2, 0] * v[2]
    out[1] = r[0, 1] * v[0] + r[1, 1] * v[1] + r[2, 1] * v[2]
    out[2] = r[0, 2] * v[0] + r[1, 2] * v[1] + r[2, 2] * v[2]


@njit(cache=True)
def _cross(a, b, out):
    out[0] = a[1] * b[2] - a[2] * b[1]
    out[1] = a[2] * b[0] - a[0] * b[2]
    out[2] = a[0] * b[1] - a[1] * b[0]


@njit(cache=True)
def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(cache=True)
def _norm(a):
    return np.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


@njit(cache=True)
def _apply_body(index, positions, quaternions, linear, angular, inverse_mass, inverse_inertia, max_linear, max_angular, scale):
    """ChainSolver._apply for one body: scaled, capped position and quaternion update."""
    sx = linear[0] * inverse_mass[index] * scale
    sy = linear[1] * inverse_mass[index] * scale
    sz = linear[2] * inverse_mass[index] * scale
    mag = np.sqrt(sx * sx + sy * sy + sz * sz)
    if mag > max_linear:
        f = max_linear / mag
        sx *= f
        sy *= f
        sz *= f
    positions[index, 0] += sx
    positions[index, 1] += sy
    positions[index, 2] += sz
    ax = angular[0] * inverse_inertia[index] * scale
    ay = angular[1] * inverse_inertia[index] * scale
    az = angular[2] * inverse_inertia[index] * scale
    spin = np.sqrt(ax * ax + ay * ay + az * az)
    if spin > max_angular:
        f = max_angular / spin
        ax *= f
        ay *= f
        az *= f
    w = quaternions[index, 0]
    x = quaternions[index, 1]
    y = quaternions[index, 2]
    z = quaternions[index, 3]
    quaternions[index, 0] += 0.5 * (-ax * x - ay * y - az * z)
    quaternions[index, 1] += 0.5 * (ax * w + ay * z - az * y)
    quaternions[index, 2] += 0.5 * (ay * w + az * x - ax * z)
    quaternions[index, 3] += 0.5 * (az * w + ax * y - ay * x)
    n = np.sqrt(
        quaternions[index, 0] ** 2 + quaternions[index, 1] ** 2 + quaternions[index, 2] ** 2 + quaternions[index, 3] ** 2
    )
    quaternions[index, 0] /= n
    quaternions[index, 1] /= n
    quaternions[index, 2] /= n
    quaternions[index, 3] /= n


@njit(cache=True)
def _apply_all(positions, quaternions, linear, angular, inverse_mass, inverse_inertia, max_linear, max_angular):
    for i in range(positions.shape[0]):
        if linear[i, 0] == 0.0 and linear[i, 1] == 0.0 and linear[i, 2] == 0.0 and angular[i, 0] == 0.0 and angular[i, 1] == 0.0 and angular[i, 2] == 0.0:
            continue
        _apply_body(i, positions, quaternions, linear[i], angular[i], inverse_mass, inverse_inertia, max_linear, max_angular, 1.0)


# ---------------------------------------------------------------------------
# Distance fields packed into one flat array


@njit(cache=True)
def _field_sample(values, offset, origin, voxel, shape, px, py, pz):
    """Trilinear signed distance at one local point; beyond the grid the distance grows."""
    ux = shape[0] - 2
    uy = shape[1] - 2
    uz = shape[2] - 2
    cx = (px - origin[0]) / voxel
    cy = (py - origin[1]) / voxel
    cz = (pz - origin[2]) / voxel
    kx = min(max(cx, 0.0), ux + 1.0)
    ky = min(max(cy, 0.0), uy + 1.0)
    kz = min(max(cz, 0.0), uz + 1.0)
    ox = cx - kx
    oy = cy - ky
    oz = cz - kz
    beyond = np.sqrt(ox * ox + oy * oy + oz * oz) * voxel
    bx = min(int(kx), ux)
    by = min(int(ky), uy)
    bz = min(int(kz), uz)
    fx = kx - bx
    fy = ky - by
    fz = kz - bz
    sx = shape[1] * shape[2]
    sy = shape[2]
    flat = offset + bx * sx + by * sy + bz
    c00 = values[flat] * (1 - fx) + values[flat + sx] * fx
    c01 = values[flat + 1] * (1 - fx) + values[flat + sx + 1] * fx
    c10 = values[flat + sy] * (1 - fx) + values[flat + sx + sy] * fx
    c11 = values[flat + sy + 1] * (1 - fx) + values[flat + sx + sy + 1] * fx
    c0 = c00 * (1 - fy) + c10 * fy
    c1 = c01 * (1 - fy) + c11 * fy
    return c0 * (1 - fz) + c1 * fz + beyond


@njit(cache=True)
def _field_gradient(values, offset, origin, voxel, shape, px, py, pz, out):
    """Unit central-difference gradient (one voxel) at a local point."""
    h = voxel
    gx = _field_sample(values, offset, origin, voxel, shape, px + h, py, pz) - _field_sample(values, offset, origin, voxel, shape, px - h, py, pz)
    gy = _field_sample(values, offset, origin, voxel, shape, px, py + h, pz) - _field_sample(values, offset, origin, voxel, shape, px, py - h, pz)
    gz = _field_sample(values, offset, origin, voxel, shape, px, py, pz + h) - _field_sample(values, offset, origin, voxel, shape, px, py, pz - h)
    gx /= 2.0 * h
    gy /= 2.0 * h
    gz /= 2.0 * h
    n = np.sqrt(gx * gx + gy * gy + gz * gz)
    if n > 1e-9:
        out[0] = gx / n
        out[1] = gy / n
        out[2] = gz / n
    else:
        out[0] = 0.0
        out[1] = 0.0
        out[2] = 0.0


@njit(cache=True, parallel=True)
def _screen_pairs(
    positions, rotations, field_values, field_offset, field_origin, field_voxel, field_shape, body_field, body_center,
    pair_body, pair_samples, pair_sample_count, pair_margin, pair_band, cand_idx, cand_count, travel, pair_contact_on,
):
    """CollisionPair.screen for every pair with contact on; each pair writes only its own candidate rows."""
    n_pairs = pair_body.shape[0]
    for pi in prange(n_pairs):
        if not pair_contact_on[pi]:
            cand_count[pi, 0] = 0
            cand_count[pi, 1] = 0
            continue
        tmp = np.empty(3)
        tmp2 = np.empty(3)
        for side in range(2):
            sb = pair_body[pi, side]
            fb = pair_body[pi, 1 - side]
            fi = body_field[fb]
            kept = 0
            threshold = pair_margin[pi] + pair_band[pi] + travel
            for s in range(pair_sample_count[pi, side]):
                _rotate(rotations[sb], pair_samples[pi, side, s], tmp)
                for d in range(3):
                    tmp[d] = tmp[d] + positions[sb, d] - positions[fb, d]
                _rotate_t(rotations[fb], tmp, tmp2)
                dist = _field_sample(
                    field_values, field_offset[fi], field_origin[fi], field_voxel[fi], field_shape[fi],
                    tmp2[0] + body_center[fb, 0], tmp2[1] + body_center[fb, 1], tmp2[2] + body_center[fb, 2],
                )
                if dist < threshold:
                    cand_idx[pi, side, kept] = s
                    kept += 1
            cand_count[pi, side] = kept


# ---------------------------------------------------------------------------
# XPBD batch (ChainSolver._project_batch)


@njit(cache=True)
def _project_batch(
    positions,
    quaternions,
    inverse_mass,
    inverse_inertia,
    max_linear,
    max_angular,
    count,
    index_a,
    index_b,
    point_a,
    point_b,
    normals,
    violation,
    compliance,
    lagrange,
    lower,
    upper,
    delta_out,
    counts_scratch,
    linear_scratch,
    angular_scratch,
):
    """Shared-multiplier XPBD step over `count` constraints; writes delta multipliers to delta_out."""
    n_bodies = positions.shape[0]
    for i in range(n_bodies):
        counts_scratch[i] = 0.0
        linear_scratch[i, 0] = 0.0
        linear_scratch[i, 1] = 0.0
        linear_scratch[i, 2] = 0.0
        angular_scratch[i, 0] = 0.0
        angular_scratch[i, 1] = 0.0
        angular_scratch[i, 2] = 0.0
    lever = np.empty(3)
    offset_a = np.empty(3)
    offset_b = np.empty(3)
    any_moving = False
    for k in range(count):
        a = index_a[k]
        b = index_b[k]
        for d in range(3):
            offset_a[d] = point_a[k, d] - positions[a, d]
            offset_b[d] = point_b[k, d] - positions[b, d]
        _cross(offset_a, normals[k], lever)
        w_a = inverse_mass[a] + inverse_inertia[a] * _dot(lever, lever)
        _cross(offset_b, normals[k], lever)
        w_b = inverse_mass[b] + inverse_inertia[b] * _dot(lever, lever)
        total = w_a + w_b + compliance[k]
        if total > 0.0:
            delta = (-violation[k] - compliance[k] * lagrange[k]) / max(total, 1e-30)
        else:
            delta = 0.0
        clipped = lagrange[k] + delta
        if clipped < lower[k]:
            clipped = lower[k]
        if clipped > upper[k]:
            clipped = upper[k]
        delta = clipped - lagrange[k]
        delta_out[k] = delta
        if delta != 0.0:
            any_moving = True
            counts_scratch[a] += 1.0
            counts_scratch[b] += 1.0
    if not any_moving:
        return
    impulse = np.empty(3)
    torque = np.empty(3)
    for k in range(count):
        if delta_out[k] == 0.0:
            continue
        a = index_a[k]
        b = index_b[k]
        share = max(max(counts_scratch[a], counts_scratch[b]), 1.0)
        delta_out[k] /= share
        for d in range(3):
            impulse[d] = delta_out[k] * normals[k, d]
            offset_a[d] = point_a[k, d] - positions[a, d]
            offset_b[d] = point_b[k, d] - positions[b, d]
        _cross(offset_a, impulse, torque)
        for d in range(3):
            linear_scratch[a, d] -= impulse[d]
            angular_scratch[a, d] -= torque[d]
        _cross(offset_b, impulse, torque)
        for d in range(3):
            linear_scratch[b, d] += impulse[d]
            angular_scratch[b, d] += torque[d]
    _apply_all(positions, quaternions, linear_scratch, angular_scratch, inverse_mass, inverse_inertia, max_linear, max_angular)


# ---------------------------------------------------------------------------
# The solve


@njit(cache=True)
def _solve(
    positions,
    quaternions,
    inverse_mass,
    inverse_inertia,
    max_linear,
    max_angular,
    gravity,
    substeps,
    iterations,
    warm_start,
    sweep_start,
    # distance constraints
    c_a,
    c_b,
    c_local_a,
    c_local_b,
    c_target,
    c_compliance,
    c_mode,
    c_lagrange,
    group_offsets,
    group_members,
    # muscles
    m_a,
    m_b,
    m_local_a,
    m_local_b,
    m_group,
    m_strength,
    m_rest,
    insufficiency_start,
    insufficiency_end,
    activations,
    # pose constraints
    p_body,
    p_target_pos,
    p_target_quat,
    p_pos_compliance,
    p_rot_compliance,
    p_max_pos_step,
    p_max_rot_step,
    p_pos_lagrange,
    p_rot_lagrange,
    # fields
    field_values,
    field_offset,
    field_origin,
    field_voxel,
    field_shape,
    body_field,
    body_center,
    # pairs
    pair_body,
    pair_samples,
    pair_sample_count,
    pair_margin,
    pair_band,
    pair_max_contacts,
    cand_idx,
    cand_count,
    pair_penetration,
    travel,
    # learned limits
    l_a,
    l_b,
    l_w0,
    l_b0,
    l_w1,
    l_b1,
    l_w2,
    l_b2,
    l_in_mean,
    l_in_std,
    l_out_mean,
    l_out_std,
    l_margin_mm,
    l_units_per_mm,
    l_lagrange,
    l_clearance,
    limits_replace_contacts,
    l_pair,
    l_has_range,
    l_neutral_t,
    l_neutral_r,
    l_range_t,
    l_range_r,
    l_active,
    pair_contact_on,
):
    n_bodies = positions.shape[0]
    n_c = c_a.shape[0]
    n_groups = group_offsets.shape[0] - 1
    n_pairs = pair_body.shape[0]
    n_limits = l_a.shape[0]
    rotations = np.empty((n_bodies, 3, 3))
    linear = np.zeros((n_bodies, 3))
    angular = np.zeros((n_bodies, 3))
    counts = np.zeros(n_bodies)
    tmp = np.empty(3)
    tmp2 = np.empty(3)
    offset_a = np.empty(3)
    offset_b = np.empty(3)
    # scratch for batches: a group is at most n_c constraints; contacts at most 2*max_contacts per pair
    batch_cap = max(n_c, 2 * int(pair_max_contacts.max()) if n_pairs > 0 else 1, 1)
    b_ia = np.empty(batch_cap, dtype=np.int64)
    b_ib = np.empty(batch_cap, dtype=np.int64)
    b_pa = np.empty((batch_cap, 3))
    b_pb = np.empty((batch_cap, 3))
    b_n = np.empty((batch_cap, 3))
    b_v = np.empty(batch_cap)
    b_c = np.empty(batch_cap)
    b_l = np.empty(batch_cap)
    b_lo = np.empty(batch_cap)
    b_up = np.empty(batch_cap)
    b_delta = np.empty(batch_cap)
    b_members = np.empty(batch_cap, dtype=np.int64)
    gravity_norm = _norm(gravity)
    has_gravity = gravity_norm > 0.0
    sweep = sweep_start
    for pi in range(n_pairs):
        pair_penetration[pi] = 0.0
    for _substep in range(substeps):
        if has_gravity:
            for i in range(n_bodies):
                if inverse_mass[i] > 0.0:
                    positions[i, 0] += gravity[0]
                    positions[i, 1] += gravity[1]
                    positions[i, 2] += gravity[2]
        # muscles
        _all_rotations(quaternions, rotations)
        for i in range(n_bodies):
            for d in range(3):
                linear[i, d] = 0.0
                angular[i, d] = 0.0
        any_muscle = False
        for k in range(m_a.shape[0]):
            magnitude = activations[m_group[k]] * m_strength[k]
            if magnitude <= 0.0:
                continue
            a = m_a[k]
            b = m_b[k]
            _rotate(rotations[a], m_local_a[k], offset_a)
            _rotate(rotations[b], m_local_b[k], offset_b)
            for d in range(3):
                tmp[d] = (positions[b, d] + offset_b[d]) - (positions[a, d] + offset_a[d])
            length = _norm(tmp)
            if length <= 1e-9:
                continue
            # Active insufficiency: full pull down to insufficiency_start of rest, none below _end.
            ratio = length / max(m_rest[k], 1e-12)
            factor = (ratio - insufficiency_end) / (insufficiency_start - insufficiency_end)
            if factor < 0.0:
                factor = 0.0
            elif factor > 1.0:
                factor = 1.0
            any_muscle = True
            for d in range(3):
                tmp[d] = magnitude * factor * tmp[d] / length  # impulse on a toward b
            _cross(offset_a, tmp, tmp2)
            for d in range(3):
                linear[a, d] += tmp[d]
                angular[a, d] += tmp2[d]
            _cross(offset_b, tmp, tmp2)
            for d in range(3):
                linear[b, d] -= tmp[d]
                angular[b, d] -= tmp2[d]
        if any_muscle:
            _apply_all(positions, quaternions, linear, angular, inverse_mass, inverse_inertia, max_linear, max_angular)
        # warm start
        if warm_start > 0.0 and n_c > 0:
            for k in range(n_c):
                c_lagrange[k] *= warm_start
            _all_rotations(quaternions, rotations)
            for i in range(n_bodies):
                for d in range(3):
                    linear[i, d] = 0.0
                    angular[i, d] = 0.0
            any_carried = False
            for k in range(n_c):
                if abs(c_lagrange[k]) <= 1e-15:
                    continue
                a = c_a[k]
                b = c_b[k]
                _rotate(rotations[a], c_local_a[k], offset_a)
                _rotate(rotations[b], c_local_b[k], offset_b)
                for d in range(3):
                    tmp[d] = (positions[b, d] + offset_b[d]) - (positions[a, d] + offset_a[d])
                length = _norm(tmp)
                if length <= 1e-12:
                    continue
                any_carried = True
                for d in range(3):
                    tmp[d] = c_lagrange[k] * tmp[d] / length  # impulse = lambda * n
                _cross(offset_a, tmp, tmp2)
                for d in range(3):
                    linear[a, d] -= tmp[d]
                    angular[a, d] -= tmp2[d]
                _cross(offset_b, tmp, tmp2)
                for d in range(3):
                    linear[b, d] += tmp[d]
                    angular[b, d] += tmp2[d]
            if any_carried:
                _apply_all(positions, quaternions, linear, angular, inverse_mass, inverse_inertia, max_linear, max_angular)
        # Which limits are inside their trained range this substep; a pair whose limit is out
        # of range (or that has no limit) uses exact sampled contact instead.
        _all_rotations(quaternions, rotations)
        for pi in range(n_pairs):
            pair_contact_on[pi] = not limits_replace_contacts
        for li in range(n_limits):
            l_active[li] = _limit_in_range(li, positions, quaternions, rotations, l_a, l_b, l_has_range, l_neutral_t, l_neutral_r, l_range_t, l_range_r)
            if not l_active[li]:
                l_clearance[li] = np.nan
                if l_pair[li] >= 0:
                    pair_contact_on[l_pair[li]] = True
        if limits_replace_contacts:
            # pairs without any limit keep exact contact too
            for pi in range(n_pairs):
                covered = False
                for li in range(n_limits):
                    if l_pair[li] == pi:
                        covered = True
                        break
                if not covered:
                    pair_contact_on[pi] = True
        # screen contact samples once per substep (parallel over pairs with contact on)
        _screen_pairs(
            positions, rotations, field_values, field_offset, field_origin, field_voxel, field_shape, body_field, body_center,
            pair_body, pair_samples, pair_sample_count, pair_margin, pair_band, cand_idx, cand_count, travel, pair_contact_on,
        )
        if warm_start <= 0.0:
            for k in range(n_c):
                c_lagrange[k] = 0.0
        for k in range(p_body.shape[0]):
            for d in range(3):
                p_pos_lagrange[k, d] = 0.0
                p_rot_lagrange[k, d] = 0.0
        for li in range(n_limits):
            l_lagrange[li] = 0.0
        for _iteration in range(iterations):
            # pose constraints
            for k in range(p_body.shape[0]):
                body = p_body[k]
                if inverse_mass[body] <= 0.0:
                    continue
                for d in range(3):
                    tmp[d] = positions[body, d] - p_target_pos[k, d]
                distance = _norm(tmp)
                if distance > 1e-12:
                    for d in range(3):
                        tmp[d] /= distance
                    w = inverse_mass[body]
                    total = w + p_pos_compliance[k]
                    along = _dot(p_pos_lagrange[k], tmp)
                    delta = (-distance - p_pos_compliance[k] * along) / total
                    step = delta * w
                    limit = p_max_pos_step[k]
                    if abs(step) > limit:
                        step = limit if step > 0 else -limit
                        delta = step / w
                    for d in range(3):
                        p_pos_lagrange[k, d] += delta * tmp[d]
                        positions[body, d] += step * tmp[d]
                # rotation: relative = target * conj(current)
                tw, tx, ty, tz = p_target_quat[k, 0], p_target_quat[k, 1], p_target_quat[k, 2], p_target_quat[k, 3]
                qw, qx, qy, qz = quaternions[body, 0], -quaternions[body, 1], -quaternions[body, 2], -quaternions[body, 3]
                rw = tw * qw - tx * qx - ty * qy - tz * qz
                rx = tw * qx + tx * qw + ty * qz - tz * qy
                ry = tw * qy - tx * qz + ty * qw + tz * qx
                rz = tw * qz + tx * qy - ty * qx + tz * qw
                if rw < 0.0:
                    rx, ry, rz = -rx, -ry, -rz
                tmp[0] = 2.0 * rx
                tmp[1] = 2.0 * ry
                tmp[2] = 2.0 * rz
                angle = _norm(tmp)
                if angle < 1e-9:
                    continue
                for d in range(3):
                    tmp[d] /= angle
                w = inverse_inertia[body]
                total = w + p_rot_compliance[k]
                along = _dot(p_rot_lagrange[k], tmp)
                delta = (angle - p_rot_compliance[k] * along) / total
                step = delta * w
                if abs(step) > p_max_rot_step[k]:
                    step = p_max_rot_step[k] if step > 0 else -p_max_rot_step[k]
                    delta = step / w
                for d in range(3):
                    p_rot_lagrange[k, d] += delta * tmp[d]
                    tmp2[d] = step * tmp[d]
                # body.apply_rotation(step * axis): q += 0.5 * (0, v) * q, normalise
                w0, x0, y0, z0 = quaternions[body, 0], quaternions[body, 1], quaternions[body, 2], quaternions[body, 3]
                ax, ay, az = tmp2[0], tmp2[1], tmp2[2]
                quaternions[body, 0] += 0.5 * (-ax * x0 - ay * y0 - az * z0)
                quaternions[body, 1] += 0.5 * (ax * w0 + ay * z0 - az * y0)
                quaternions[body, 2] += 0.5 * (ay * w0 + az * x0 - ax * z0)
                quaternions[body, 3] += 0.5 * (az * w0 + ax * y0 - ay * x0)
                n = np.sqrt(quaternions[body, 0] ** 2 + quaternions[body, 1] ** 2 + quaternions[body, 2] ** 2 + quaternions[body, 3] ** 2)
                for d in range(4):
                    quaternions[body, d] /= n
            # distance constraint groups, alternating direction each sweep
            forward = sweep % 2 == 0
            for gi_raw in range(n_groups):
                gi = gi_raw if forward else n_groups - 1 - gi_raw
                start = group_offsets[gi]
                stop = group_offsets[gi + 1]
                if stop <= start:
                    continue
                # A group joins two bodies, but a member may list them in either order:
                # refresh both rotations once, then each member uses its own ends'.
                a0 = c_a[group_members[start]]
                b0 = c_b[group_members[start]]
                _quat_to_matrix(quaternions[a0], rotations[a0])
                _quat_to_matrix(quaternions[b0], rotations[b0])
                count = 0
                for m in range(start, stop):
                    k = group_members[m]
                    ka = c_a[k]
                    kb = c_b[k]
                    _rotate(rotations[ka], c_local_a[k], offset_a)
                    _rotate(rotations[kb], c_local_b[k], offset_b)
                    for d in range(3):
                        b_pa[count, d] = positions[ka, d] + offset_a[d]
                        b_pb[count, d] = positions[kb, d] + offset_b[d]
                        tmp[d] = b_pb[count, d] - b_pa[count, d]
                    length = _norm(tmp)
                    if length <= 1e-12:
                        continue
                    for d in range(3):
                        b_n[count, d] = tmp[d] / length
                    b_ia[count] = ka
                    b_ib[count] = kb
                    b_v[count] = length - c_target[k]
                    b_c[count] = c_compliance[k]
                    b_l[count] = c_lagrange[k]
                    mode = c_mode[k]
                    b_lo[count] = 0.0 if mode == 2 else -np.inf
                    b_up[count] = 0.0 if mode == 1 else np.inf
                    b_members[count] = k
                    count += 1
                if count == 0:
                    continue
                _project_batch(
                    positions, quaternions, inverse_mass, inverse_inertia, max_linear, max_angular, count,
                    b_ia, b_ib, b_pa, b_pb, b_n, b_v, b_c, b_l, b_lo, b_up, b_delta, counts, linear, angular,
                )
                for m in range(count):
                    c_lagrange[b_members[m]] += b_delta[m]
            # learned limits, then sampled contacts (both alternate direction)
            for li_raw in range(n_limits):
                li = li_raw if forward else n_limits - 1 - li_raw
                if not l_active[li]:
                    continue
                _project_limit(
                    li, positions, quaternions, inverse_mass, inverse_inertia, max_linear, max_angular, rotations,
                    l_a, l_b, l_w0, l_b0, l_w1, l_b1, l_w2, l_b2, l_in_mean, l_in_std, l_out_mean, l_out_std,
                    l_margin_mm, l_units_per_mm, l_lagrange, l_clearance,
                )
            if True:
                for pi_raw in range(n_pairs):
                    pi = pi_raw if forward else n_pairs - 1 - pi_raw
                    if not pair_contact_on[pi]:
                        continue
                    body_a = pair_body[pi, 0]
                    body_b = pair_body[pi, 1]
                    _quat_to_matrix(quaternions[body_a], rotations[body_a])
                    _quat_to_matrix(quaternions[body_b], rotations[body_b])
                    count = 0
                    pair_penetration[pi] = 0.0  # as CollisionPair.contacts: the depth seen in this call
                    for side in range(2):
                        sb = pair_body[pi, side]
                        fb = pair_body[pi, 1 - side]
                        fi = body_field[fb]
                        n_cand = cand_count[pi, side]
                        if n_cand == 0:
                            continue
                        max_c = pair_max_contacts[pi]
                        # deepest few penetrating candidates (insertion into a small sorted list)
                        best_idx = np.empty(max_c, dtype=np.int64)
                        best_dist = np.empty(max_c)
                        n_best = 0
                        for ci in range(n_cand):
                            s = cand_idx[pi, side, ci]
                            _rotate(rotations[sb], pair_samples[pi, side, s], tmp)
                            for d in range(3):
                                tmp[d] = tmp[d] + positions[sb, d] - positions[fb, d]
                            _rotate_t(rotations[fb], tmp, tmp2)
                            dist = _field_sample(
                                field_values, field_offset[fi], field_origin[fi], field_voxel[fi], field_shape[fi],
                                tmp2[0] + body_center[fb, 0], tmp2[1] + body_center[fb, 1], tmp2[2] + body_center[fb, 2],
                            )
                            if dist >= pair_margin[pi]:
                                continue
                            if n_best < max_c:
                                pos = n_best
                                n_best += 1
                            elif dist < best_dist[max_c - 1]:
                                pos = max_c - 1
                            else:
                                continue
                            while pos > 0 and best_dist[pos - 1] > dist:
                                best_dist[pos] = best_dist[pos - 1]
                                best_idx[pos] = best_idx[pos - 1]
                                pos -= 1
                            best_dist[pos] = dist
                            best_idx[pos] = s
                        for bi in range(n_best):
                            s = best_idx[bi]
                            _rotate(rotations[sb], pair_samples[pi, side, s], tmp)
                            for d in range(3):
                                b_pa[count, d] = tmp[d] + positions[sb, d]
                                b_pb[count, d] = b_pa[count, d]
                                tmp[d] = b_pa[count, d] - positions[fb, d]
                            _rotate_t(rotations[fb], tmp, tmp2)
                            _field_gradient(
                                field_values, field_offset[fi], field_origin[fi], field_voxel[fi], field_shape[fi],
                                tmp2[0] + body_center[fb, 0], tmp2[1] + body_center[fb, 1], tmp2[2] + body_center[fb, 2], tmp,
                            )
                            _rotate(rotations[fb], tmp, tmp2)  # gradient to world
                            for d in range(3):
                                b_n[count, d] = tmp2[d]
                            b_ia[count] = sb
                            b_ib[count] = fb
                            b_v[count] = pair_margin[pi] - best_dist[bi]
                            if b_v[count] > pair_penetration[pi]:
                                pair_penetration[pi] = b_v[count]
                            b_c[count] = 0.0
                            b_l[count] = 0.0
                            b_lo[count] = -np.inf
                            b_up[count] = np.inf
                            count += 1
                    if count == 0:
                        continue
                    _project_batch(
                        positions, quaternions, inverse_mass, inverse_inertia, max_linear, max_angular, count,
                        b_ia, b_ib, b_pa, b_pb, b_n, b_v, b_c, b_l, b_lo, b_up, b_delta, counts, linear, angular,
                    )
            sweep += 1
    return sweep


@njit(cache=True)
def _limit_in_range(li, positions, quaternions, rotations, l_a, l_b, l_has_range, l_neutral_t, l_neutral_r, l_range_t, l_range_r):
    """joint_limits.JointLimit.in_range: is B's pose relative to A inside the trained range (with 5% slack)?"""
    if not l_has_range[li]:
        return True
    a = l_a[li]
    b = l_b[li]
    _quat_to_matrix(quaternions[a], rotations[a])
    _quat_to_matrix(quaternions[b], rotations[b])
    ra = rotations[a]
    rb = rotations[b]
    delta = np.empty(3)
    for d in range(3):
        delta[d] = positions[b, d] - positions[a, d]
    t_rel = np.empty(3)
    _rotate_t(ra, delta, t_rel)
    for d in range(3):
        if abs(t_rel[d] - l_neutral_t[li, d]) > l_range_t[li, d] * 1.05:
            return False
    # r_delta = (Ra^T Rb) Rn^T
    r_rel = np.empty((3, 3))
    for i in range(3):
        for j in range(3):
            v = 0.0
            for k in range(3):
                v += ra[k, i] * rb[k, j]
            r_rel[i, j] = v
    r_delta = np.empty((3, 3))
    for i in range(3):
        for j in range(3):
            v = 0.0
            for k in range(3):
                v += r_rel[i, k] * l_neutral_r[li, j, k]
            r_delta[i, j] = v
    trace = r_delta[0, 0] + r_delta[1, 1] + r_delta[2, 2]
    c = (trace - 1.0) / 2.0
    if c > 1.0:
        c = 1.0
    elif c < -1.0:
        c = -1.0
    angle = np.arccos(c)
    ax = r_delta[2, 1] - r_delta[1, 2]
    ay = r_delta[0, 2] - r_delta[2, 0]
    az = r_delta[1, 0] - r_delta[0, 1]
    n = np.sqrt(ax * ax + ay * ay + az * az)
    if n < 1e-12:
        return True
    for d, comp in enumerate((ax, ay, az)):
        if abs(angle * comp / n) > l_range_r[li, d] * 1.05:
            return False
    return True


@njit(cache=True)
def _project_limit(
    li, positions, quaternions, inverse_mass, inverse_inertia, max_linear, max_angular, rotations,
    l_a, l_b, l_w0, l_b0, l_w1, l_b1, l_w2, l_b2, l_in_mean, l_in_std, l_out_mean, l_out_std,
    l_margin_mm, l_units_per_mm, l_lagrange, l_clearance,
):
    """joint_limits.JointLimit.project for limit `li` (tanh MLP with two hidden layers)."""
    a = l_a[li]
    b = l_b[li]
    _quat_to_matrix(quaternions[a], rotations[a])
    _quat_to_matrix(quaternions[b], rotations[b])
    ra = rotations[a]
    rb = rotations[b]
    delta = np.empty(3)
    for d in range(3):
        delta[d] = positions[b, d] - positions[a, d]
    t_rel = np.empty(3)
    _rotate_t(ra, delta, t_rel)
    # R_rel = Ra^T Rb; first two columns
    feat = np.empty(9)
    for d in range(3):
        feat[d] = t_rel[d] / l_units_per_mm
    for col in range(2):
        for i in range(3):
            v = 0.0
            for j in range(3):
                v += ra[j, i] * rb[j, col]
            feat[3 + 3 * col + i] = v
    h1 = l_w0.shape[2]
    h2 = l_w1.shape[2]
    x = np.empty(9)
    for i in range(9):
        x[i] = (feat[i] - l_in_mean[li, i]) / l_in_std[li, i]
    z1 = np.empty(h1)
    a1 = np.empty(h1)
    for j in range(h1):
        v = l_b0[li, j]
        for i in range(9):
            v += x[i] * l_w0[li, i, j]
        z1[j] = v
        a1[j] = np.tanh(v)
    z2 = np.empty(h2)
    a2 = np.empty(h2)
    for j in range(h2):
        v = l_b1[li, j]
        for i in range(h1):
            v += a1[i] * l_w1[li, i, j]
        z2[j] = v
        a2[j] = np.tanh(v)
    out = l_b2[li, 0]
    for i in range(h2):
        out += a2[i] * l_w2[li, i, 0]
    clearance = out * l_out_std[li] + l_out_mean[li]
    l_clearance[li] = clearance
    # back-propagate d clearance / d x
    g2 = np.empty(h2)
    for i in range(h2):
        g2[i] = l_w2[li, i, 0] * l_out_std[li] * (1.0 - a2[i] * a2[i])
    g1 = np.empty(h1)
    for i in range(h1):
        v = 0.0
        for j in range(h2):
            v += g2[j] * l_w1[li, i, j]
        g1[i] = v * (1.0 - a1[i] * a1[i])
    grad = np.empty(9)
    for i in range(9):
        v = 0.0
        for j in range(h1):
            v += g1[j] * l_w0[li, i, j]
        grad[i] = v / l_in_std[li, i]
    # generalized gradient (solver units)
    g_t = np.empty(3)
    g_r1 = np.empty(3)
    g_r2 = np.empty(3)
    for d in range(3):
        g_t[d] = grad[d]
        g_r1[d] = grad[3 + d] * l_units_per_mm
        g_r2[d] = grad[6 + d] * l_units_per_mm
    world_t = np.empty(3)
    world_r1 = np.empty(3)
    world_r2 = np.empty(3)
    _rotate(ra, g_t, world_t)
    _rotate(ra, g_r1, world_r1)
    _rotate(ra, g_r2, world_r2)
    b1 = np.empty(3)
    b2 = np.empty(3)
    for d in range(3):
        b1[d] = rb[d, 0]
        b2[d] = rb[d, 1]
    rot_terms = np.empty(3)
    tmp = np.empty(3)
    _cross(b1, world_r1, rot_terms)
    _cross(b2, world_r2, tmp)
    for d in range(3):
        rot_terms[d] += tmp[d]
    g_pb = world_t
    g_pa = np.empty(3)
    g_tb = rot_terms
    g_ta = np.empty(3)
    _cross(delta, world_t, tmp)
    for d in range(3):
        g_pa[d] = -world_t[d]
        g_ta[d] = -tmp[d] - rot_terms[d]
    violation = (clearance - l_margin_mm[li]) * l_units_per_mm
    w = inverse_mass[a] * _dot(g_pa, g_pa) + inverse_inertia[a] * _dot(g_ta, g_ta) + inverse_mass[b] * _dot(g_pb, g_pb) + inverse_inertia[b] * _dot(g_tb, g_tb)
    if w <= 0.0:
        return
    dl = -violation / w
    new_l = l_lagrange[li] + dl
    if new_l < 0.0:
        new_l = 0.0
    dl = new_l - l_lagrange[li]
    if dl == 0.0:
        return
    l_lagrange[li] = new_l
    lin = np.empty(3)
    ang = np.empty(3)
    for d in range(3):
        lin[d] = dl * g_pa[d]
        ang[d] = dl * g_ta[d]
    if inverse_mass[a] > 0.0:
        _apply_body(a, positions, quaternions, lin, ang, inverse_mass, inverse_inertia, max_linear, max_angular, 1.0)
    for d in range(3):
        lin[d] = dl * g_pb[d]
        ang[d] = dl * g_tb[d]
    if inverse_mass[b] > 0.0:
        _apply_body(b, positions, quaternions, lin, ang, inverse_mass, inverse_inertia, max_linear, max_angular, 1.0)


# ---------------------------------------------------------------------------
# Python wrapper


class FastSolver:
    """Compiled `solve()` for an existing ChainSolver; results are written back into it.

    `limits` is an optional list of `joint_limits.JointLimit` (all networks must share
    one architecture with two hidden layers). With `replace_contacts` the sampled
    contacts are skipped and only the learned limits keep bones apart.
    """

    def __init__(self, solver, limits=(), replace_contacts=False):
        self.solver = solver
        self.limits = list(limits)
        self.replace_contacts = bool(replace_contacts)
        self._pack()

    # -- packing -------------------------------------------------------------

    def _pack(self):
        s = self.solver
        n = len(s.bodies)
        self.inverse_mass = np.asarray(s.inverse_mass, dtype=np.float64).copy()
        self.inverse_inertia = np.asarray(s.inverse_inertia, dtype=np.float64).copy()
        self.max_linear = float(getattr(s, "max_linear_step", s.MAX_LINEAR_STEP))
        self.max_angular = float(s.MAX_ANGULAR_STEP)
        # constraint groups, in the solver's order (joints last)
        members = [np.asarray(g, dtype=np.int64) for g in s.c_groups]
        self.group_offsets = np.zeros(len(members) + 1, dtype=np.int64)
        for i, g in enumerate(members):
            self.group_offsets[i + 1] = self.group_offsets[i] + len(g)
        self.group_members = np.concatenate(members) if members else np.zeros(0, dtype=np.int64)
        self.c_a = np.asarray(s.c_a, dtype=np.int64)
        self.c_b = np.asarray(s.c_b, dtype=np.int64)
        self.c_local_a = np.ascontiguousarray(s.c_local_a, dtype=np.float64)
        self.c_local_b = np.ascontiguousarray(s.c_local_b, dtype=np.float64)
        self.c_target = np.asarray(s.c_target, dtype=np.float64)
        self.c_compliance = np.asarray(s.c_compliance, dtype=np.float64)
        self.c_mode = np.asarray(s.c_mode, dtype=np.int64)
        self.m_a = np.asarray(s.m_a, dtype=np.int64)
        self.m_b = np.asarray(s.m_b, dtype=np.int64)
        self.m_local_a = np.ascontiguousarray(s.m_local_a, dtype=np.float64).reshape(-1, 3)
        self.m_local_b = np.ascontiguousarray(s.m_local_b, dtype=np.float64).reshape(-1, 3)
        self.m_group = np.asarray(s.m_group, dtype=np.int64)
        self.m_strength = np.asarray(s.m_strength, dtype=np.float64)
        if hasattr(s, "m_rest"):
            self.m_rest = np.asarray(s.m_rest, dtype=np.float64).reshape(-1)
        else:  # older solver: no insufficiency, rest = +inf keeps the factor at 1
            self.m_rest = np.full(len(self.m_a), np.inf)
        muscle_type = type(s.muscles[0]) if s.muscles else None
        self.insufficiency_start = float(getattr(muscle_type, "INSUFFICIENCY_START", 0.8))
        self.insufficiency_end = float(getattr(muscle_type, "INSUFFICIENCY_END", 0.6))
        # fields: one per body that any pair references
        field_objects = {}
        for pair in s.collision_pairs:
            field_objects.setdefault(pair.body_a.index, pair.field_a)
            field_objects.setdefault(pair.body_b.index, pair.field_b)
        values, offsets, origins, voxels, shapes, centers = [], [], [], [], [], np.zeros((n, 3))
        self.body_field = np.full(n, -1, dtype=np.int64)
        total = 0
        for body_index, centered in field_objects.items():
            field = getattr(centered, "field", centered)
            center = getattr(centered, "center", np.zeros(3))
            flat = np.asarray(field.values, dtype=np.float64).ravel()
            values.append(flat)
            offsets.append(total)
            total += flat.size
            origins.append(np.asarray(field.origin, dtype=np.float64))
            voxels.append(float(field.voxel))
            shapes.append(np.asarray(field.shape, dtype=np.int64))
            centers[body_index] = center
            self.body_field[body_index] = len(offsets) - 1
        self.field_values = np.concatenate(values) if values else np.zeros(1)
        self.field_offset = np.asarray(offsets, dtype=np.int64).reshape(-1)
        self.field_origin = np.asarray(origins, dtype=np.float64).reshape(-1, 3)
        self.field_voxel = np.asarray(voxels, dtype=np.float64).reshape(-1)
        self.field_shape = np.asarray(shapes, dtype=np.int64).reshape(-1, 3)
        self.body_center = centers
        # pairs
        pairs = s.collision_pairs
        n_pairs = len(pairs)
        max_s = max((max(len(p.samples_a), len(p.samples_b)) for p in pairs), default=1)
        self.pair_body = np.zeros((n_pairs, 2), dtype=np.int64)
        self.pair_samples = np.zeros((n_pairs, 2, max_s, 3))
        self.pair_sample_count = np.zeros((n_pairs, 2), dtype=np.int64)
        self.pair_margin = np.zeros(n_pairs)
        self.pair_band = np.zeros(n_pairs)
        self.pair_max_contacts = np.ones(n_pairs, dtype=np.int64)
        for i, p in enumerate(pairs):
            self.pair_body[i] = (p.body_a.index, p.body_b.index)
            self.pair_samples[i, 0, : len(p.samples_a)] = p.samples_a
            self.pair_samples[i, 1, : len(p.samples_b)] = p.samples_b
            self.pair_sample_count[i] = (len(p.samples_a), len(p.samples_b))
            self.pair_margin[i] = p.margin
            self.pair_band[i] = p.band
            self.pair_max_contacts[i] = p.max_contacts
        self.cand_idx = np.zeros((n_pairs, 2, max_s), dtype=np.int64)
        self.cand_count = np.zeros((n_pairs, 2), dtype=np.int64)
        self.pair_penetration = np.zeros(n_pairs)
        # learned limits
        limits = self.limits
        if limits:
            hidden = limits[0].network.hidden_sizes
            if len(hidden) != 2 or any(l.network.hidden_sizes != hidden for l in limits):
                raise ValueError("FastSolver needs every limit network to have the same two hidden layers")
            self.l_a = np.array([l.index_a for l in limits], dtype=np.int64)
            self.l_b = np.array([l.index_b for l in limits], dtype=np.int64)
            self.l_w0 = np.stack([l.network.weights[0] for l in limits])
            self.l_b0 = np.stack([l.network.biases[0] for l in limits])
            self.l_w1 = np.stack([l.network.weights[1] for l in limits])
            self.l_b1 = np.stack([l.network.biases[1] for l in limits])
            self.l_w2 = np.stack([l.network.weights[2] for l in limits])
            self.l_b2 = np.stack([l.network.biases[2] for l in limits])
            self.l_in_mean = np.stack([l.network.in_mean for l in limits])
            self.l_in_std = np.stack([l.network.in_std for l in limits])
            self.l_out_mean = np.array([l.network.out_mean for l in limits])
            self.l_out_std = np.array([l.network.out_std for l in limits])
            self.l_margin_mm = np.array([l.margin_mm for l in limits])
            self.l_units_per_mm = float(limits[0].units_per_mm)
            pair_of = {(p.body_a.index, p.body_b.index): i for i, p in enumerate(s.collision_pairs)}
            pair_of.update({(p.body_b.index, p.body_a.index): i for i, p in enumerate(s.collision_pairs)})
            self.l_pair = np.array([pair_of.get((l.index_a, l.index_b), -1) for l in limits], dtype=np.int64)
            self.l_has_range = np.array([l.trained_range is not None for l in limits])
            self.l_neutral_t = np.array([l.trained_range[0] if l.trained_range is not None else np.zeros(3) for l in limits]).reshape(-1, 3)
            self.l_neutral_r = np.array([l.trained_range[1] if l.trained_range is not None else np.eye(3) for l in limits]).reshape(-1, 3, 3)
            self.l_range_t = np.array([l.trained_range[2] * l.units_per_mm if l.trained_range is not None else np.full(3, np.inf) for l in limits]).reshape(-1, 3)
            self.l_range_r = np.array([np.radians(l.trained_range[3]) if l.trained_range is not None else np.full(3, np.inf) for l in limits]).reshape(-1, 3)
        else:
            self.l_a = np.zeros(0, dtype=np.int64)
            self.l_b = np.zeros(0, dtype=np.int64)
            self.l_w0 = np.zeros((0, 9, 1))
            self.l_b0 = np.zeros((0, 1))
            self.l_w1 = np.zeros((0, 1, 1))
            self.l_b1 = np.zeros((0, 1))
            self.l_w2 = np.zeros((0, 1, 2))
            self.l_b2 = np.zeros((0, 2))
            self.l_in_mean = np.zeros((0, 9))
            self.l_in_std = np.ones((0, 9))
            self.l_out_mean = np.zeros(0)
            self.l_out_std = np.ones(0)
            self.l_margin_mm = np.zeros(0)
            self.l_units_per_mm = 1.0
            self.l_pair = np.zeros(0, dtype=np.int64)
            self.l_has_range = np.zeros(0, dtype=bool)
            self.l_neutral_t = np.zeros((0, 3))
            self.l_neutral_r = np.zeros((0, 3, 3))
            self.l_range_t = np.zeros((0, 3))
            self.l_range_r = np.zeros((0, 3))
        self.l_lagrange = np.zeros(len(limits))
        self.l_clearance = np.full(len(limits), np.nan)
        self.l_active = np.ones(len(limits), dtype=bool)
        self.pair_contact_on = np.ones(len(s.collision_pairs), dtype=bool)
        self.limits_out_of_range = 0

    def _pose_arrays(self):
        s = self.solver
        poses = s.pose_constraints
        k = len(poses)
        body = np.array([p.body.index for p in poses], dtype=np.int64)
        target_pos = np.array([p.target_position for p in poses], dtype=np.float64).reshape(k, 3)
        target_quat = np.array([p.target_quaternion for p in poses], dtype=np.float64).reshape(k, 4)
        pos_c = np.array([p.position_compliance for p in poses], dtype=np.float64)
        rot_c = np.array([p.rotation_compliance for p in poses], dtype=np.float64)
        default_step = type(poses[0]).DEFAULT_POSITION_STEP * getattr(s, "length_scale", 1.0) if poses else 0.0
        max_pos = np.array([default_step if p.max_position_step is None else p.max_position_step for p in poses], dtype=np.float64)
        max_rot = np.array([p.max_rotation_step for p in poses], dtype=np.float64)
        return body, target_pos, target_quat, pos_c, rot_c, max_pos, max_rot

    # -- solving -------------------------------------------------------------

    def solve(self):
        s = self.solver
        if hasattr(s, "_scale_defaults"):
            s._scale_defaults()
        positions = np.array([b.position for b in s.bodies], dtype=np.float64)
        quaternions = np.array([b.quaternion for b in s.bodies], dtype=np.float64)
        p_body, p_pos, p_quat, p_pos_c, p_rot_c, p_max_pos, p_max_rot = self._pose_arrays()
        p_pos_l = np.zeros((len(p_body), 3))
        p_rot_l = np.zeros((len(p_body), 3))
        travel = float(p_max_pos.max()) * s.iterations if len(p_body) else 0.0
        travel += float(np.linalg.norm(s.gravity))
        c_lagrange = np.asarray(s.c_lagrange, dtype=np.float64)
        sweep = _solve(
            positions, quaternions, self.inverse_mass, self.inverse_inertia, self.max_linear, self.max_angular,
            np.asarray(s.gravity, dtype=np.float64), int(s.substeps), int(s.iterations), float(s.warm_start), int(s._sweep),
            self.c_a, self.c_b, self.c_local_a, self.c_local_b, self.c_target, self.c_compliance, self.c_mode, c_lagrange,
            self.group_offsets, self.group_members,
            self.m_a, self.m_b, self.m_local_a, self.m_local_b, self.m_group, self.m_strength, self.m_rest, self.insufficiency_start, self.insufficiency_end, np.asarray(s.activations, dtype=np.float64),
            p_body, p_pos, p_quat, p_pos_c, p_rot_c, p_max_pos, p_max_rot, p_pos_l, p_rot_l,
            self.field_values, self.field_offset, self.field_origin, self.field_voxel, self.field_shape, self.body_field, self.body_center,
            self.pair_body, self.pair_samples, self.pair_sample_count, self.pair_margin, self.pair_band, self.pair_max_contacts,
            self.cand_idx, self.cand_count, self.pair_penetration, travel,
            self.l_a, self.l_b, self.l_w0, self.l_b0, self.l_w1, self.l_b1, self.l_w2, self.l_b2,
            self.l_in_mean, self.l_in_std, self.l_out_mean, self.l_out_std, self.l_margin_mm, self.l_units_per_mm,
            self.l_lagrange, self.l_clearance, self.replace_contacts,
            self.l_pair, self.l_has_range, self.l_neutral_t, self.l_neutral_r, self.l_range_t, self.l_range_r,
            self.l_active, self.pair_contact_on,
        )
        self.limits_out_of_range = int((~self.l_active).sum())
        s.limits_out_of_range = self.limits_out_of_range
        # write back into the reference solver's objects
        s._sweep = int(sweep)
        s.c_lagrange[:] = c_lagrange
        for body, position, quaternion in zip(s.bodies, positions, quaternions):
            if body.fixed:
                continue
            body.position[:] = position
            body.quaternion[:] = quaternion
        for constraint, lagrange in zip(s.distance_constraints, c_lagrange):
            constraint.lagrange = float(lagrange)
        for pair, depth in zip(s.collision_pairs, self.pair_penetration):
            pair.last_penetration = float(depth)
        for pose, pl, rl in zip(s.pose_constraints, p_pos_l, p_rot_l):
            pose.position_lagrange[:] = pl
            pose.rotation_lagrange[:] = rl
        for limit, lagrange, clearance in zip(self.limits, self.l_lagrange, self.l_clearance):
            limit.lagrange = float(lagrange)
            limit.last_clearance_mm = float(clearance)
        return {body.name: body.matrix() for body in s.bodies}


# ---------------------------------------------------------------------------
# Eager, serialised compilation


def _warm_up():
    """Compile every kernel now, one process at a time.

    Numba's on-disk cache is not safe against two processes compiling the same
    function at once (Blender restarting the worker while the previous one is still
    compiling does exactly that), and a half-written cache loads as machine code
    with the wrong layout. Holding an exclusive lock in the cache directory while
    the kernels compile or load makes the writers take turns; the lock is released
    as soon as `_solve` is ready. The warm-up problem is two boxes with one
    ligament, one muscle, one pose pull, one contact pair and one learned limit, so
    every code path is compiled with the argument types the real solver uses.
    """
    lock_path = os.path.join(_CACHE_DIR or os.path.dirname(os.path.abspath(__file__)), "compile.lock")
    try:
        lock = open(lock_path, "w")
    except OSError:
        lock = None
    if lock is not None:
        fcntl.flock(lock, fcntl.LOCK_EX)
    try:
        _warm_up_problem()
    finally:
        if lock is not None:
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()


def _warm_up_problem():
    from . import chain_solver as cs  # bpy-free
    from . import distance_field as df
    from . import joint_limits as jl

    half = np.array([0.01, 0.01, 0.01])
    origin, voxel, shape = df.grid_spec(-half, half, 0.002, 0.006)
    points = df.grid_points(origin, voxel, shape)
    exact = df.box_sdf(points, half).reshape(shape)
    field = df.DistanceField(origin, voxel, df.sign_distances(np.abs(exact), exact, voxel))
    samples = np.array([[0.01, 0, 0], [-0.01, 0, 0], [0, 0.01, 0], [0, -0.01, 0], [0, 0, 0.01], [0, 0, -0.01]])
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    base = cs.Body("base", [0, 0, 0], identity, fixed=True)
    top = cs.Body("top", [0, 0, 0.021], identity, mass=1.0, radius=0.012)
    constraints = [
        cs.DistanceConstraint(base, [0, 0, 0.01], top, [0, 0, -0.01], 0.001, compliance=0.1, unilateral=True, slack=0.1),
        cs.DistanceConstraint(base, [0, 0, 0.01], top, [0, 0, -0.01], 0.001, mode="compression"),
    ]
    pairs = [cs.CollisionPair(base, samples, field, top, samples, field, margin=0.0)]
    muscles = [cs.MuscleElement(base, [0.012, 0, 0], top, [0.012, 0, 0], group=0, strength=1e-4)]
    pull = cs.PoseConstraint(top, [0.001, 0, 0.021], identity)
    solver = cs.ChainSolver([base, top], constraints, pairs, [pull], iterations=1, substeps=1, muscles=muscles, group_count=1)
    solver.activations[0] = 0.5
    network = jl.random_network(hidden=(4, 4), seed=0)
    limit = jl.JointLimit(0, 1, network, units_per_mm=0.001, margin_mm=0.0)
    FastSolver(solver, limits=[limit], replace_contacts=False).solve()
    FastSolver(solver, limits=[limit], replace_contacts=True).solve()


_warm_up()

