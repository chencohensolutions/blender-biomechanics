"""Keep muscle strings on the body (bpy-free).

`ct_rig.wrap_specs` routes a string around a bone it would pass through. This module
handles the other failure: a long string that cuts straight through the air from
origin to insertion (a toe flexor drawn as a chord from the back of the shin to the
toes, missing the ankle). Tendons and muscle bellies follow the skeleton, so every
string sample must stay within `hug_mm` of some bone surface. Where a segment drifts
further, a via point is dropped onto the nearest bone, lifted by `clearance_mm`, and
the two halves are checked again, until the whole string hugs the body or the via
budget is spent. Via points ride on the bone they hug, like the wrap points.

Inputs are the same `bones` dictionary ct_rig builds for wrapping
({name: {"points", "field", "matrix", "matrix_inverse"}}) and the string specs
({"kind", "muscle", "points": [(bone, world point), ...]}).
"""

import numpy as np

HUG_MM = 14.0  # a string sample farther than this from every bone is off the body
CLEARANCE_MM = 5.0  # via points sit this far outside the bone they hug
MIN_SEGMENT_MM = 25.0  # shorter segments are left alone
SAMPLES_PER_MM = 0.25  # one sample every 4 mm along a segment
MAX_VIAS = 10
END_SKIP_MM = 8.0  # samples this close to an end are judged against the end's own bone leniently


def _transform(matrix, points):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return points @ np.asarray(matrix)[:3, :3].T + np.asarray(matrix)[:3, 3]


def _nearest(bones, samples, boxes, pad):
    """Straightforward version of nearest_bone (kept simple; the sample counts are small)."""
    order = list(bones)
    best = np.full(len(samples), np.inf)
    which = np.full(len(samples), -1, dtype=np.int64)
    for index, name in enumerate(order):
        low, high = boxes[name]
        inside = np.all((samples >= low - pad) & (samples <= high + pad), axis=1)
        if not inside.any():
            continue
        bone = bones[name]
        distances = bone["field"].sample(_transform(bone["matrix_inverse"], samples[inside]))
        rows = np.flatnonzero(inside)
        better = distances < best[rows]
        best[rows[better]] = distances[better]
        which[rows[better]] = index
    return best, which, order


def snap_outward(bone, world_point, clearance, steps=4):
    """Move a world point onto the bone surface plus `clearance` along the field gradient."""
    point = np.asarray(world_point, dtype=np.float64).copy()
    for _ in range(steps):
        local = _transform(bone["matrix_inverse"], point[None])
        distance, gradient = bone["field"].sample_with_gradient(local)
        world_gradient = gradient[0] @ np.asarray(bone["matrix"])[:3, :3].T
        norm = np.linalg.norm(world_gradient)
        if norm < 1e-9:
            break
        point = point + world_gradient / norm * (clearance - distance[0])
    return point


def hug_specs(specs, bones, units, hug_mm=HUG_MM, clearance_mm=CLEARANCE_MM, skip_muscles=(), report=None):
    """Insert via points wherever a muscle string leaves the body. Mutates specs; returns count changed.

    `units` is millimetres per Blender unit (ct_rig._units). Only "muscle" specs are touched, and
    none whose muscle is in `skip_muscles`: muscles with a scanned CT mesh already got their
    path from that mesh, and abdominal-wall muscles legitimately cross soft tissue far from
    bone, so only atlas-derived strings (tendons and bellies without a mesh) are pulled in.
    """
    hug = hug_mm / units
    clearance = clearance_mm / units
    min_segment = MIN_SEGMENT_MM / units
    end_skip = END_SKIP_MM / units
    boxes = {name: (bone["points"].min(axis=0), bone["points"].max(axis=0)) for name, bone in bones.items()}
    skip = set(skip_muscles)
    changed = 0
    for spec in specs:
        if spec.get("kind") != "muscle" or spec.get("muscle") in skip:
            continue
        points = list(spec["points"])
        added = 0
        segment = 0
        while segment < len(points) - 1 and added < MAX_VIAS:
            (bone_a, a), (bone_b, b) = points[segment], points[segment + 1]
            a = np.asarray(a, dtype=np.float64)
            b = np.asarray(b, dtype=np.float64)
            length = float(np.linalg.norm(b - a))
            if length < min_segment:
                segment += 1
                continue
            count = max(3, int(length * units * SAMPLES_PER_MM))
            t = np.linspace(0.0, 1.0, count + 2)[1:-1]
            samples = a[None] + t[:, None] * (b - a)[None]
            distance, which, order = _nearest(bones, samples, boxes, hug * 2.0)
            # Near the ends the string legitimately leaves its own bone's surface.
            distance[(t * length < end_skip) | ((1.0 - t) * length < end_skip)] = 0.0
            worst = int(np.argmax(distance))
            if distance[worst] <= hug:
                segment += 1
                continue
            # Pull the farthest sample onto the nearest bone (looking a little wider for one).
            far_distance, far_which, _order = _nearest(bones, samples[worst][None], boxes, hug * 6.0)
            if far_which[0] < 0:
                segment += 1  # nothing nearby at all (a string spanning empty space); leave it
                continue
            name = order[far_which[0]]
            via = snap_outward(bones[name], samples[worst], clearance)
            points.insert(segment + 1, (name, via))
            added += 1
        if added:
            spec["points"] = points
            spec["hugged"] = added
            changed += 1
    if report is not None:
        report(f"pulled {changed} muscle strings onto the body")
    return changed
