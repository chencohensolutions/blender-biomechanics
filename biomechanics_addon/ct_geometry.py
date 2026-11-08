"""Geometry for the CT rig, computed from meshes and distance fields (bpy-free).

Everything here takes NumPy arrays in Blender units (the CT scene: meters, shown as
millimeters) plus `DistanceField` objects and their object matrices, so it can be
tested without Blender and rerun headless:

- `contact_graph`: bone pairs whose surfaces come within a threshold.
- `cluster_points`: connected clusters of points (grid-linked, no SciPy).
- `muscle_contacts` / `muscle_string_plan`: attachment patches where a muscle mesh
  touches bone, and strings between them routed through via points inside the
  muscle.
- `disc_pattern`: nucleus, strut, rim, and fiber attachment points of one disc,
  from where the disc mesh meets each endplate.
- `DiscDeformer`: per-vertex blend of the two vertebra transforms with a bulge
  where the disc is squeezed.
"""

import numpy as np

RING_POINTS = 6


def transform_points(matrix, points):
    matrix = np.asarray(matrix, dtype=np.float64)
    return np.asarray(points, dtype=np.float64) @ matrix[:3, :3].T + matrix[:3, 3]


def field_distance(field, matrix_inverse, world_points):
    """Signed distance of world points to a bone whose field lives in its local frame."""
    return field.sample(transform_points(matrix_inverse, world_points))


def field_distance_gradient(field, matrix, matrix_inverse, world_points):
    """(distances, world unit gradients) of world points against a bone's field."""
    distances, gradients = field.sample_with_gradient(transform_points(matrix_inverse, world_points))
    rotation = np.asarray(matrix, dtype=np.float64)[:3, :3]
    gradients = gradients @ rotation.T
    norms = np.linalg.norm(gradients, axis=1, keepdims=True)
    return distances, np.where(norms > 1e-12, gradients / np.maximum(norms, 1e-12), 0.0)


def snap_to_surface(field, matrix, matrix_inverse, world_points, offset=0.0, steps=3):
    """Move points along the field gradient onto the surface (plus `offset` outward)."""
    points = np.array(world_points, dtype=np.float64).reshape(-1, 3)
    for _step in range(steps):
        distances, gradients = field_distance_gradient(field, matrix, matrix_inverse, points)
        points = points - (distances - offset)[:, None] * gradients
    return points


def subsample(points, count, seed=0):
    points = np.asarray(points)
    if len(points) <= count:
        return points
    return points[np.random.default_rng(seed).choice(len(points), count, replace=False)]


def bounds_overlap(bounds_a, bounds_b, padding):
    (low_a, high_a), (low_b, high_b) = bounds_a, bounds_b
    return bool(np.all(low_a - padding <= high_b) and np.all(low_b - padding <= high_a))


def contact_graph(bones, threshold, sample_count=4000, exclude=None):
    """Pairs of bones whose surfaces come within `threshold` (Blender units).

    bones: {name: {"points": (N, 3) world surface points, "field": DistanceField,
    "matrix": 4x4, "matrix_inverse": 4x4}}. exclude(a, b) -> True drops a pair
    (for example both bones in the fixed base). Returns [(a, b, gap)] sorted by
    name, where gap is the smallest surface distance seen in either direction.
    """
    names = sorted(bones)
    samples = {name: subsample(bones[name]["points"], sample_count) for name in names}
    bounds = {name: (samples[name].min(axis=0), samples[name].max(axis=0)) for name in names}
    pairs = []
    for index, a in enumerate(names):
        for b in names[index + 1 :]:
            if exclude is not None and exclude(a, b):
                continue
            if not bounds_overlap(bounds[a], bounds[b], threshold):
                continue
            gap_ab = field_distance(bones[b]["field"], bones[b]["matrix_inverse"], samples[a]).min()
            if gap_ab > threshold * 4.0:
                continue  # clearly apart; skip the reverse query
            gap_ba = field_distance(bones[a]["field"], bones[a]["matrix_inverse"], samples[b]).min()
            gap = float(min(gap_ab, gap_ba))
            if gap <= threshold:
                pairs.append((a, b, gap))
    return pairs


def cluster_points(points, radius):
    """Label connected clusters: points in the same or neighboring `radius` grid cells join.

    Returns an int array of labels (0..k-1), largest cluster first.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(points) == 0:
        return np.zeros(0, dtype=np.int64)
    cells = np.floor((points - points.min(axis=0)) / radius).astype(np.int64)
    unique, inverse = np.unique(cells, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    index_of = {tuple(cell): position for position, cell in enumerate(unique.tolist())}
    parent = list(range(len(unique)))

    def find(item):
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    offsets = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) > (0, 0, 0)]
    for position, cell in enumerate(unique.tolist()):
        for dx, dy, dz in offsets:
            other = index_of.get((cell[0] + dx, cell[1] + dy, cell[2] + dz))
            if other is not None:
                root_a, root_b = find(position), find(other)
                if root_a != root_b:
                    parent[root_a] = root_b
    roots = np.array([find(position) for position in range(len(unique))])[inverse]
    _values, labels, counts = np.unique(roots, return_inverse=True, return_counts=True)
    order = np.argsort(-counts)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return rank[labels.reshape(-1)]


def principal_axis(points):
    """(center, unit axis) of the largest spread; the axis points superior-ish (+Z) by convention."""
    points = np.asarray(points, dtype=np.float64)
    center = points.mean(axis=0)
    _u, _s, vt = np.linalg.svd(points - center, full_matrices=False)
    axis = vt[0]
    if axis[2] < 0.0 or (abs(axis[2]) < 1e-9 and axis[0] < 0.0):
        axis = -axis
    return center, axis


def muscle_contacts(muscle_points, bones, contact, cluster_radius, min_points):
    """Attachment patches of one muscle: its points within `contact` of a bone, clustered per bone.

    muscle_points: (N, 3) world points of the muscle surface. bones: as in
    contact_graph. Returns [{"bone", "point" (on the bone surface), "count",
    "spread"}] with one entry per cluster of at least `min_points` points.
    """
    low, high = muscle_points.min(axis=0), muscle_points.max(axis=0)
    found = []
    for name in sorted(bones):
        bone = bones[name]
        points = bone["points"]
        if not bounds_overlap((low, high), (points.min(axis=0), points.max(axis=0)), contact):
            continue
        distances = field_distance(bone["field"], bone["matrix_inverse"], muscle_points)
        near = muscle_points[distances < contact]
        if len(near) < min_points:
            continue
        labels = cluster_points(near, cluster_radius)
        for label in range(labels.max() + 1):
            members = near[labels == label]
            if len(members) < min_points:
                break  # labels are ordered largest first
            centroid = members.mean(axis=0)
            surface = snap_to_surface(bone["field"], bone["matrix"], bone["matrix_inverse"], centroid[None])[0]
            spread = float(np.sqrt(((members - centroid) ** 2).sum(axis=1).mean()))
            found.append({"bone": name, "point": surface, "count": int(len(members)), "spread": spread})
    return found


def _via_point(muscle_points, center, axis, start, end, fraction, slab, radius):
    """Centroid of the muscle points near the straight line's point at `fraction`."""
    base = start + fraction * (end - start)
    along = (muscle_points - base) @ axis
    in_slab = np.abs(along) < slab
    for scale in (1.0, 2.0, 4.0):
        offsets = np.linalg.norm(muscle_points[in_slab] - base, axis=1)
        close = offsets < radius * scale
        if close.sum() >= 5:
            return muscle_points[in_slab][close].mean(axis=0)
    return base


def muscle_string_plan(contacts, muscle_points, pattern, insertion_bones=(), fan=2, unit=0.001, fallbacks=None,
                       fallback_reason="insertion from the atlas landmark: the tendon is not in the scan", fallback_source="atlas_landmark"):
    """Strings between attachment patches of one muscle.

    pattern "segmental": each patch connects to the patches on the next `fan`
    distinct bones further along the muscle's long axis (erector spinae,
    transversospinalis, prevertebral). Pattern "converge": every patch on a bone
    outside `insertion_bones` connects to the nearest patch on an insertion bone;
    when no insertion patch exists (the tendon is not in the scan), `fallbacks`
    {bone: world point} supplies one, marked for review.

    Returns [{"origin": contact, "insertion": contact, "via": [world points],
    "via_fractions": [...], "needs_review": [reasons]}]. `unit` is Blender units
    per millimeter for the via spacing rules.
    """
    if not contacts:
        return []
    center, axis = principal_axis(subsample(muscle_points, 20000))
    for contact in contacts:
        contact["t"] = float((contact["point"] - center) @ axis)
    pairs = []
    if pattern == "segmental":
        ordered = sorted(contacts, key=lambda contact: contact["t"])
        for index, contact in enumerate(ordered):
            bones_seen = []
            for other in ordered[index + 1 :]:
                if other["bone"] == contact["bone"] or other["bone"] in bones_seen:
                    continue
                bones_seen.append(other["bone"])
                pairs.append((contact, other, []))
                if len(bones_seen) >= fan:
                    break
    elif pattern == "converge":
        targets = [contact for contact in contacts if contact["bone"] in insertion_bones]
        review = []
        if not targets and fallbacks:
            for bone, point in fallbacks.items():
                targets.append({"bone": bone, "point": np.asarray(point, dtype=np.float64), "count": 0, "spread": 0.0,
                                "t": float((np.asarray(point) - center) @ axis), "source": fallback_source})
            if fallback_reason:
                review.append(fallback_reason)
        if not targets:
            return []
        for contact in contacts:
            if contact["bone"] in insertion_bones:
                continue
            target = min(targets, key=lambda item: float(np.linalg.norm(item["point"] - contact["point"])))
            pairs.append((contact, target, list(review)))
    else:
        raise ValueError(f"Unknown muscle pattern {pattern}")

    plans = []
    for origin, insertion, review in pairs:
        start, end = origin["point"], insertion["point"]
        length = float(np.linalg.norm(end - start))
        if length < 5.0 * unit:
            continue
        count = 2 if length > 60.0 * unit else (1 if length > 25.0 * unit else 0)
        fractions = [(step + 1) / (count + 1) for step in range(count)]
        direction = (end - start) / length
        via = [_via_point(muscle_points, center, direction, start, end, f, 6.0 * unit, 25.0 * unit) for f in fractions]
        plans.append({"origin": origin, "insertion": insertion, "via": via, "via_fractions": fractions, "needs_review": review})
    return plans


def body_frame(superior_from, superior_to, left_from, left_to):
    """Unit (anterior, left, superior) from two centroid pairs (sacrum -> T1, right -> left femur)."""
    superior = np.asarray(superior_to, dtype=np.float64) - superior_from
    superior /= np.linalg.norm(superior)
    left = np.asarray(left_to, dtype=np.float64) - left_from
    left -= left.dot(superior) * superior
    left /= np.linalg.norm(left)
    anterior = np.cross(left, superior)
    return anterior, left, superior


def disc_pattern(disc_points, upper, lower, anterior, band, ring_points=RING_POINTS):
    """Attachment points of one disc's spring pattern from its mesh.

    upper / lower: {"field", "matrix", "matrix_inverse"} of the vertebra above and
    below. A disc vertex belongs to an endplate contact when it lies within `band`
    of the closest approach to that vertebra and is nearer to it than to the other.
    Returns {"centroid", "axis", "height", "upper_center", "lower_center",
    "upper_rim": (k, 3), "lower_rim": (k, 3)}, every point on its vertebra's surface.
    """
    points = np.asarray(disc_points, dtype=np.float64)
    to_upper = field_distance(upper["field"], upper["matrix_inverse"], points)
    to_lower = field_distance(lower["field"], lower["matrix_inverse"], points)
    upper_face = points[(to_upper <= to_upper.min() + band) & (to_upper < to_lower)]
    lower_face = points[(to_lower <= to_lower.min() + band) & (to_lower < to_upper)]
    if len(upper_face) < 3 or len(lower_face) < 3:
        raise ValueError("disc does not face both vertebrae")
    upper_center, lower_center = upper_face.mean(axis=0), lower_face.mean(axis=0)
    axis = upper_center - lower_center
    axis /= np.linalg.norm(axis)
    front = np.asarray(anterior, dtype=np.float64) - np.dot(anterior, axis) * axis
    front /= np.linalg.norm(front)
    side = np.cross(axis, front)  # left when axis is superior and front anterior

    def rim(face, bone):
        result = []
        for index in range(ring_points):
            angle = 2.0 * np.pi * index / ring_points
            direction = np.cos(angle) * front + np.sin(angle) * side
            result.append(face[int(np.argmax((face - face.mean(axis=0)) @ direction))])
        return snap_to_surface(bone["field"], bone["matrix"], bone["matrix_inverse"], np.array(result))

    upper_snapped = snap_to_surface(upper["field"], upper["matrix"], upper["matrix_inverse"], upper_center[None])[0]
    lower_snapped = snap_to_surface(lower["field"], lower["matrix"], lower["matrix_inverse"], lower_center[None])[0]
    return {
        "centroid": points.mean(axis=0),
        "axis": axis,
        "height": float(np.linalg.norm(upper_snapped - lower_snapped)),
        "upper_center": upper_snapped,
        "lower_center": lower_snapped,
        "upper_rim": rim(upper_face, upper),
        "lower_rim": rim(lower_face, lower),
    }


class DiscDeformer:
    """Moves a disc mesh with its two vertebrae: blended transforms plus a bulge where squeezed.

    Every vertex gets a weight from its height between the lower and upper
    endplate centers (0 at the bottom, 1 at the top, smoothstep between), and its
    position is the weighted blend of the vertex carried by each vertebra. The
    local disc height above and below the vertex is measured in both frames; where
    it shrinks to a fraction r of its rest value, the vertex moves away from the
    disc axis by a factor 1 / sqrt(r) (constant volume of a squeezed column),
    tapered to zero at both endplates so the disc stays on the bone.
    """

    def __init__(self, rest_points, lower_center, upper_center, max_ratio=1.5):
        self.rest = np.asarray(rest_points, dtype=np.float64)
        self.lower_center = np.asarray(lower_center, dtype=np.float64)
        self.upper_center = np.asarray(upper_center, dtype=np.float64)
        span = self.upper_center - self.lower_center
        self.height = float(np.linalg.norm(span))
        self.axis = span / self.height
        heights = (self.rest - self.lower_center) @ self.axis / self.height
        t = np.clip(heights, 0.0, 1.0)
        self.weight = t * t * (3.0 - 2.0 * t)
        self.taper = np.sin(np.pi * t)
        # The vertex's column through the disc: its projection on each endplate.
        self.top = self.rest + ((1.0 - heights) * self.height)[:, None] * self.axis
        self.bottom = self.rest - (heights * self.height)[:, None] * self.axis
        self.axis_point = self.lower_center + (t * self.height)[:, None] * self.axis
        self.heights = heights
        self.t = t
        self.rest_column = np.linalg.norm(self.top - self.bottom, axis=1)
        self.max_ratio = max_ratio

    def deform(self, lower_delta, upper_delta, bulge=1.0):
        """lower_delta / upper_delta: 4x4 current @ inverse(rest) of each vertebra."""
        lower_delta = np.asarray(lower_delta, dtype=np.float64)
        upper_delta = np.asarray(upper_delta, dtype=np.float64)
        w = self.weight[:, None]
        carried_low = transform_points(lower_delta, self.rest)
        carried_up = transform_points(upper_delta, self.rest)
        blended = (1.0 - w) * carried_low + w * carried_up
        if bulge <= 0.0:
            return blended
        # The column ends and the axis points are the rest points offset along the disc axis,
        # so their transforms are the carried points plus a scalar times the rotated axis.
        axis_low = lower_delta[:3, :3] @ self.axis
        axis_up = upper_delta[:3, :3] @ self.axis
        above = ((1.0 - self.heights) * self.height)[:, None]
        below = (self.heights * self.height)[:, None]
        top = carried_up + above * axis_up
        bottom = carried_low - below * axis_low
        ratio = np.linalg.norm(top - bottom, axis=1) / np.maximum(self.rest_column, 1e-12)
        ratio = np.clip(ratio, 1.0 / self.max_ratio, self.max_ratio)
        lower_now = lower_delta[:3, :3] @ self.lower_center + lower_delta[:3, 3]
        upper_now = upper_delta[:3, :3] @ self.upper_center + upper_delta[:3, 3]
        axis_now = upper_now - lower_now
        axis_now /= np.linalg.norm(axis_now)
        along = (self.t * self.height)[:, None]
        center = (1.0 - w) * (lower_now + along * axis_low) + w * (upper_delta[:3, :3] @ self.lower_center + upper_delta[:3, 3] + along * axis_up)
        radial = blended - center
        radial -= (radial @ axis_now)[:, None] * axis_now
        scale = (1.0 / np.sqrt(ratio) - 1.0) * self.taper * bulge
        return blended + scale[:, None] * radial
