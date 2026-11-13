"""Free rotation centers of the vertebrae (bpy-free).

For a vertebra rotating a small angle about axis a through point p while the body below it
stays put, a string attached at x on the vertebra stretches by n . (a x (x - p)), with n the
string's direction. The energy sum k (n . (a x (x - p)))^2 over the strings joining the two
bodies (disc springs and ligaments, k = 1 / compliance) is quadratic in p; the point that
minimises it, summed over the three axes, is where the vertebra turns most freely. Muscles
are left out: relaxed, they do not resist.
"""

import numpy as np

STIFF = 1e9  # stands in for 1 / compliance when the compliance is zero


def free_rotation_center(constraints, body, below, regularize_toward=None, weight=1e-6):
    """World point about which `body` turns with least resistance relative to `below`."""
    rows, values, weights = [], [], []
    for constraint in constraints:
        if {constraint.body_a, constraint.body_b} != {body, below}:
            continue
        if constraint.body_a is body:
            x, other = body.world_point(constraint.local_a), below.world_point(constraint.local_b)
        else:
            x, other = body.world_point(constraint.local_b), below.world_point(constraint.local_a)
        direction = x - other
        length = np.linalg.norm(direction)
        if length < 1e-12:
            continue
        n = direction / length
        k = 1.0 / constraint.compliance if constraint.compliance > 0.0 else STIFF
        for a in np.eye(3):
            # stretch = n . (a x x) - p . (n x a)
            rows.append(np.cross(n, a))
            values.append(n @ np.cross(a, x))
            weights.append(k)
    if not rows:
        return None
    A, b, w = np.array(rows), np.array(values), np.array(weights)
    w = w / w.max()
    normal = (A * w[:, None]).T @ A
    rhs = (A * w[:, None]).T @ b
    anchor = np.asarray(regularize_toward if regularize_toward is not None else body.position, dtype=np.float64)
    scale = np.trace(normal) / 3.0 * weight
    return np.linalg.solve(normal + scale * np.eye(3), rhs + scale * anchor)


def vertebra_centers(solver, pairs):
    """{upper name: world point} for (upper, lower) body-name pairs."""
    by_name = {body.name: body for body in solver.bodies}
    centers = {}
    for upper, lower in pairs:
        if upper in by_name and lower in by_name:
            point = free_rotation_center(solver.distance_constraints, by_name[upper], by_name[lower])
            if point is not None:
                centers[upper] = point
    return centers


LEVELS = [f"C{i}" for i in range(1, 8)] + [f"T{i}" for i in range(1, 13)] + [f"L{i}" for i in range(1, 6)]
SPINE_DOWN = [f"vertebrae_{level}" for level in LEVELS] + ["sacrum"]


def spine_pairs(body_names):
    """(vertebra, the next body below it) for the vertebrae present, top to bottom."""
    present = [name for name in SPINE_DOWN if name in body_names]
    return list(zip(present[:-1], present[1:]))


def centers_from_package(meta, arrays):
    """vertebra_centers from a chain package's arrays, without building the solver (no fields)."""
    from .chain_solver import Body, DistanceConstraint

    bodies = [
        Body(name, arrays["body_position"][index], arrays["body_quaternion"][index])
        for index, name in enumerate(meta["bodies"])
    ]
    constraints = [
        DistanceConstraint(
            bodies[int(arrays["c_a"][index])], arrays["c_local_a"][index],
            bodies[int(arrays["c_b"][index])], arrays["c_local_b"][index],
            float(arrays["c_rest"][index]), compliance=float(arrays["c_compliance"][index]),
        )
        for index in range(len(arrays["c_a"]))
    ]
    by_name = {body.name: body for body in bodies}
    centers = {}
    for upper, lower in spine_pairs(set(by_name)):
        point = free_rotation_center(constraints, by_name[upper], by_name[lower])
        if point is not None:
            centers[upper] = point
    return centers
