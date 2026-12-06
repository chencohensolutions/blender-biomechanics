"""Carry the good rib cage of "Aligned neutral + ribs" into another pose and settle it.

    .venv/bin/python tools/ct/atlas_neutral/cage_transfer.py S S/base_SN.npz S/cage_SN.npz [--rib-compliance 1e-3]

S holds the scene thread's scratch files: geo_neutral_ribs_poses.npz (the reference: start = scan
pose, end = aligned spine with the mirrored cage, world) and rib_verts.npz (scan world vertices
per rib, for the metrics). The second argument is a target file in solve_targets.py's convention:
per held body a 4x4 world delta on the scan pose, applied before the pelvis frame P.

Method: every rib keeps the pose it has relative to its own vertebra in the reference, and the
sternum its pose relative to T5. Those relative poses are composed onto the target pose's
vertebrae to give rib and sternum targets; the spine, skull and legs are held stiffly at the
target (1e-4), ribs softly (--rib-compliance), the sternum softer still, cartilage, costovertebral
joints and contacts do the rest, momentum settle. The cage therefore follows the new spine with
the shape hen approved, and the solver only reconciles what the new curve changes.

Prints the evenness table (per level: left/right rib declination and tip height, intercostal
gaps) and the strains, and writes start/end/names/centers like solve_targets.py so apply.py and
the Blender pose tools can take it from there.
"""

import os
import sys

import numpy as np

sys.path.insert(0, "tools")
import importlib.util  # noqa: E402

from _addon_import import load_addon_module  # noqa: E402

spec = importlib.util.spec_from_file_location("w", "tools/ct_solver_worker.py")
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)
cp = load_addon_module("chain_package")
fm = load_addon_module("chain_solver_fast")
jl = load_addon_module("joint_limits")
cs = load_addon_module("chain_solver")

SPINE_COMPLIANCE = 1e-4
STERNUM_FACTOR = 10.0
MAX_SOLVES = 8000


def pose_matrix(row):
    m = np.eye(4)
    m[:3, :3] = cs.quat_to_matrix(row[3:])
    m[:3, 3] = row[:3]
    return m


def main(argv):
    S, target_path, out_path = argv[0], argv[1], argv[2]
    rib_compliance = float(argv[argv.index("--rib-compliance") + 1]) if "--rib-compliance" in argv else 1e-3
    meta, arr = cp.load_package(os.environ.get("CT_PACKAGE", "biomechanics_cache/ct_chain_package_fullbody_6"))
    _, nets = jl.load_bundle(os.environ.get("CT_LIMITS", "biomechanics_cache/ct_joint_limits_fullbody_6"))
    solver = cp.build_solver(meta, arr)
    engine = fm.FastSolver(solver, limits=jl.limits_for_solver(solver, nets), replace_contacts=True)
    mmu = 1.0 / meta["units_per_mm"]
    by = {b.name: b for b in solver.bodies}
    names = [b.name for b in solver.bodies]

    reference_path = argv[argv.index("--reference") + 1] if "--reference" in argv else f"{S}/geo_neutral_ribs_poses.npz"
    reference = np.load(reference_path)
    ref_names = list(reference["names"])
    ref_world = {str(n): pose_matrix(row) for n, row in zip(ref_names, reference["end"])}
    scan_world = {b.name: pose_matrix(np.array([*b.position, *b.quaternion])) for b in solver.bodies}

    T = np.load(target_path)
    targets = {k: T[k] for k in T.files if k != "P"}
    PEL = T["P"] if "P" in T.files else np.eye(4)

    def vertebra_of(name):
        if name.startswith("rib_"):
            return f"vertebrae_T{int(name.rsplit('_', 1)[1])}"
        if name.startswith("costal_cartilage_"):
            side, level = name.replace("costal_cartilage_", "").rsplit("_", 1)
            return f"rib_{side}_{level}"
        if name == "sternum":
            return "vertebrae_T5"
        return None

    # Relative poses from the reference, composed onto the target spine (pre-P frame, like the targets).
    cage = {}
    for name in names:
        anchor = vertebra_of(name)
        if anchor is None or name not in ref_world or anchor not in ref_world:
            continue
        relative = np.linalg.inv(ref_world[anchor]) @ ref_world[name]
        anchor_target = cage.get(anchor)
        if anchor_target is None:
            if anchor not in targets:
                continue
            anchor_target = targets[anchor] @ scan_world[anchor]
        else:
            anchor_target = anchor_target @ scan_world[anchor]
        world_new = anchor_target @ relative
        cage[name] = world_new @ np.linalg.inv(scan_world[name])
    print(f"transferred {len(cage)} cage bodies from the reference onto {len(targets)} held bodies")
    RV = dict(np.load(f"{S}/rib_verts.npz"))
    cn_h = meta["constraint_names"]
    head_local = {}
    for i, c in enumerate(solver.distance_constraints):
        if cn_h[i].startswith("Radiate (costovertebral)"):
            rib = c.body_a.name if c.body_a.name.startswith("rib_") else c.body_b.name
            head_local.setdefault(rib, []).append(np.asarray(c.local_a if c.body_a.name == rib else c.local_b))

    def head_pivot(rib, A):
        """World point (pre-P) of the rib's costovertebral attachment under target delta A."""
        body = by[rib]
        local = np.mean(head_local.get(rib, [np.zeros(3)]), axis=0)
        world_scan = cs.quat_to_matrix(body.quaternion) @ local + body.position
        return A[:3, :3] @ world_scan + A[:3, 3]

    if "--symmetric" in argv:
        # Mirror plane: the pelvis mid-sagittal plane of the target (pre-P frame), x = const.
        hips = [targets[h] @ scan_world[h] if h in targets else scan_world[h] for h in ("hip_left", "hip_right")]
        mid_x = 0.5 * (hips[0][0, 3] + hips[1][0, 3])
        mirror = np.diag([-1.0, 1.0, 1.0, 1.0])
        mirror[0, 3] = 2.0 * mid_x
        changed = 0
        for i in range(1, 13):
            L, R = f"rib_left_{i}", f"rib_right_{i}"
            if L not in cage or R not in cage or L not in RV or R not in RV:
                continue
            pl = RV[L] @ cage[L][:3, :3].T + cage[L][:3, 3]
            pr = RV[R] @ cage[R][:3, :3].T + cage[R][:3, 3]
            # Even cage: each rib goes halfway toward the mirror image of its partner. Ribs are not
            # mirror images of each other vertex for vertex, so use the nearest-point average.
            from scipy.spatial import cKDTree
            for name, own, other in ((L, pl, pr), (R, pr, pl)):
                mirrored = other @ mirror[:3, :3].T + mirror[:3, 3]
                _d, j = cKDTree(mirrored).query(own)
                goal = 0.5 * (own + mirrored[j])
                # Rotation about the rib's own head (its spine joint), so the mirror pass cannot
                # unseat the rib: Kabsch with the pivot fixed at the head attachment.
                pivot = head_pivot(name, cage[name])
                H = (own - pivot).T @ (goal - pivot)
                U, _s, Vt = np.linalg.svd(H)
                Dg = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
                Rk = Vt.T @ Dg @ U.T
                F = np.eye(4)
                F[:3, :3] = Rk
                F[:3, 3] = pivot - Rk @ pivot
                cage[name] = F @ cage[name]
                changed += 1
        print(f"symmetrised {changed} rib targets about x = {mid_x * mmu:.1f} mm")

    if "--hips" in argv:
        LV = dict(np.load(f"{S}/leg_verts.npz"))
        pel_inv = np.linalg.inv(PEL)
        si_local = {}
        for i, c in enumerate(cn_h):
            if "sacroiliac" in c.lower():
                con = solver.distance_constraints[i]
                hip = con.body_a.name if con.body_a.name.startswith("hip_") else con.body_b.name
                si_local.setdefault(hip, []).append(np.asarray(con.local_a if con.body_a.name == hip else con.local_b))
        hip_delta = {}
        for hip in ("hip_left", "hip_right"):
            if hip in ref_world:
                hip_delta[hip] = (pel_inv @ ref_world[hip]) @ np.linalg.inv(scan_world[hip])  # pre-P delta on the scan pose
            else:
                hip_delta[hip] = np.eye(4)
        sac = (pel_inv @ ref_world["sacrum"])[:3, 3] if "sacrum" in ref_world else scan_world["sacrum"][:3, 3]
        lateral = (hip_delta["hip_right"] @ scan_world["hip_right"])[:3, 3] - (hip_delta["hip_left"] @ scan_world["hip_left"])[:3, 3]
        lateral /= np.linalg.norm(lateral)
        # mirror across the plane through the sacrum centre with the lateral normal
        Mh = np.eye(4)
        Mh[:3, :3] = np.eye(3) - 2.0 * np.outer(lateral, lateral)
        Mh[:3, 3] = 2.0 * (sac @ lateral) * lateral
        from scipy.spatial import cKDTree
        pts = {h: LV[h] @ hip_delta[h][:3, :3].T + hip_delta[h][:3, 3] for h in hip_delta}
        for h, other in (("hip_left", "hip_right"), ("hip_right", "hip_left")):
            own = pts[h]
            mirrored = pts[other] @ Mh[:3, :3].T + Mh[:3, 3]
            _d, j = cKDTree(mirrored).query(own)
            goal = 0.5 * (own + mirrored[j])
            body = by[h]
            local = np.mean(si_local.get(h, [np.zeros(3)]), axis=0)
            pivot_scan = cs.quat_to_matrix(body.quaternion) @ local + body.position
            pivot = hip_delta[h][:3, :3] @ pivot_scan + hip_delta[h][:3, 3]
            H = (own - pivot).T @ (goal - pivot)
            U, _s, Vt = np.linalg.svd(H)
            Dg = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
            Rk = Vt.T @ Dg @ U.T
            F = np.eye(4)
            F[:3, :3] = Rk
            F[:3, 3] = pivot - Rk @ pivot
            cage[h] = F @ hip_delta[h]
            print(f"hip {h}: turned {np.degrees(np.arccos(np.clip((np.trace(Rk) - 1) / 2, -1, 1))):.1f} deg about its sacroiliac joint toward the mirror of the other hip")

    if "--seat" in argv:
        # Shift each rib target toward/away from its vertebra so the head sits 0.5 mm off the facet,
        # using the vertebra's field gradient at the rib's attachment vertices (done on the targets,
        # before the solve, so the holds do not fight the joints).
        fields0 = {}
        for pair in solver.collision_pairs:
            fields0[pair.body_a.name] = pair.field_a
            fields0[pair.body_b.name] = pair.field_b
        cn0 = meta["constraint_names"]
        head_pts = {}
        for i, c in enumerate(solver.distance_constraints):
            if cn0[i].startswith("Radiate (costovertebral)") or cn0[i].startswith("Costotransverse"):
                rib = c.body_a.name if c.body_a.name.startswith("rib_") else c.body_b.name
                head_pts.setdefault(rib, []).append(np.asarray(c.local_a if c.body_a.name == rib else c.local_b))
        corrected = 0
        for rib, A in list(cage.items()):
            if not rib.startswith("rib_") or rib not in head_pts:
                continue
            vert = vertebra_of(rib)
            if vert not in fields0 or vert not in targets:
                continue
            Tv = targets[vert] @ scan_world[vert]
            Tr = A @ scan_world[rib]
            Rr = Tr[:3, :3] @ scan_world[rib][:3, :3].T  # rotation applied to the scan rib
            body = by[rib]
            world_attach = np.array(head_pts[rib]) @ (A[:3, :3] @ cs.quat_to_matrix(body.quaternion)).T + (A[:3, :3] @ body.position + A[:3, 3])
            Rv = Tv[:3, :3] @ scan_world[vert][:3, :3].T @ cs.quat_to_matrix(by[vert].quaternion)
            pv = A_v = targets[vert][:3, :3] @ by[vert].position + targets[vert][:3, 3]
            local = (world_attach - pv) @ Rv
            dist, grad = fields0[vert].sample_with_gradient(local)
            gap = float(dist.mean()) * mmu
            normal = (grad.mean(axis=0) @ Rv.T)
            normal /= max(np.linalg.norm(normal), 1e-9)
            shift = -(gap - 0.5) / mmu  # along the outward normal of the vertebra: negative = toward it
            F = np.eye(4)
            F[:3, 3] = normal * shift
            cage[rib] = F @ A
            corrected += 1
        print(f"seated {corrected} rib targets (head attachments set 0.5 mm off their vertebra)")

    holds = []
    for name, A in list(targets.items()) + list(cage.items()):
        b = by[name]
        R0 = cs.quat_to_matrix(b.quaternion)
        p = A[:3, :3] @ b.position + A[:3, 3]
        q = cs.matrix_to_quat(A[:3, :3] @ R0)
        compliance = SPINE_COMPLIANCE if name in targets else (rib_compliance * STERNUM_FACTOR if name == "sternum" else rib_compliance)
        holds.append(cs.PoseConstraint(b, p, q, position_compliance=compliance, rotation_compliance=compliance, max_position_step=cs.PoseConstraint.DEFAULT_POSITION_STEP * solver.length_scale))
    held = set(targets) | set(cage)
    solver.pose_constraints = [h for h in solver.pose_constraints if h.body.name not in held] + holds
    engine = fm.FastSolver(solver, limits=jl.limits_for_solver(solver, nets), replace_contacts=True)

    start = w.poses_of(solver)
    last = None
    n = 0
    while n < MAX_SOLVES:
        before = w.poses_of(solver)
        engine.solve()
        after = w.poses_of(solver)
        n += 1
        prev = before if last is None else last
        if last is not None and np.sum((after[:, :3] - prev[:, :3]) * (after[:, :3] - before[:, :3])) < 0:
            last = None
        else:
            w.extrapolate(solver, prev, after, 0.95)
            last = after
        move = np.linalg.norm(w.poses_of(solver)[:, :3] - before[:, :3], axis=1).max() * mmu
        if not solver.is_finite():
            print("DIVERGED")
            break
        if move < 0.01:
            break
    end = w.poses_of(solver)
    hold_err = {name: np.linalg.norm(by[name].position - h.target_position) * mmu for name, h in zip(list(targets) + list(cage), holds)}
    print(f"solves {n}, spine hold error max {max(v for k, v in hold_err.items() if k in targets):.2f} mm, "
          f"cage hold error max {max(v for k, v in hold_err.items() if k in cage):.2f} mm, strain {solver.max_strain() * 100:.1f}%, "
          f"penetration {solver.max_penetration() * mmu:.2f} mm")
    cn = meta["constraint_names"]
    worst = sorted(((c.strain(), cn[i]) for i, c in enumerate(solver.distance_constraints) if c.rest_length >= 0.003), reverse=True)[:6]
    for x, nm in worst:
        print(f"  strain {x * 100:5.1f}%  {nm}")

    # Joint seating (pre-P solver frame): rib vertices near the costovertebral and costotransverse
    # ligament attachments against the vertebra's distance field: negative = overlap, positive = gap.
    cn = meta["constraint_names"]
    attach = {}
    for i, c in enumerate(solver.distance_constraints):
        label = cn[i]
        for kind, key in (("Radiate (costovertebral)", "head"), ("Costotransverse", "tubercle")):
            if label.startswith(kind):
                rib = c.body_a.name if c.body_a.name.startswith("rib_") else c.body_b.name
                local = c.local_a if c.body_a.name == rib else c.local_b
                attach.setdefault(rib, {}).setdefault(key, []).append(np.asarray(local))
    fields = {}
    for pair in solver.collision_pairs:
        fields[pair.body_a.name] = pair.field_a
        fields[pair.body_b.name] = pair.field_b
    print("rib seating (mm): head gap / tubercle gap; seated = both within -1.5 .. +2 mm (contact allowance is -1 mm)")
    seated_all = True
    for i in range(1, 13):
        line = f"  T{i:2d}"
        vert = f"vertebrae_T{i}"
        for side in ("left", "right"):
            rib = f"rib_{side}_{i}"
            if rib not in RV or vert not in fields or rib not in attach:
                line += "   n/a"
                continue
            D = (lambda b: (cs.quat_to_matrix(b.quaternion), np.asarray(b.position)))(by[rib])
            Drib = np.eye(4); Drib[:3, :3] = D[0] @ cs.quat_to_matrix(np.array([*scan_world[rib][:3, :3].flatten()[:0]], dtype=float)) if False else D[0] @ scan_world[rib][:3, :3].T; Drib[:3, 3] = D[1] - Drib[:3, :3] @ scan_world[rib][:3, 3]
            pts = RV[rib] @ Drib[:3, :3].T + Drib[:3, 3]
            vb = by[vert]
            Rv = cs.quat_to_matrix(vb.quaternion)
            local = (pts - vb.position) @ Rv  # body-centred frame of the vertebra
            dist = fields[vert].sample(local) * mmu
            gaps = []
            for key in ("head", "tubercle"):
                pts_attach = np.array(attach[rib].get(key, []))
                if len(pts_attach) == 0:
                    gaps.append(np.nan)
                    continue
                world_attach = pts_attach @ D[0].T + D[1]
                near = np.linalg.norm(pts[:, None, :] - world_attach[None, :, :], axis=2).min(axis=1) < 0.015
                gaps.append(dist[near].min() if near.any() else np.nan)
            ok = all(np.isfinite(g) and -1.5 <= g <= 2.0 for g in gaps)
            seated_all &= ok
            line += f"   {side[0].upper()} {gaps[0]:+5.1f} / {gaps[1]:+5.1f}{'' if ok else ' !'}"
        print(line)
    print("all ribs seated" if seated_all else "NOT all ribs seated")
    if "--hips" in argv:
        from scipy.spatial import cKDTree
        cur = {}
        for h in ("hip_left", "hip_right"):
            b = by[h]
            Dh = np.eye(4); Dh[:3, :3] = cs.quat_to_matrix(b.quaternion) @ scan_world[h][:3, :3].T; Dh[:3, 3] = b.position - Dh[:3, :3] @ scan_world[h][:3, 3]
            cur[h] = LV[h] @ Dh[:3, :3].T + Dh[:3, 3]
        sacp = by["sacrum"].position
        lat = cur["hip_right"].mean(axis=0) - cur["hip_left"].mean(axis=0); lat /= np.linalg.norm(lat)
        Mh2 = np.eye(3) - 2.0 * np.outer(lat, lat); t2 = 2.0 * (sacp @ lat) * lat
        mirrored = cur["hip_right"] @ Mh2.T + t2
        d, _ = cKDTree(mirrored).query(cur["hip_left"])
        ant = np.cross(lat, np.array([0, 0, 1.0])); ant /= np.linalg.norm(ant)
        def marks(P):
            return {"crest top z": P[:, 2].max() * mmu, "ASIS (most anterior) z": P[np.argmax(P @ ant), 2] * mmu, "PSIS (most posterior) z": P[np.argmin(P @ ant), 2] * mmu, "acetabulum (lowest medial) z": P[np.argmin(P[:, 2]), 2] * mmu}
        ml, mr = marks(cur["hip_left"]), marks(cur["hip_right"])
        print(f"hips lateral match: left vs mirrored right surface mean {d.mean() * mmu:.1f} mm, 90th pct {np.percentile(d, 90) * mmu:.1f} mm; "
              + "; ".join(f"{k} L/R {ml[k]:.0f}/{mr[k]:.0f} ({ml[k] - mr[k]:+.0f})" for k in ml))

    # Evenness metrics on the settled cage (world, after P), from the scan rib vertices.
    for row in end:
        row[:3] = PEL[:3, :3] @ row[:3] + PEL[:3, 3]
        row[3:] = cs.matrix_to_quat(PEL[:3, :3] @ cs.quat_to_matrix(row[3:]))
    world_end = {n: pose_matrix(row) for n, row in zip(names, end)}

    def rib_points(name):
        D = world_end[name] @ np.linalg.inv(scan_world[name])
        return RV[name] @ D[:3, :3].T + D[:3, 3]

    def declination(points, side):
        # head (most posterior, near the spine) to tip (most anterior) axis, angle below horizontal in the sagittal plane
        head = points[np.argmax(points[:, 1])]
        tip = points[np.argmin(points[:, 1])]
        axis = tip - head
        return np.degrees(np.arctan2(-axis[2], np.hypot(axis[0], axis[1]))), tip

    print("level | declination L / R (deg, diff) | tip height L / R (mm, diff) | gap to rib below L / R (mm)")
    tips = {}
    for i in range(1, 13):
        L, R = f"rib_left_{i}", f"rib_right_{i}"
        if L not in RV or R not in RV:
            continue
        dl, tl = declination(rib_points(L), "left")
        dr, tr = declination(rib_points(R), "right")
        tips[i] = (tl, tr)
        gap = ""
        if i - 1 in tips:
            gl = np.linalg.norm(tips[i - 1][0] - tl) * mmu
            gr = np.linalg.norm(tips[i - 1][1] - tr) * mmu
            gap = f"{gl:5.1f} / {gr:5.1f}"
        print(f"  T{i:2d} | {dl:6.1f} / {dr:6.1f} ({dl - dr:+5.1f}) | {tl[2] * mmu:7.1f} / {tr[2] * mmu:7.1f} ({(tl[2] - tr[2]) * mmu:+5.1f}) | {gap}")
    sternum = world_end["sternum"][:3, 3]
    mid = 0.5 * (world_end["hip_left"][:3, 3] + world_end["hip_right"][:3, 3])
    print(f"sternum x offset from the pelvis midline {(sternum[0] - mid[0]) * mmu:+.1f} mm")
    np.savez(out_path, start=start, end=end, names=np.array(names), centers=arr["body_center"])


if __name__ == "__main__":
    main(sys.argv[1:])
