#!/usr/bin/env python
"""Learn the chain's equilibrium pose as a function of muscle activations (runs in the .venv).

    .venv/bin/python tools/train_pose_predictor.py collect --package <dir> --out <dir> [--samples 6000] [--workers 4]
    .venv/bin/python tools/train_pose_predictor.py fit     --package <dir> --out <dir> [--epochs 400]
    .venv/bin/python tools/train_pose_predictor.py eval    --package <dir> --out <dir> [--cases 50]

`collect` draws random activation vectors (one to three muscle groups active, with
a share of symmetric left/right pairs and of antagonist pairs), settles the chain
headlessly with the compiled solver (gravity off, warm start off) and records the
final pose of every body, how many solves it took, and the final strain and
penetration. Samples that do not settle within `--max-solves` are kept but flagged.
Workers append `pose_dataset_<n>.npz` chunks to `<out>/dataset/`; the stage resumes.

`fit` trains a tanh MLP (activations -> per free body translation mm + rotation
vector deg relative to the neutral pose) and writes `pose_predictor.npz`, loadable
in Blender's NumPy with `pose_predictor.PosePredictor.load`.

`eval` compares, on fresh random activations, the predicted pose with the solver's
own equilibrium, and counts how many solves the solver needs to settle when started
from the prediction instead of from the neutral pose.
"""

import argparse
import glob
import json
import os
import shutil
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _addon_import import load_addon_module  # noqa: E402

chain_package = load_addon_module("chain_package")
joint_limits = load_addon_module("joint_limits")
pose_predictor = load_addon_module("pose_predictor")

SETTLE_MM = 0.01  # the worker's settle threshold
DATASET_DIR = "dataset"
LIVE_FILE = "training_live.json"


class Live:
    """Atomic JSON snapshot of the run for tools/training_dashboard.py."""

    def __init__(self, directory):
        self.path = os.path.join(directory, LIVE_FILE)
        self.state = {"tool": "pose_predictor", "stage": "starting", "started": time.time(), "chunks": [], "epochs": []}
        os.makedirs(directory, exist_ok=True)

    def update(self, **values):
        self.state.update(values)
        self.state["updated"] = time.time()
        handle = tempfile.NamedTemporaryFile("w", dir=os.path.dirname(self.path), delete=False, encoding="utf-8")
        with handle:
            json.dump(self.state, handle)
        os.replace(handle.name, self.path)

_WORKER = {}


# ---------------------------------------------------------------------------
# Sampling and settling


def _partners(labels):
    partner = {}
    for i, label in enumerate(labels):
        for a, b in (("_left", "_right"), ("_right", "_left"), (" L", " R"), (" R", " L")):
            if label.endswith(a) and label[: -len(a)] + b in labels:
                partner[i] = labels.index(label[: -len(a)] + b)
    return partner


def _side(label):
    return "left" if label.endswith("_left") or label.endswith(" L") else "right" if label.endswith("_right") or label.endswith(" R") else "mid"


def sample_activations(rng, labels, count, max_active=3, mix=False):
    """Random activation vectors over the muscle groups.

    Plain: 1 to max_active groups active, random levels, with left-right pairs mixed in.
    `mix` (the overnight menu): a third as above, a third with 6 to 12 groups active, and a
    third built the way the rig is used: one dominant muscle near full strength, two to four
    same-side helpers at medium levels, and a few muscles anywhere at low tone.
    """
    n = len(labels)
    labels = [str(l) for l in labels]
    partner = _partners(labels)
    sides = [_side(l) for l in labels]
    out = np.zeros((count, n))
    for s in range(count):
        style = rng.integers(0, 3) if mix else 0
        if style == 0:
            k = rng.integers(1, max_active + 1)
            chosen = list(rng.choice(n, size=k, replace=False))
            if rng.random() < 0.35:
                chosen += [partner[i] for i in chosen if i in partner]
            for i in set(chosen):
                out[s, i] = rng.uniform(0.15, 1.0)
        elif style == 1:
            k = rng.integers(6, 13)
            for i in rng.choice(n, size=min(k, n), replace=False):
                out[s, i] = rng.uniform(0.1, 1.0)
        else:
            lead = int(rng.integers(0, n))
            out[s, lead] = rng.uniform(0.6, 1.0)
            same = [i for i in range(n) if i != lead and (sides[i] == sides[lead] or sides[i] == "mid")]
            for i in rng.choice(same, size=min(int(rng.integers(2, 5)), len(same)), replace=False):
                out[s, i] = rng.uniform(0.2, 0.6)
            for i in rng.choice(n, size=int(rng.integers(0, 4)), replace=False):
                if out[s, i] == 0.0:
                    out[s, i] = rng.uniform(0.05, 0.2)
    return out


def _init_worker(package, warm_start, iterations, substeps):
    meta, arrays = chain_package.load_package(package)
    solver = chain_package.build_solver(meta, arrays, gravity=(0.0, 0.0, 0.0), iterations=iterations, substeps=substeps)
    solver.warm_start = warm_start
    fast = load_addon_module("chain_solver_fast")
    _WORKER["meta"] = meta
    _WORKER["arrays"] = arrays
    _WORKER["solver"] = solver
    _WORKER["engine"] = fast.FastSolver(solver)
    _WORKER["free"] = np.array([i for i, b in enumerate(solver.bodies) if not b.fixed], dtype=np.int64)


def _reset(solver, arrays):
    for i, body in enumerate(solver.bodies):
        body.position[:] = arrays["body_position"][i]
        body.quaternion[:] = arrays["body_quaternion"][i]
    solver.c_lagrange[:] = 0.0
    solver.reset_warm_start()


MOMENTUM = 0.95  # heavy-ball factor, as in tools/ct_solver_worker.py (0 = plain solves)


def _poses_of(solver):
    return np.array([[*body.position, *body.quaternion] for body in solver.bodies])


def _push(solver, previous, current, factor):
    """Heavy-ball step: every free body moves on by factor times its last step (worker's extrapolate)."""
    pushed = current + factor * (current - previous)
    pushed[:, 3:] /= np.linalg.norm(pushed[:, 3:], axis=1)[:, None]
    for body, pose in zip(solver.bodies, pushed):
        if not body.fixed:
            body.position[:] = pose[:3]
            body.quaternion[:] = pose[3:]


def settle(solver, engine, arrays, activations, max_solves, settle_mm, momentum=MOMENTUM):
    """Run until the largest body movement per solve drops below settle_mm. Returns a record.

    With `momentum` > 0 the worker's heavy-ball loop is used (adaptive restart when the solve
    pushes back against the push), which reaches the true equilibrium in a few hundred solves
    where plain solves creep for tens of thousands; the labels are then the pose the rig
    really settles to, not a truncated one.
    """
    units_per_mm = float(solver.length_scale) / 1000.0 if hasattr(solver, "length_scale") else 1.0
    _reset(solver, arrays)
    solver.activations[:] = activations
    solves = 0
    converged = False
    move = float("inf")
    last_solved = None
    for solves in range(1, max_solves + 1):
        before = _poses_of(solver)
        engine.solve()
        solved = _poses_of(solver)
        if momentum > 0.0:
            previous = before if last_solved is None else last_solved
            if last_solved is not None and np.sum((solved[:, :3] - previous[:, :3]) * (solved[:, :3] - before[:, :3])) < 0.0:
                last_solved = None  # overshoot: drop the momentum instead of ringing
            else:
                _push(solver, previous, solved, momentum)
                last_solved = solved
        after = _poses_of(solver)
        move = np.linalg.norm(after[:, :3] - before[:, :3], axis=1).max() / units_per_mm
        if move < settle_mm:
            converged = True
            break
    return {
        "positions": np.array([b.position for b in solver.bodies]),
        "quaternions": np.array([b.quaternion for b in solver.bodies]),
        "solves": solves,
        "converged": converged,
        "last_move_mm": float(move),
        "strain": float(solver.max_strain()),
        "penetration_mm": float(solver.max_penetration()) / units_per_mm,
    }


def _collect_chunk(task):
    index, seed, count, max_solves, max_active, mix, momentum = task
    solver, engine, arrays, meta = _WORKER["solver"], _WORKER["engine"], _WORKER["arrays"], _WORKER["meta"]
    labels = meta.get("muscle_group_labels") or [" ".join(map(str, g)) for g in meta["muscle_groups"]]
    rng = np.random.default_rng(seed)
    activations = sample_activations(rng, labels, count, max_active, mix)
    positions, quaternions, solves, converged, strain, penetration, last_move = [], [], [], [], [], [], []
    started = time.time()
    for row in activations:
        record = settle(solver, engine, arrays, row, max_solves, SETTLE_MM, momentum)
        positions.append(record["positions"])
        quaternions.append(record["quaternions"])
        solves.append(record["solves"])
        converged.append(record["converged"])
        strain.append(record["strain"])
        penetration.append(record["penetration_mm"])
        last_move.append(record["last_move_mm"])
    return index, {
        "activations": activations,
        "positions": np.array(positions),
        "quaternions": np.array(quaternions),
        "solves": np.array(solves),
        "converged": np.array(converged),
        "last_move_mm": np.array(last_move),
        "strain": np.array(strain),
        "penetration_mm": np.array(penetration),
        "seconds": np.array(time.time() - started),
    }


PACKAGE_SNAPSHOT = "package"


def snapshot_package(args):
    """Copy the package into <out>/package once, so fit and eval use the geometry the samples came from."""
    target = os.path.join(args.out, PACKAGE_SNAPSHOT)
    if not os.path.exists(os.path.join(target, chain_package.PACKAGE_JSON)):
        os.makedirs(target, exist_ok=True)
        for name in (chain_package.PACKAGE_JSON, chain_package.PACKAGE_NPZ):
            shutil.copy2(os.path.join(args.package, name), os.path.join(target, name))
    return target


def package_for(args):
    """The snapshot when it exists (fit/eval), else the live package."""
    target = os.path.join(args.out, PACKAGE_SNAPSHOT)
    return target if os.path.exists(os.path.join(target, chain_package.PACKAGE_JSON)) else args.package


def stage_collect(args):
    out_dir = os.path.join(args.out, DATASET_DIR)
    os.makedirs(out_dir, exist_ok=True)
    snapshot_package(args)
    chunk = args.chunk
    chunks = int(np.ceil(args.samples / chunk))
    existing = {int(Path(p).stem.split("_")[-1]) for p in glob.glob(os.path.join(out_dir, "pose_dataset_*.npz"))}
    tasks = [(i, args.seed * 100003 + i, chunk, args.max_solves, args.max_active, args.mix, args.momentum) for i in range(chunks) if i not in existing]
    print(f"[collect] {len(tasks)} chunks of {chunk} samples on {args.workers} workers ({len(existing)} chunks already done)")
    started = time.time()
    live = Live(args.out)
    live.update(stage="collect", chunks_total=chunks, chunks_done=len(existing), samples_per_chunk=chunk, workers=args.workers)
    with Pool(args.workers, initializer=_init_worker, initargs=(args.package, args.warm_start, args.iterations, args.substeps)) as pool:
        for index, data in pool.imap_unordered(_collect_chunk, tasks):
            np.savez_compressed(os.path.join(out_dir, f"pose_dataset_{index:04d}.npz"), **data)
            live.state["chunks"].append({"index": int(index), "converged": float(data["converged"].mean()), "median_solves": float(np.median(data["solves"])), "max_strain": float(data["strain"].max()), "max_penetration_mm": float(data["penetration_mm"].max())})
            live.update(chunks_done=live.state["chunks_done"] + 1)
            print(
                f"[collect] chunk {index}: {len(data['solves'])} samples, {100 * data['converged'].mean():.0f}% converged, "
                f"median {int(np.median(data['solves']))} solves, max strain {100 * data['strain'].max():.0f}%, "
                f"max penetration {data['penetration_mm'].max():.2f} mm, {float(data['seconds']):.0f} s "
                f"({(time.time() - started) / 60:.1f} min elapsed)"
            )


def load_dataset(out):
    files = sorted(glob.glob(os.path.join(out, DATASET_DIR, "pose_dataset_*.npz")))
    if not files:
        raise SystemExit("no dataset chunks; run `collect` first")
    parts = [dict(np.load(f)) for f in files]
    keys = [key for key in parts[0] if key != "seconds" and all(key in p for p in parts)]
    return {key: np.concatenate([p[key] for p in parts]) for key in keys}


# ---------------------------------------------------------------------------
# Fitting


def stage_fit(args):
    import torch

    meta, arrays = chain_package.load_package(package_for(args))
    units_per_mm = float(meta.get("units_per_mm", 0.001))
    data = load_dataset(args.out)
    # Keep settled samples, and near-settled ones (still creeping slowly) when the chunk recorded them.
    near = data["last_move_mm"] < args.keep_move_mm if "last_move_mm" in data else np.zeros(len(data["converged"]), dtype=bool)
    keep = (data["converged"] | near) & (data["strain"] < args.max_strain)
    print(f"[fit] {keep.sum()} of {len(keep)} samples kept (settled or moving under {args.keep_move_mm} mm per solve, strain below {100 * args.max_strain:.0f}%)")
    free = np.array([i for i, fixed in enumerate(arrays["body_fixed"]) if not fixed], dtype=np.int64)
    neutral_p = arrays["body_position"][free]
    neutral_q = arrays["body_quaternion"][free]
    x = data["activations"][keep]
    y = np.stack(
        [pose_predictor.pose_targets(p[free], q[free], neutral_p, neutral_q, units_per_mm).ravel() for p, q in zip(data["positions"][keep], data["quaternions"][keep])]
    )
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(x))
    holdout = order[: max(1, int(len(x) * args.holdout))]
    train = order[len(holdout) :]
    linear = None
    residual = y
    if args.physics:
        # Superposition of single-muscle effects (zero activation -> neutral pose, so no
        # intercept), fitted by least squares; the network then learns only what is left.
        linear, *_ = np.linalg.lstsq(x[train], y[train], rcond=None)
        residual = y - x @ linear
        base_err = np.abs(residual[holdout]).reshape(len(holdout), -1, 6)
        print(f"[fit] linear layer alone: holdout translation MAE {base_err[:, :, :3].mean():.3f} mm, rotation MAE {base_err[:, :, 3:].mean():.3f} deg")
    out_mean = residual[train].mean(axis=0)
    out_std = residual[train].std(axis=0) + 1e-3
    in_scale = np.ones(x.shape[1])
    xt = torch.tensor(x[train] / in_scale, dtype=torch.float32)
    yt = torch.tensor((residual[train] - out_mean) / out_std, dtype=torch.float32)
    xh = torch.tensor(x[holdout] / in_scale, dtype=torch.float32)
    sizes = (x.shape[1], *args.hidden, y.shape[1])
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [torch.nn.Linear(a, b), torch.nn.Tanh()]
    layers.pop()
    model = torch.nn.Sequential(*layers)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    batch = min(args.batch, len(train))
    started = time.time()
    live = Live(args.out)
    live.update(stage="fit", epochs=[], samples=int(keep.sum()), hidden=list(args.hidden), total_epochs=args.epochs)
    for epoch in range(args.epochs):
        perm = torch.randperm(len(train))
        total_loss = 0.0
        for start in range(0, len(train), batch):
            idx = perm[start : start + batch]
            loss = torch.nn.functional.smooth_l1_loss(model(xt[idx]), yt[idx], beta=0.2)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss) * len(idx)
        scheduler.step()
        if epoch % 5 == 4 or epoch == args.epochs - 1:
            with torch.no_grad():
                live_pred = model(xh).numpy() * out_std + out_mean
            if linear is not None:
                live_pred = live_pred + x[holdout] @ linear
            live_err = (live_pred - y[holdout]).reshape(len(holdout), -1, 6)
            live.state["epochs"].append([epoch + 1, total_loss / len(train), float(np.abs(live_err[:, :, :3]).mean()), float(np.abs(live_err[:, :, 3:]).mean())])
            live.update()
        if (epoch + 1) % max(1, args.epochs // 5) == 0:
            with torch.no_grad():
                pred = model(xh).numpy() * out_std + out_mean
            if linear is not None:
                pred = pred + x[holdout] @ linear
            err = (pred - y[holdout]).reshape(len(holdout), -1, 6)
            print(
                f"[fit] epoch {epoch + 1}: holdout translation MAE {np.abs(err[:, :, :3]).mean():.2f} mm "
                f"(max {np.abs(err[:, :, :3]).max():.1f}), rotation MAE {np.abs(err[:, :, 3:]).mean():.2f} deg, {time.time() - started:.0f} s"
            )
    with torch.no_grad():
        pred = model(xh).numpy() * out_std + out_mean
    if linear is not None:
        pred = pred + x[holdout] @ linear
    err = (pred - y[holdout]).reshape(len(holdout), -1, 6)
    metrics = {
        "physics_linear_layer": bool(args.physics),
        "samples": int(keep.sum()),
        "holdout": int(len(holdout)),
        "translation_mae_mm": float(np.abs(err[:, :, :3]).mean()),
        "translation_max_mm": float(np.abs(err[:, :, :3]).max()),
        "rotation_mae_deg": float(np.abs(err[:, :, 3:]).mean()),
        "rotation_max_deg": float(np.abs(err[:, :, 3:]).max()),
    }
    weights = [l.weight.detach().numpy().T.astype(np.float64) for l in model if isinstance(l, torch.nn.Linear)]
    biases = [l.bias.detach().numpy().astype(np.float64) for l in model if isinstance(l, torch.nn.Linear)]
    predictor = pose_predictor.PosePredictor(
        weights, biases, in_scale, out_mean, out_std, free, arrays["body_position"], arrays["body_quaternion"], units_per_mm,
        meta={"bodies": meta["bodies"], "muscle_group_labels": meta.get("muscle_group_labels"), "hidden": list(args.hidden), "metrics": metrics, "source_package": os.path.abspath(args.package)},
        linear=linear,
    )
    predictor.save(os.path.join(args.out, "pose_predictor.npz"))
    with open(os.path.join(args.out, "pose_predictor_report.json"), "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    live.update(stage="done", metrics=metrics)
    print(f"[fit] {metrics}")


# ---------------------------------------------------------------------------
# Evaluation


def stage_eval(args):
    meta, arrays = chain_package.load_package(package_for(args))
    fast = load_addon_module("chain_solver_fast")
    predictor = pose_predictor.PosePredictor.load(os.path.join(args.out, "pose_predictor.npz"))
    labels = meta.get("muscle_group_labels") or [" ".join(map(str, g)) for g in meta["muscle_groups"]]
    solver = chain_package.build_solver(meta, arrays, gravity=(0.0, 0.0, 0.0), iterations=args.iterations, substeps=args.substeps)
    solver.warm_start = args.warm_start
    engine = fast.FastSolver(solver)
    units_per_mm = float(meta.get("units_per_mm", 0.001))
    rng = np.random.default_rng(args.seed + 999)
    activations = sample_activations(rng, labels, args.cases, args.max_active, args.mix)
    free = predictor.free_indices
    rows = []
    predict_ms = []
    for row in activations:
        truth = settle(solver, engine, arrays, row, args.max_solves, SETTLE_MM, args.momentum)
        t = time.perf_counter()
        p_pred, _q_pred = predictor.predict(row)
        predict_ms.append((time.perf_counter() - t) * 1000)
        error = np.linalg.norm(p_pred[free] - truth["positions"][free], axis=1) / units_per_mm
        # solves to settle when started from the prediction
        _reset(solver, arrays)
        predictor.apply(solver, row)
        solver.activations[:] = row
        warm_solves = args.max_solves
        last_solved = None
        for k in range(1, args.max_solves + 1):
            before = _poses_of(solver)
            engine.solve()
            solved = _poses_of(solver)
            if args.momentum > 0.0:
                previous = before if last_solved is None else last_solved
                if last_solved is not None and np.sum((solved[:, :3] - previous[:, :3]) * (solved[:, :3] - before[:, :3])) < 0.0:
                    last_solved = None
                else:
                    _push(solver, previous, solved, args.momentum)
                    last_solved = solved
            after = _poses_of(solver)
            if np.linalg.norm(after[:, :3] - before[:, :3], axis=1).max() / units_per_mm < SETTLE_MM:
                warm_solves = k
                break
        rows.append((error.mean(), error.max(), truth["solves"], warm_solves, truth["converged"]))
    rows = np.array(rows, dtype=np.float64)
    print(
        f"[eval] {args.cases} cases: prediction error mean {rows[:, 0].mean():.2f} mm, worst body median {np.median(rows[:, 1]):.2f} mm "
        f"(max {rows[:, 1].max():.1f} mm); solves to settle from neutral median {int(np.median(rows[:, 2]))}, from prediction median {int(np.median(rows[:, 3]))}; "
        f"prediction {np.median(predict_ms):.2f} ms; {100 * rows[:, 4].mean():.0f}% of cases converged"
    )


# ---------------------------------------------------------------------------


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("collect", "fit", "eval"))
    parser.add_argument("--package", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--samples", type=int, default=6000)
    parser.add_argument("--chunk", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-solves", type=int, default=1500)
    parser.add_argument("--momentum", type=float, default=MOMENTUM, help="heavy-ball factor for settling (0 = plain solves)")
    parser.add_argument("--warm-start", type=float, default=0.0, help="solver warm start (0 is stable with gravity off)")
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--substeps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden", type=int, nargs="+", default=[256, 256])
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--holdout", type=float, default=0.1)
    parser.add_argument("--max-strain", type=float, default=1.0, help="drop samples whose max ligament strain exceeds this")
    parser.add_argument("--cases", type=int, default=50)
    parser.add_argument("--physics", action="store_true", help="fixed linear superposition layer first, network learns the residual")
    parser.add_argument("--max-active", type=int, default=3, help="most muscle groups active in one sampled pattern")
    parser.add_argument("--mix", action="store_true", help="mixed menu: thirds of 1..max-active, 6..12, and dominant-plus-helpers patterns")
    parser.add_argument("--keep-move-mm", type=float, default=0.15, help="fit also uses unsettled samples still moving less than this per solve")
    args = parser.parse_args(argv)
    args.hidden = tuple(args.hidden)
    {"collect": stage_collect, "fit": stage_fit, "eval": stage_eval}[args.stage](args)


if __name__ == "__main__":
    main()
