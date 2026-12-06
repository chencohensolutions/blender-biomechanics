#!/usr/bin/env python
"""Train one joint-limit network per contact pair of a chain package (runs in the .venv).

    .venv/bin/python tools/train_joint_limits.py dataset --package <dir> --out <dir> [--poses 20000]
    .venv/bin/python tools/train_joint_limits.py train   --package <dir> --out <dir> [--epochs 300]
    .venv/bin/python tools/train_joint_limits.py table   --package <dir> --out <dir>
    .venv/bin/python tools/train_joint_limits.py all     --package <dir> --out <dir>

`dataset` samples relative poses of every collision pair around its neutral pose in
three tiers (wide, regional, local), labels each with the signed clearance from the
pair's distance fields (`joint_limits.pair_clearance`), and writes
`<out>/dataset/<a>__<b>.npz`. Existing files are kept, so the stage resumes.

`train` fits a tanh MLP (9 -> 64 -> 64 -> 2) per pair in PyTorch: a Huber loss on
the clearance in millimetres (trained to the conservative target
`clearance - margin_bias`) and a binary loss on validity (clearance above
`valid_mm`). Holdout error is reported per pair and written into each network's
meta. Networks go to `<out>/joint_limits.json` + one .npz per pair, loadable in
Blender's NumPy with `joint_limits.load_bundle`.

`table` sweeps each trained network one axis at a time and prints the range of
motion per joint (flexion/extension, lateral bending, axial rotation in degrees,
and the axial compression/distraction in mm) where the predicted clearance stays
above the margin, next to the same sweep on the distance fields.
"""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _addon_import import load_addon_module  # noqa: E402

chain_package = load_addon_module("chain_package")
distance_field = load_addon_module("distance_field")
joint_limits = load_addon_module("joint_limits")

DATASET_DIR = "dataset"
LIVE_FILE = "training_live.json"


class Live:
    """Atomic JSON snapshot of the run for tools/training_dashboard.py (read-only viewers)."""

    def __init__(self, directory):
        self.path = os.path.join(directory, LIVE_FILE)
        self.state = {"tool": "joint_limits", "stage": "starting", "started": time.time(), "pairs_done": [], "epochs": []}
        os.makedirs(directory, exist_ok=True)

    def update(self, **values):
        self.state.update(values)
        self.state["updated"] = time.time()
        handle = tempfile.NamedTemporaryFile("w", dir=os.path.dirname(self.path), delete=False, encoding="utf-8")
        with handle:
            json.dump(self.state, handle)
        os.replace(handle.name, self.path)
TIERS = (
    # (fraction of poses, translation half-range mm, rotation half-range deg)
    (0.20, 15.0, 30.0),
    (0.25, 8.0, 15.0),
    (0.30, 3.0, 8.0),
    (0.25, 1.5, 4.0),  # where the interaction actually lives
)
REFINE_BAND_MM = 1.0  # refinement: poses whose predicted clearance lies within this of zero


# ---------------------------------------------------------------------------
# Package helpers


def load_pairs(package_dir, skip_bodies=()):
    """Pairs of the package; pairs touching a body in `skip_bodies` are left out."""
    meta, arrays = chain_package.load_package(package_dir)
    skip = set(skip_bodies)
    names = meta["bodies"]
    units_per_mm = float(meta.get("units_per_mm", 0.001))
    field_cache = {}
    fields = {}
    for body_index, path in meta["field_paths"].items():
        body_index = int(body_index)
        if path not in field_cache:
            with np.load(path) as data:
                field_cache[path] = distance_field.DistanceField.from_npz_dict(data)
        fields[body_index] = chain_package.CenteredField(field_cache[path], arrays["body_center"][body_index])
    rotations = joint_limits.quats_to_matrices(arrays["body_quaternion"])
    pairs = []
    for index, (a, b) in enumerate(zip(arrays["pair_a"], arrays["pair_b"])):
        a, b = int(a), int(b)
        if names[a] in skip or names[b] in skip:
            continue
        t_rel, r_rel = joint_limits.relative_pose(arrays["body_position"][a], rotations[a], arrays["body_position"][b], rotations[b])
        pairs.append(
            {
                "a": a,
                "b": b,
                "name_a": names[a],
                "name_b": names[b],
                "field_a": fields[a],
                "field_b": fields[b],
                # Whole-bone samples label clearance most completely; newer packages may
                # only carry per-pair probes near the other bone, which then stand in.
                "samples_a": arrays[f"samples_{a}"] if f"samples_{a}" in arrays else arrays[f"pair_samples_a_{index}"],
                "samples_b": arrays[f"samples_{b}"] if f"samples_{b}" in arrays else arrays[f"pair_samples_b_{index}"],
                "neutral_t": t_rel,
                "neutral_r": r_rel,
            }
        )
    return meta, pairs, units_per_mm


def pair_filename(pair):
    return f"{joint_limits._safe(pair['name_a'])}__{joint_limits._safe(pair['name_b'])}.npz"


# ---------------------------------------------------------------------------
# Dataset


def sample_offsets(count, seed, scale=None):
    """Random (translation mm, rotation vector deg) offsets in tiers, Latin-hypercube per tier.

    `scale` (6 values: tx, ty, tz, rx, ry, rz) widens each axis of every tier; 1 = the TIERS ranges.
    """
    rng = np.random.default_rng(seed)
    scale = np.ones(6) if scale is None else np.asarray(scale, dtype=np.float64)
    translations, rotations = [], []
    for fraction, t_half, r_half in TIERS:
        n = int(round(count * fraction))
        cube = np.empty((n, 6))
        for k in range(6):
            cube[:, k] = (rng.permutation(n) + rng.random(n)) / n  # stratified in each dimension
        cube = cube * 2.0 - 1.0
        translations.append(cube[:, :3] * t_half * scale[:3])
        rotations.append(cube[:, 3:] * r_half * scale[3:])
    return np.concatenate(translations), np.concatenate(rotations)


EDGE_FRACTION = 0.85  # poses beyond this share of the widest range count as "at the edge"
# ... while the other axes stay small: translations within this share of their range (a shift apart
# makes any rotation clear, so it must not count) and other rotations within EDGE_OTHER_ROT_MAX
EDGE_OTHER_TRANS_MAX = 0.25
EDGE_OTHER_ROT_MAX = 0.6
EDGE_CLEAR_LIMIT = 0.05  # more than this share of such edge poses still clear -> the limit lies outside, widen
EDGE_MIN_POSES = 10
EXPAND_FACTOR = 1.5
MAX_EXPANSIONS = 2  # rotation axes (30 -> 45 -> 68 degrees at most)
MAX_TRANSLATION_EXPANSIONS = 1  # pulling two bones apart is always clear; one widening is plenty


EDGE_PROBES = 160  # dedicated poses per axis and sign, placed at the edge of the current range


def edge_probes(scale, seed):
    """Poses at 0.95 of the widest range on one axis, the other axes small: 12 sets of EDGE_PROBES.

    Random sampling almost never lands a nearly single-axis pose at the edge, so the edge is
    probed on purpose. Returns (t_off_mm, r_off_deg, axis index per pose)."""
    rng = np.random.default_rng(seed)
    widest_t = max(tier[1] for tier in TIERS) * scale[:3]
    widest_r = max(tier[2] for tier in TIERS) * scale[3:]
    t_all, r_all, axes = [], [], []
    for k in range(6):
        for sign in (-1.0, 1.0):
            t = rng.uniform(-EDGE_OTHER_TRANS_MAX, EDGE_OTHER_TRANS_MAX, size=(EDGE_PROBES, 3)) * widest_t
            r = rng.uniform(-EDGE_OTHER_ROT_MAX * 0.6, EDGE_OTHER_ROT_MAX * 0.6, size=(EDGE_PROBES, 3)) * widest_r
            if k < 3:
                t[:, k] = sign * 0.95 * widest_t[k]
            else:
                r[:, k - 3] = sign * 0.95 * widest_r[k - 3]
            t_all.append(t)
            r_all.append(r)
            axes.append(np.full(EDGE_PROBES, k))
    return np.concatenate(t_all), np.concatenate(r_all), np.concatenate(axes)


def edge_clear_shares(t_off_mm, r_off_deg, clearance_mm, scale):
    """Per axis (tx, ty, tz, rx, ry, rz): share of poses near that axis's outer edge that are still clear.

    A high share means the bones never meet in that direction within the sampled range, so
    the network would have no boundary to learn there; the caller widens that axis.
    """
    widest_t = max(tier[1] for tier in TIERS) * scale[:3]
    widest_r = max(tier[2] for tier in TIERS) * scale[3:]
    offsets = np.concatenate([t_off_mm / widest_t, r_off_deg / widest_r], axis=1)  # -1..1
    shares = np.zeros(6)
    limits = np.array([EDGE_OTHER_TRANS_MAX] * 3 + [EDGE_OTHER_ROT_MAX] * 3)
    for k in range(6):
        mask = np.ones(6, dtype=bool)
        mask[k] = False
        others = (np.abs(offsets[:, mask]) < limits[mask]).all(axis=1)
        for sign in (-1.0, 1.0):
            edge = (sign * offsets[:, k] > EDGE_FRACTION) & others
            if edge.sum() >= EDGE_MIN_POSES:
                shares[k] = max(shares[k], float((clearance_mm[edge] > 0.0).mean()))
    return shares


def _label(pair, t_off_mm, r_off_deg, units_per_mm, seed, progress, slices):
    r_delta = joint_limits.rotation_vectors_to_matrices(np.radians(r_off_deg))
    r_rel = np.einsum("pij,jk->pik", r_delta, pair["neutral_r"])
    t_rel = pair["neutral_t"][None, :] + t_off_mm * units_per_mm
    count = len(t_off_mm)
    order = np.random.default_rng(seed + 1).permutation(count)  # mixed tiers in every slice
    clearance = np.empty(count)
    for part in np.array_split(order, max(1, slices)):
        clearance[part] = joint_limits.pair_clearance(pair["field_a"], pair["samples_a"], pair["field_b"], pair["samples_b"], t_rel[part], r_rel[part])
        if progress is not None:
            progress(part, t_off_mm, r_off_deg, clearance / units_per_mm)
    return t_rel, r_rel, clearance


def build_dataset(pair, count, units_per_mm, seed, progress=None):
    """Sample, label, and widen the range along any axis whose edge is still clear (hen's rule:
    if the freedom of movement reaches the sampled limit, expand the limit and measure again)."""
    started = time.time()
    scale = np.ones(6)
    slices = max(1, count // 4000)
    t_off_mm, r_off_deg = sample_offsets(count, seed, scale)
    t_rel, r_rel, clearance = _label(pair, t_off_mm, r_off_deg, units_per_mm, seed, progress, slices)
    expansions = []
    translation_rounds = 0
    for round_index in range(MAX_EXPANSIONS):
        # Probe the edges on purpose; the probes join the dataset too.
        t_probe, r_probe, probe_axis = edge_probes(scale, seed + 77 * (round_index + 1))
        t_rel_p, r_rel_p, clearance_p = _label(pair, t_probe, r_probe, units_per_mm, seed + 77 * (round_index + 1), None, 1)
        clear_p = clearance_p / units_per_mm > 0.0
        shares = np.array([float(clear_p[probe_axis == k].mean()) for k in range(6)])
        t_off_mm = np.concatenate([t_off_mm, t_probe])
        r_off_deg = np.concatenate([r_off_deg, r_probe])
        t_rel = np.concatenate([t_rel, t_rel_p])
        r_rel = np.concatenate([r_rel, r_rel_p])
        clearance = np.concatenate([clearance, clearance_p])
        widen = shares > EDGE_CLEAR_LIMIT
        if translation_rounds >= MAX_TRANSLATION_EXPANSIONS:
            widen[:3] = False
        if not widen.any():
            break
        if widen[:3].any():
            translation_rounds += 1
        scale = np.where(widen, scale * EXPAND_FACTOR, scale)
        expansions.append({"axes": [int(k) for k in np.flatnonzero(widen)], "edge_clear": [round(float(v), 3) for v in shares], "scale": [round(float(v), 2) for v in scale]})
        # Extra poses over the widened range (the dense tiers near neutral are already covered).
        extra = max(count // 3, 2000)
        t_more, r_more = sample_offsets(extra, seed + 1000 * (round_index + 1), scale)
        t_rel2, r_rel2, clearance2 = _label(pair, t_more, r_more, units_per_mm, seed + 1000 * (round_index + 1), progress, max(1, extra // 4000))
        t_off_mm = np.concatenate([t_off_mm, t_more])
        r_off_deg = np.concatenate([r_off_deg, r_more])
        t_rel = np.concatenate([t_rel, t_rel2])
        r_rel = np.concatenate([r_rel, r_rel2])
        clearance = np.concatenate([clearance, clearance2])
    elapsed = time.time() - started
    features = joint_limits.pose_features(t_rel / units_per_mm, r_rel)
    neutral = joint_limits.pair_clearance(
        pair["field_a"], pair["samples_a"], pair["field_b"], pair["samples_b"], pair["neutral_t"][None], pair["neutral_r"][None]
    )[0]
    return {
        "features": features.astype(np.float64),
        "clearance_mm": (clearance / units_per_mm).astype(np.float64),
        "neutral_clearance_mm": np.array(neutral / units_per_mm),
        "range_scale": scale,
        "range_mm": np.array(max(tier[1] for tier in TIERS)) * scale[:3],
        "range_deg": np.array(max(tier[2] for tier in TIERS)) * scale[3:],
        "expansions": np.array(json.dumps(expansions)),
        "t_off_mm": t_off_mm,
        "r_off_deg": r_off_deg,
        "neutral_t": pair["neutral_t"],
        "neutral_r": pair["neutral_r"],
        "seconds": np.array(elapsed),
    }


def refine_dataset(pair, data, network, count, units_per_mm, seed):
    """Extra poses near the contact boundary: jitter the dataset's near-zero poses, keep the ones the
    network predicts within REFINE_BAND_MM of zero, label them exactly, append."""
    rng = np.random.default_rng(seed)
    near = np.flatnonzero(np.abs(data["clearance_mm"]) < 2.0)
    if near.size == 0:
        return data, 0
    picks = rng.choice(near, size=count * 3, replace=True)
    t_off = data["t_off_mm"][picks] + rng.normal(scale=0.5, size=(picks.size, 3))
    r_off = data["r_off_deg"][picks] + rng.normal(scale=1.0, size=(picks.size, 3))
    r_rel = np.einsum("pij,jk->pik", joint_limits.rotation_vectors_to_matrices(np.radians(r_off)), data["neutral_r"])
    t_rel = data["neutral_t"][None, :] + t_off * units_per_mm
    features = joint_limits.pose_features(t_rel / units_per_mm, r_rel)
    predicted = network.clearance(features)
    keep = np.flatnonzero(np.abs(predicted) < REFINE_BAND_MM)[:count]
    if keep.size == 0:
        return data, 0
    clearance = joint_limits.pair_clearance(pair["field_a"], pair["samples_a"], pair["field_b"], pair["samples_b"], t_rel[keep], r_rel[keep])
    data = dict(data)
    data["features"] = np.concatenate([data["features"], features[keep]])
    data["clearance_mm"] = np.concatenate([data["clearance_mm"], clearance / units_per_mm])
    data["t_off_mm"] = np.concatenate([data["t_off_mm"], t_off[keep]])
    data["r_off_deg"] = np.concatenate([data["r_off_deg"], r_off[keep]])
    return data, int(keep.size)


def stage_dataset(args, live=None):
    meta, pairs, units_per_mm = load_pairs(args.package, args.skip_bodies)
    out_dir = os.path.join(args.out, DATASET_DIR)
    os.makedirs(out_dir, exist_ok=True)
    live = live or Live(args.out)
    for index, pair in enumerate(pairs):
        path = os.path.join(out_dir, pair_filename(pair))
        live.update(stage="dataset", pair=f"{pair['name_a']} / {pair['name_b']}", pair_index=index, pair_total=len(pairs), poses=args.poses)
        if os.path.exists(path) and not args.force:
            print(f"[dataset] {pair['name_a']} / {pair['name_b']}: exists, skipped")
            continue
        measured = []

        def progress(part, t_off_mm, r_off_deg, clearance_mm, _measured=measured):
            # Up to ~2,000 points of the cloud so far: flexion, bending, twist, 3 shifts, clearance.
            take = part[:: max(1, len(part) * slices_hint // 2000)] if (slices_hint := max(1, args.poses // 4000)) else part
            _measured.extend(np.column_stack([r_off_deg[take], t_off_mm[take], clearance_mm[take]]).round(2).tolist())
            live.update(measured=_measured[-2000:], measured_count=int(len(_measured) * max(1, len(part) * slices_hint // 2000)))

        data = build_dataset(pair, args.poses, units_per_mm, seed=args.seed + index, progress=progress)
        np.savez_compressed(path, **data)
        c = data["clearance_mm"]
        rng_deg = data["range_deg"]
        rng_mm = data["range_mm"]
        print(
            f"[dataset] {pair['name_a']} / {pair['name_b']}: {len(c)} poses in {float(data['seconds']):.1f} s, "
            f"clearance {c.min():.1f} .. {c.max():.1f} mm, {100 * (c > 0).mean():.0f}% clear, "
            f"neutral {float(data['neutral_clearance_mm']):.2f} mm, range +/-{rng_deg.max():.0f} deg / {rng_mm.max():.0f} mm "
            f"({len(json.loads(str(data['expansions'])))} expansions)"
        )
        live.update(range_deg=[round(float(v), 1) for v in rng_deg], range_mm=[round(float(v), 1) for v in rng_mm], expansions=len(json.loads(str(data["expansions"]))))


# ---------------------------------------------------------------------------
# Training


def _torch():
    try:
        import torch  # noqa: WPS433
    except ImportError as error:  # pragma: no cover
        raise SystemExit("PyTorch is required for training: install requirements-neural.txt into the .venv") from error
    return torch


def train_pair(data, args, device, progress=None):
    torch = _torch()
    features = data["features"]
    clearance = data["clearance_mm"] - args.margin_bias
    valid = (data["clearance_mm"] > args.valid_mm).astype(np.float64)
    count = len(features)
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(count)
    holdout = order[: max(1, int(count * args.holdout))]
    train = order[len(holdout) :]
    in_mean = features[train].mean(axis=0)
    in_std = features[train].std(axis=0) + 1e-6
    out_mean = float(clearance[train].mean())
    out_std = float(clearance[train].std() + 1e-6)

    def tensor(values):
        return torch.tensor(values, dtype=torch.float32, device=device)

    x_train = tensor((features[train] - in_mean) / in_std)
    y_train = tensor((clearance[train] - out_mean) / out_std)
    v_train = tensor(valid[train])
    x_hold = tensor((features[holdout] - in_mean) / in_std)

    sizes = (joint_limits.FEATURE_COUNT, *args.hidden, 2)
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers.append(torch.nn.Linear(a, b))
        layers.append(torch.nn.Tanh())
    layers.pop()  # linear output
    model = torch.nn.Sequential(*layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    bce = torch.nn.BCEWithLogitsLoss()
    batch = min(args.batch, len(train))
    # Poses near contact matter most: weight by closeness to zero clearance.
    weight = torch.exp(-torch.abs(tensor(clearance[train])) / 5.0) * 2.0 + 1.0
    for epoch in range(args.epochs):
        permutation = torch.randperm(len(train), device=device)
        total_loss = 0.0
        for start in range(0, len(train), batch):
            idx = permutation[start : start + batch]
            out = model(x_train[idx])
            per_pose = torch.nn.functional.smooth_l1_loss(out[:, 0], y_train[idx], reduction="none", beta=0.5 / out_std)
            loss_c = torch.mean(weight[idx] * per_pose)
            loss_v = bce(out[:, 1], v_train[idx])
            loss = loss_c + 0.2 * loss_v
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss) * len(idx)
        scheduler.step()
        if progress is not None and (epoch % 5 == 4 or epoch == args.epochs - 1):
            with torch.no_grad():
                hold_mm = model(x_hold)[:, 0].cpu().numpy() * out_std + out_mean
            progress(epoch + 1, total_loss / len(train), float(np.abs(hold_mm - clearance[holdout]).mean()))
    model.eval()
    with torch.no_grad():
        pred = model(x_hold).cpu().numpy()
    pred_mm = pred[:, 0] * out_std + out_mean
    error = pred_mm - clearance[holdout]
    near = np.abs(clearance[holdout]) < 5.0
    metrics = {
        "holdout_count": int(len(holdout)),
        "mae_mm": float(np.abs(error).mean()),
        "rmse_mm": float(np.sqrt((error**2).mean())),
        "max_abs_mm": float(np.abs(error).max()),
        "mae_near_contact_mm": float(np.abs(error[near]).mean()) if near.any() else None,
        "validity_accuracy": float(((pred[:, 1] > 0) == (valid[holdout] > 0.5)).mean()),
        "unsafe_rate": float(((pred_mm > 0.0) & (data["clearance_mm"][holdout] <= 0.0)).mean()),
    }
    weights = [layer.weight.detach().cpu().numpy().T.astype(np.float64) for layer in model if isinstance(layer, torch.nn.Linear)]
    biases = [layer.bias.detach().cpu().numpy().astype(np.float64) for layer in model if isinstance(layer, torch.nn.Linear)]
    network = joint_limits.LimitNetwork(weights, biases, in_mean, in_std, out_mean, out_std)
    return network, metrics


def stage_train(args, live=None):
    torch = _torch()
    device = "cpu"
    if args.device == "auto":
        device = "mps" if torch.backends.mps.is_available() and args.hidden[0] >= 256 else "cpu"
    elif args.device != "cpu":
        device = args.device
    meta, pairs, units_per_mm = load_pairs(args.package, args.skip_bodies)
    live = live or Live(args.out)
    networks = {}
    report = []
    for pair_index, pair in enumerate(pairs):
        path = os.path.join(args.out, DATASET_DIR, pair_filename(pair))
        if not os.path.exists(path):
            print(f"[train] {pair['name_a']} / {pair['name_b']}: no dataset, run `dataset` first")
            continue
        network_path = os.path.join(args.out, pair_filename(pair))
        if os.path.exists(network_path) and not args.retrain:
            network = joint_limits.LimitNetwork.load(network_path)
            networks[(pair["name_a"], pair["name_b"])] = network
            metrics = network.meta.get("metrics", {})
            report.append((pair["name_a"], pair["name_b"], metrics))
            live.state["pairs_done"].append({"pair": f"{pair['name_a']} / {pair['name_b']}", **{k: metrics.get(k) for k in ("mae_mm", "max_abs_mm", "unsafe_rate")}})
            print(f"[train] {pair['name_a']} / {pair['name_b']}: already trained, kept")
            continue
        with np.load(path) as handle:
            data = {key: handle[key] for key in handle.files}
        started = time.time()
        label = f"{pair['name_a']} / {pair['name_b']}"
        live.update(stage="train", pair=label, pair_index=pair_index, pair_total=len(pairs), epochs=[], refine_round=0, poses=int(len(data["features"])))

        def progress(epoch, loss, hold_mae):
            live.state["epochs"].append([epoch, loss, hold_mae])
            live.update()

        network, metrics = train_pair(data, args, device, progress)
        added_total = 0
        for _round in range(args.refine_rounds):
            data, added = refine_dataset(pair, data, network, args.refine_poses, units_per_mm, seed=args.seed + 17 * _round)
            added_total += added
            if added == 0:
                break
            live.update(refine_round=_round + 1, epochs=[], poses=int(len(data["features"])))
            network, metrics = train_pair(data, args, device, progress)
        if added_total:
            np.savez_compressed(path, **data)  # keep the refined poses for the next run
            metrics["refined_poses"] = added_total
        network.meta = {
            "pair": [pair["name_a"], pair["name_b"]],
            "poses": int(len(data["features"])),
            "margin_bias_mm": args.margin_bias,
            "valid_mm": args.valid_mm,
            "hidden": list(args.hidden),
            "epochs": args.epochs,
            "metrics": metrics,
            "neutral_clearance_mm": float(data["neutral_clearance_mm"]) if "neutral_clearance_mm" in data else None,
            # The solver's margin for this pair must stay below the neutral clearance or
            # the limit would push the bones apart at rest.
            "suggested_margin_mm": float(min(args.margin_mm, max(float(data["neutral_clearance_mm"]) - args.margin_bias - 0.3, 0.0)))
            if "neutral_clearance_mm" in data
            else args.margin_mm,
            "range_deg": [float(v) for v in data["range_deg"]] if "range_deg" in data else None,
            "range_mm": [float(v) for v in data["range_mm"]] if "range_mm" in data else None,
            "neutral_t": [float(v) for v in data["neutral_t"]],
            "neutral_r": [[float(v) for v in row] for row in data["neutral_r"]],
            "trained_seconds": time.time() - started,
        }
        networks[(pair["name_a"], pair["name_b"])] = network
        network.save(network_path)  # keep every finished pair; a crash or a restart resumes here
        report.append((pair["name_a"], pair["name_b"], metrics))
        live.state["pairs_done"].append({"pair": label, "mae_mm": metrics["mae_mm"], "max_abs_mm": metrics["max_abs_mm"], "unsafe_rate": metrics["unsafe_rate"]})
        live.update()
        print(
            f"[train] {pair['name_a']} / {pair['name_b']}: holdout MAE {metrics['mae_mm']:.3f} mm "
            f"(near contact {metrics['mae_near_contact_mm']:.3f}), max {metrics['max_abs_mm']:.2f} mm, "
            f"unsafe {100 * metrics['unsafe_rate']:.2f}%, {time.time() - started:.0f} s on {device}"
        )
    joint_limits.save_bundle(args.out, networks, units_per_mm, source_package=os.path.abspath(args.package))
    with open(os.path.join(args.out, "training_report.json"), "w", encoding="utf-8") as handle:
        json.dump([{"a": a, "b": b, **m} for a, b, m in report], handle, indent=2)
    live.update(stage="done", pair=None)
    print(f"[train] wrote {len(networks)} networks to {args.out}")


# ---------------------------------------------------------------------------
# Range-of-motion table


AXES = (
    ("flexion / extension", np.array([1.0, 0.0, 0.0]), "deg"),
    ("lateral bending", np.array([0.0, 1.0, 0.0]), "deg"),
    ("axial rotation", np.array([0.0, 0.0, 1.0]), "deg"),
    ("compression / distraction", np.array([0.0, 0.0, 1.0]), "mm"),
)


def sweep_limit(evaluate, pair, units_per_mm, axis, unit, margin_mm, maximum=90.0, step=0.25):
    """Largest +/- excursion along one axis with clearance above the margin (exact sweep, no bisection)."""
    values = np.arange(step, maximum + step, step)
    results = []
    for sign in (-1.0, 1.0):
        if unit == "deg":
            r_rel = np.einsum("pij,jk->pik", joint_limits.rotation_vectors_to_matrices(np.radians(sign * values[:, None] * axis)), pair["neutral_r"])
            t_rel = np.repeat(pair["neutral_t"][None], len(values), axis=0)
        else:
            r_rel = np.repeat(pair["neutral_r"][None], len(values), axis=0)
            t_rel = pair["neutral_t"][None] + sign * values[:, None] * axis * units_per_mm
        clearance = evaluate(t_rel, r_rel)
        blocked = np.flatnonzero(clearance < margin_mm)
        results.append(sign * (values[blocked[0]] if blocked.size else maximum))
    return results


def stage_table(args):
    meta, pairs, units_per_mm = load_pairs(args.package)
    _manifest, networks = joint_limits.load_bundle(args.out)
    print(
        f"Range of motion per joint: rotation of the upper bone about its centre, in A's axes (x, y, z), until the clearance "
        f"drops below each pair's margin (at most {args.margin_mm} mm, below the neutral clearance). network | distance fields"
    )
    header = " | ".join(f"{name:>26}" for name, _axis, _unit in AXES)
    print(f"{'joint':>16} | {'margin':>6} | {header}")
    for pair in pairs:
        key = (pair["name_a"], pair["name_b"])
        if key not in networks:
            continue
        network = networks[key]
        margin_mm = float(network.meta.get("suggested_margin_mm", args.margin_mm))

        def by_network(t_rel, r_rel):
            return network.clearance(joint_limits.pose_features(t_rel / units_per_mm, r_rel))

        def by_fields(t_rel, r_rel):
            return joint_limits.pair_clearance(pair["field_a"], pair["samples_a"], pair["field_b"], pair["samples_b"], t_rel, r_rel) / units_per_mm

        cells = []
        for _name, axis, unit in AXES:
            lo_n, hi_n = sweep_limit(by_network, pair, units_per_mm, axis, unit, margin_mm)
            lo_f, hi_f = sweep_limit(by_fields, pair, units_per_mm, axis, unit, margin_mm)
            cells.append(f"{lo_n:+5.1f}/{hi_n:+5.1f} | {lo_f:+5.1f}/{hi_f:+5.1f}")
        print(f"{pair['name_a'] + '-' + pair['name_b']:>16} | {margin_mm:6.2f} | " + " | ".join(f"{cell:>26}" for cell in cells))


# ---------------------------------------------------------------------------


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("dataset", "train", "table", "all"))
    parser.add_argument("--package", required=True, help="chain package directory (chain.json + chain.npz)")
    parser.add_argument("--out", required=True, help="output directory for datasets and networks")
    parser.add_argument("--poses", type=int, default=60000, help="poses per pair in the dataset")
    parser.add_argument("--refine-rounds", type=int, default=2, help="boundary refinement rounds after the first fit (0 to skip)")
    parser.add_argument("--refine-poses", type=int, default=8000, help="near-boundary poses added per refinement round")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true", help="rebuild datasets that already exist")
    parser.add_argument("--retrain", action="store_true", help="retrain pairs whose network file already exists")
    parser.add_argument("--skip-bodies", nargs="*", default=[], help="leave out every pair that touches one of these bodies")
    parser.add_argument("--hidden", type=int, nargs="+", default=list(joint_limits.DEFAULT_HIDDEN))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--holdout", type=float, default=0.1)
    parser.add_argument(
        "--margin-bias",
        type=float,
        default=0.0,
        help="mm subtracted from labels; 0 by default, conservatism comes from the per-pair solver margin instead",
    )
    parser.add_argument("--valid-mm", type=float, default=0.5, help="clearance above which a pose counts as valid")
    parser.add_argument("--margin-mm", type=float, default=joint_limits.DEFAULT_MARGIN_MM, help="margin for the ROM table")
    parser.add_argument("--device", default="auto", help="cpu, mps, cuda or auto")
    args = parser.parse_args(argv)
    args.hidden = tuple(args.hidden)
    live = Live(args.out)
    if args.stage in ("dataset", "all"):
        stage_dataset(args, live)
    if args.stage in ("train", "all"):
        stage_train(args, live)
    if args.stage in ("table", "all"):
        stage_table(args)


if __name__ == "__main__":
    main()
