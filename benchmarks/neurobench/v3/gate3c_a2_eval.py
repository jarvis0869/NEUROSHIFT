"""Evaluator-private fixed-budget replay; no source, privileged or secondary fits."""

from __future__ import annotations

import hashlib
import time

import numpy as np

from benchmarks.neurobench.v3.gate3c_a1_eval import r2, stat
from benchmarks.neurobench.v3.gate3c_a1_models import Case, projections
from neuroshift.v3.budgeted import BUDGETS, BudgetBroker, RidgePath, fold, pack
from neuroshift.v3.residual import IDENTITY, design, quadratic

ARMS = [f"F{k:02}" for k in BUDGETS] + [f"A{k:02}" for k in BUDGETS] + ["L10", "L20", "Q20", "U00"]
RECIPE = {
    **{f"F{k:02}": ("full", k) for k in BUDGETS},
    **{f"A{k:02}": ("affine", k) for k in BUDGETS},
    "L10": ("legacy", 10),
    "L20": ("legacy", 20),
    "Q20": ("quadratic", 20),
}


def paths(f: dict) -> dict[str, RidgePath]:
    noise = float(f["noise"])
    return dict(
        full=RidgePath.create(f["full_source"], np.full(193, 10.0), noise),
        affine=RidgePath.create(f["theta_source"], np.ones(3), noise),
        legacy=RidgePath.create(IDENTITY, np.ones(3), noise),
        quadratic=RidgePath.create(np.r_[IDENTITY, f["bq"]], np.array([1.0, 1.0, 1.0, 10.0, 10.0]), noise),
    )


def metrics(sse: np.ndarray, angles: np.ndarray, counts: np.ndarray, sy: np.ndarray, yy: np.ndarray) -> dict:
    n = int(counts.sum())
    return dict(
        r2=r2(sse.sum(0), sy.sum(0), yy.sum(0), n),
        angle=float(np.nanmean(angles)) if np.isfinite(angles).any() else None,
        count=n,
        sum_y=sy.sum(0),
        sum_yy=yy.sum(0),
    )


def run_case(c: Case, f: dict, budget_check=None) -> tuple[list[dict], dict, dict]:
    started = time.perf_counter_ns()
    _, qp = projections(f)
    features = dict(
        full=np.c_[(c.x - f["mean"]) / f["scale"], np.ones(len(c.x))],
        affine=design(c.v),
        quadratic=design(c.v, qp.transform(quadratic(c.v))),
    )
    feature_ms = (time.perf_counter_ns() - started) / 1e6
    models = paths(f)
    broker = BudgetBroker(c.trials, c.ids, c.labels.direction, c.labels.valid, c.labels.target, c.neural.cursor)
    folds = [fold(models["full"].snapshots[0], f)]
    nt = len(c.trials)
    ss = np.zeros((nt, len(ARMS), 2))
    angles = np.full((nt, len(ARMS)), np.nan)
    counts = np.zeros(nt, int)
    sums = np.zeros((nt, 2))
    squares = np.zeros((nt, 2))
    arrays: dict = dict(trials=c.trials, trial_ids=c.ids)
    events, future_pred, future_y, future_v = [], [], [], []
    query_stats: dict[str, list] = {key: [] for key in features}
    for i, (a, b) in enumerate(c.trials):
        if budget_check is not None:
            budget_check()
        pred = {}
        for arm in ARMS:
            if arm == "U00":
                pred[arm] = c.v[a:b]
                continue
            family, cap = RECIPE[arm]
            model = models[family]
            coef = model.coefficient(cap, int(a))
            if family == "full":
                w, bias = folds[min(cap, len(folds) - 1)]
                pred[arm] = c.x[a:b] @ w + bias
            else:
                pred[arm] = features["affine" if family == "legacy" else family][a:b] @ coef
        valid = c.labels.valid[a:b]
        truth = c.labels.direction[a:b][valid]
        counts[i] = len(truth)
        sums[i] = truth.sum(0)
        squares[i] = np.sum(truth**2, axis=0)
        for j, arm in enumerate(ARMS):
            output = pred[arm][valid]
            if not np.isfinite(output).all():
                raise FloatingPointError("nonfinite model output, never drop a model-failure date")
            ss[i, j] = np.sum((output - truth) ** 2, axis=0)
            if len(truth):
                cosine = np.sum(output * truth, axis=1) / np.maximum(np.linalg.norm(output, axis=1), 1e-12)
                angles[i, j] = np.degrees(np.arccos(np.clip(cosine, -1, 1))).mean()
        if i >= 100:
            future_pred.append(np.stack([pred[f"F{k:02}"][valid] for k in BUDGETS], axis=1))
            future_y.append(truth)
            future_v.append(c.v[a:b][valid])
        if (i + 1) % 5 or i >= 100:
            continue
        event, record, payload = broker.reveal(i, int(b - 1))
        record["derived_direction_sha256"] = hashlib.sha256(event.y.tobytes() + event.valid.tobytes()).hexdigest()
        events.append(record)
        for name, value in payload.items():
            arrays[f"query{len(events):02}_{name}"] = value
        for family, model in models.items():
            name = "affine" if family == "legacy" else family
            stats = model.observe(features[name][a:b], event, c.v[a:b] if family == "full" else None)
            if family != "legacy":
                query_stats[name].append(stats)
        folding = time.perf_counter_ns()
        folds.append(fold(models["full"].learner.coef, f))
        elapsed = (time.perf_counter_ns() - folding) / 1e6
        models["full"].events[-1]["fold_ms"] = elapsed
        models["full"].events[-1]["update_ms"] += elapsed
    arrays.update(
        trial_sse=ss,
        trial_angles=angles,
        target_trial_counts=counts,
        target_trial_sum=sums,
        target_trial_square=squares,
        future_prediction=np.concatenate(future_pred) if future_pred else np.empty((0, 6, 2)),
        future_y=np.concatenate(future_y) if future_y else np.empty((0, 2)),
        future_v=np.concatenate(future_v) if future_v else np.empty((0, 2)),
    )
    for family, model in models.items():
        arrays[family + "_snapshots"] = np.asarray(model.snapshots)
    bounds = [0] + [5 * k for k in range(1, len(events) + 1)] + [nt]
    arrays["interval_bounds"] = np.asarray(bounds)
    for family, x in features.items():
        target = c.labels.direction - c.v if family == "full" else c.labels.direction
        records = [
            stat(x, target, c.labels.direction, c.labels.valid, c.trials[a:b])
            for a, b in zip(bounds[:-1], bounds[1:], strict=True)
        ]
        future = records[-1] if nt > 100 else stat(x, target, c.labels.direction, c.labels.valid, c.trials[:0])
        for key in records[0]:
            values = np.asarray([s[key] for s in records])
            fv = np.asarray(future[key])
            if key == "xx":
                values, fv = pack(values), pack(fv)
            arrays[family + "_interval_" + key] = values
            arrays[family + "_future_" + key] = fv
        for key in ["xx", "xy", "count"]:
            shape = (0, x.shape[1], x.shape[1]) if key == "xx" else (0, x.shape[1], 2)
            value = (
                np.asarray([s[key] for s in query_stats[family]])
                if query_stats[family]
                else np.empty((0,) if key == "count" else shape)
            )
            arrays[family + "_query_" + key] = pack(value) if key == "xx" else value
    rows = []
    for j, arm in enumerate(ARMS):
        whole = metrics(ss[:, j], angles[:, j], counts, sums, squares)
        future = metrics(ss[100:, j], angles[100:, j], counts[100:], sums[100:], squares[100:])
        cap = 0 if arm == "U00" else RECIPE[arm][1]
        paid = events[:cap]
        cost = {
            k: sum(e[k] for e in paid)
            for k in [
                "target_scalars",
                "target_change_indices",
                "derived_label_vectors",
                "compressed_target_payload_bytes",
                "materialized_label_array_bytes",
                "duration_seconds",
            ]
        }
        base = ss[:, ARMS.index("U00")].sum(1)
        rows.append(
            dict(
                date=c.neural.date,
                arm=arm,
                queries=len(paid),
                cap=cap,
                future_r2=future["r2"],
                future_angle=future["angle"],
                future_count=future["count"],
                prequential_r2=whole["r2"],
                prequential_angle=whole["angle"],
                count=whole["count"],
                sum_y=whole["sum_y"],
                sum_yy=whole["sum_yy"],
                future_sum_y=future["sum_y"],
                future_sum_yy=future["sum_yy"],
                trial_count=nt,
                harmful_trial_share=float(np.mean((ss[:, j].sum(1) - base) / np.maximum(counts, 1) > 0)),
                future_eligible=bool(nt > 100 and future["r2"] is not None),
                label_access="paid_fixed_prefix" if cap else "no_current_targets",
                **cost,
            )
        )
    diag = dict(
        feedback=events,
        learner_events={key: m.events for key, m in models.items()},
        feature_construction_ms=feature_ms,
        excluded_trials=c.neural.excluded_trials,
        source_fits=0,
        secondary_executed=False,
        archived_privileged_refits=0,
    )
    return rows, arrays, diag
