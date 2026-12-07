"""Primary-only replay and evaluator statistics. No memory or verification stage."""

from __future__ import annotations

import numpy as np

from benchmarks.neurobench.v3.gate3c_a1_models import Case, feature_families, priors, reference_predictions
from neuroshift.v3.residual import PrimaryBroker, TrialRidge

ARMS = [f"P{i:02}" for i in range(1, 15)]


def r2(sse: np.ndarray, sy: np.ndarray, yy: np.ndarray, count: int) -> float | None:
    if count < 2:
        return None
    denominator = yy - sy**2 / count
    if np.any(denominator <= 1e-10):
        return None
    return float(np.mean(1 - sse / denominator))


def summary(pred: np.ndarray, y: np.ndarray, valid: np.ndarray, trials: np.ndarray) -> dict:
    trial_sse, trial_angles, counts = [], [], []
    sums, squares = np.zeros(2), np.zeros(2)
    for a, b in trials:
        ok = valid[a:b]
        truth, output = y[a:b][ok], pred[a:b][ok]
        if not np.isfinite(output).all():
            raise FloatingPointError("nonfinite primary predictions")
        trial_sse.append(np.sum((output - truth) ** 2, axis=0))
        counts.append(len(truth))
        sums += truth.sum(0)
        squares += np.sum(truth**2, axis=0)
        cosine = np.sum(output * truth, axis=1) / np.maximum(np.linalg.norm(output, axis=1), 1e-12)
        trial_angles.append(float(np.degrees(np.arccos(np.clip(cosine, -1, 1))).mean()) if len(truth) else None)
    sse = np.asarray(trial_sse).reshape(-1, 2)
    angles = [a for a in trial_angles if a is not None]
    return dict(
        r2=r2(sse.sum(0), sums, squares, sum(counts)),
        angle=float(np.mean(angles)) if angles else None,
        mse=float(sse.sum() / (2 * sum(counts))) if sum(counts) else None,
        count=sum(counts),
        sum_y=sums,
        sum_yy=squares,
        trial_sse=sse,
        trial_angles=trial_angles,
        trial_counts=counts,
    )


def stat(x: np.ndarray, error_target: np.ndarray, y: np.ndarray, valid: np.ndarray, trials: np.ndarray) -> dict:
    if len(trials):
        indices = np.concatenate([np.arange(a, b) for a, b in trials])
        indices = indices[valid[indices]]
    else:
        indices = np.array([], dtype=int)
    xx, yy, truth = x[indices], error_target[indices], y[indices]
    return dict(
        xx=xx.T @ xx,
        xy=xx.T @ yy,
        residual_yy=np.sum(yy**2, axis=0),
        sum_y=truth.sum(0),
        yy=np.sum(truth**2, axis=0),
        count=len(indices),
    )


def suff_sse(coef: np.ndarray, xx: np.ndarray, xy: np.ndarray, yy: np.ndarray) -> np.ndarray:
    return np.sum(coef * (xx @ coef), axis=0) - 2 * np.sum(coef * xy, axis=0) + yy


def run_case(c: Case, frozen: dict) -> tuple[dict, dict, dict]:
    features = feature_families(c, frozen)
    settings = priors(frozen)
    learners = {arm: TrialRidge(m, penalty, float(frozen["noise"])) for arm, (_, m, penalty) in settings.items()}
    broker = PrimaryBroker(c.trials, c.ids, c.labels.direction, c.labels.valid, c.labels.target)
    prediction, reference_diag = reference_predictions(c, frozen)
    for arm in learners:
        prediction[arm] = np.empty_like(c.v)
    prediction["P05"] = features["neural"] @ settings["P01"][1]
    prediction["P06"] = c.v + features["full"] @ frozen["full_source"]
    snapshots = {arm: [model.coef.copy()] for arm, model in learners.items()}
    query_stats: dict[str, list] = {family: [] for family in features}
    events = []
    risk, energy = [], []
    for i, (a, b) in enumerate(c.trials):
        for arm, model in learners.items():
            family = settings[arm][0]
            pred = model.predict(features[family][a:b], int(a))
            prediction[arm][a:b] = pred + c.v[a:b] if arm == "P07" else pred
        phi = features["neural"][a:b]
        covariance = np.linalg.solve(learners["P01"].precision, np.eye(5))
        risk.append(float(frozen["noise"] * (1 + np.trace(covariance @ (phi.T @ phi)) / (b - a))))
        energy.append(float(np.mean(np.sum(c.v[a:b] ** 2, axis=1))))
        if (i + 1) % 5 or i >= 50:
            continue
        event = broker.reveal(i, int(b - 1))
        events.append(
            dict(
                trial_id=event.trial_id,
                index=i,
                start=event.start,
                end=event.end,
                available=event.available,
                effective_after=int(b - 1),
                target_scalars=event.target_scalars,
                target_change_indices=event.target_change_indices,
                derived_label_vectors=int(event.valid.sum()),
            )
        )
        saved_families = set()
        for arm, model in learners.items():
            family = settings[arm][0]
            s = model.observe(features[family][a:b], event, int(b - 1), c.v[a:b] if arm == "P07" else None)
            snapshots[arm].append(model.coef.copy())
            if family not in saved_families:
                query_stats[family].append(s)
                saved_families.add(family)
    whole, future = {}, {}
    future_trials = c.trials[100:] if len(events) == 10 else c.trials[:0]
    arrays: dict = dict(trials=c.trials, trial_ids=c.ids, risk=np.asarray(risk), movement_energy=np.asarray(energy))
    for arm in ARMS:
        whole[arm] = summary(prediction[arm], c.labels.direction, c.labels.valid, c.trials)
        future[arm] = summary(prediction[arm], c.labels.direction, c.labels.valid, future_trials)
        arrays[arm + "_trial_sse"] = whole[arm]["trial_sse"]
        arrays[arm + "_trial_angles"] = np.asarray([np.nan if a is None else a for a in whole[arm]["trial_angles"]])
    # Store complete candidate future predictions/targets for independent angular reconstruction.
    indices = np.concatenate([np.arange(a, b) for a, b in future_trials]) if len(future_trials) else np.array([], int)
    indices = indices[c.labels.valid[indices]]
    arrays["candidate_future_prediction"] = prediction["P01"][indices]
    arrays["candidate_future_y"] = c.labels.direction[indices]
    arrays["candidate_future_trial_counts"] = np.array(future["P01"]["trial_counts"])
    arrays["target_trial_counts"] = np.array(whole["P01"]["trial_counts"])
    for arm, coef in snapshots.items():
        arrays[arm + "_snapshots"] = np.asarray(coef)
    # Canonical score intervals align exactly with coefficient updates; the final
    # interval includes every trial after the tenth query, without caching per-trial full Grams.
    bounds = [0] + [5 * k for k in range(1, len(events) + 1)] + [len(c.trials)]
    for family, x in features.items():
        target = c.labels.direction - c.v if family == "full" else c.labels.direction
        records = [
            stat(x, target, c.labels.direction, c.labels.valid, c.trials[a:b])
            for a, b in zip(bounds[:-1], bounds[1:], strict=True)
        ]
        fs = stat(x, target, c.labels.direction, c.labels.valid, future_trials)
        for key in records[0]:
            arrays[family + "_interval_" + key] = np.asarray([s[key] for s in records])
            arrays[family + "_future_" + key] = np.asarray(fs[key])
        for key in ["xx", "xy", "count"]:
            shape = (0, x.shape[1], x.shape[1]) if key == "xx" else (0, x.shape[1], 2)
            arrays[family + "_query_" + key] = (
                np.asarray([s[key] for s in query_stats[family]])
                if query_stats[family]
                else np.empty((0,) if key == "count" else shape)
            )
    # Saved raw aggregate terms provide separate checks for reference-only models.
    for arm in [a for a in ARMS if a not in learners and a not in ["P05", "P06"]]:
        arrays[arm + "_reference_future_sse"] = np.asarray(future[arm]["trial_sse"]).sum(0)
    rows = {}
    base_sse = whole["P08"]["trial_sse"].sum(1)
    for arm in ARMS:
        w, f = whole[arm], future[arm]
        counts = np.asarray(w["trial_counts"])
        harm = (w["trial_sse"].sum(1) - base_sse) / np.maximum(counts, 1)
        rows[arm] = dict(
            date=c.neural.date,
            arm=arm,
            queries=len(events) if arm in learners else 0,
            prequential_r2=w["r2"],
            future_r2=f["r2"],
            future_angle=f["angle"],
            prequential_angle=w["angle"],
            future_count=f["count"],
            count=w["count"],
            trial_count=len(c.trials),
            harmful_trial_share=float(np.mean(harm > 0)),
            sum_y=w["sum_y"],
            sum_yy=w["sum_yy"],
            future_sum_y=f["sum_y"],
            future_sum_yy=f["sum_yy"],
            future_eligible=bool(len(events) == 10 and len(c.trials) > 100 and f["r2"] is not None),
            label_access="first_block_privileged"
            if arm in ["P12", "P13"]
            else "ten_paid_queries"
            if arm in learners
            else "no_current_target_queries",
        )
    diagnostics = dict(
        reference=reference_diag,
        learner_events={a: m.events for a, m in learners.items()},
        candidate_clipping_fraction=float(np.mean(np.abs(features["neural"][:, 3:]) >= 8)),
        query_ids=[e["trial_id"] for e in events],
        feedback=events,
        excluded_trials=c.neural.excluded_trials,
        residual_gain=float(np.linalg.norm(learners["P01"].coef[3:])),
        secondary_executed=False,
    )
    return rows, arrays, diagnostics
