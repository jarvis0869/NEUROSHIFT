"""Private evaluator for the registered A3 grid; labels enter only paid trial records."""

from __future__ import annotations

import hashlib
import time

import numpy as np

from benchmarks.neurobench.v3.gate3c_a1_models import Case
from benchmarks.neurobench.v3.gate3c_a2_eval import metrics
from neuroshift.v3.budgeted import BUDGETS, BudgetBroker, RidgePath, StreamingFull, fold
from neuroshift.v3.evidence import Evidence, EvidenceBank, EvidenceLearner

NEW = [f"{family}{k:02}" for family in ["P", "M", "J"] for k in BUDGETS if k] + ["Z00"]
RESET = [f"R{k:02}" for k in BUDGETS]
LIVE = RESET + NEW + ["U00_reference"]
ARMS = [f"{family}{k:02}" for family in ["R", "P", "M", "J"] for k in BUDGETS]
ARMS += ["Z00", "S00", "F20_reference", "U00_reference"]
COSTS = [
    "target_scalars",
    "target_change_indices",
    "derived_label_vectors",
    "compressed_target_payload_bytes",
    "materialized_label_array_bytes",
    "observed_cursor_bytes",
    "duration_seconds",
]


def initialize(bank: EvidenceBank, ordinal: int, frozen: dict) -> dict:
    models, histories, selections = {}, {}, {}
    for family in ["P", "M", "J"]:
        for k in BUDGETS:
            if not k:
                continue
            arm = f"{family}{k:02}"
            started = time.perf_counter_ns()
            history = bank.view(ordinal, k, family)
            selections[arm] = (time.perf_counter_ns() - started) / 1e6
            histories[arm] = [dict(date=r.meta["date"], query=r.meta["query"], digest=r.digest) for r in history]
            models[arm] = EvidenceLearner(frozen["full_source"], history, k, ordinal, bank.schema)
    return dict(
        models=models,
        histories=histories,
        selection_ms=selections,
        reset=RidgePath.create(frozen["full_source"], np.full(193, 10.0), float(frozen["noise"])),
    )


class LatencyProbe:
    """P10 causal preprocessing plus folded readout on the fixed valid-scoring-bin sample."""

    def __init__(self, case: Case, frozen: dict, coef: np.ndarray):
        self.case, self.frozen = case, frozen
        self.stream = StreamingFull(frozen, coef)
        self.cursor, self.seen = 0, 0
        self.samples: list[float] = []
        self.positions: list[int] = []
        self.maximum_difference = 0.0

    def advance(self, a: int, b: int, expected: np.ndarray, valid: np.ndarray) -> None:
        if len(self.samples) >= 10000:
            return
        for t in range(self.cursor, b):
            scoring = t >= a and bool(valid[t - a])
            timed = scoring and self.seen >= 1000
            started = time.perf_counter_ns() if timed else 0
            pred = self.stream.predict(self.case.neural.counts[t], int(self.case.neural.blocks[t]))
            if timed:
                self.samples.append((time.perf_counter_ns() - started) / 1e6)
                self.positions.append(t)
            if scoring:
                difference = float(np.max(np.abs(pred - expected[t - a])))
                self.maximum_difference = max(self.maximum_difference, difference)
                if difference > 1e-8:
                    raise AssertionError("causal P10 stream differs from the accepted batch feature pipeline")
                self.seen += 1
            self.cursor = t + 1
            if len(self.samples) >= 10000:
                break

    def update(self, coef: np.ndarray) -> None:
        self.stream.w, b = fold(coef, self.frozen)
        self.stream.theta[-1] = b


def run_case(c: Case, f: dict, bundle: dict, meta: dict, check=None) -> tuple[list[dict], dict, dict, dict]:
    if not len(c.trials):
        raise ValueError("driver must record structural empty sessions without scoring")
    started = time.perf_counter_ns()
    x = np.c_[(c.x - f["mean"]) / f["scale"], np.ones(len(c.x))]
    feature_ms = (time.perf_counter_ns() - started) / 1e6
    models, reset = bundle["models"], bundle["reset"]
    folded = {a: fold(m.coef, f) for a, m in models.items()}
    folded["Z00"] = fold(models["P10"].snapshots[0], f)
    resets = [fold(reset.snapshots[0], f)]
    probe = LatencyProbe(c, f, models["P10"].coef)
    broker = BudgetBroker(c.trials, c.ids, c.labels.direction, c.labels.valid, c.labels.target, c.neural.cursor)
    nt = len(c.trials)
    ss, angles = np.zeros((nt, len(LIVE), 2)), np.full((nt, len(LIVE)), np.nan)
    counts, sums, squares = np.zeros(nt, int), np.zeros((nt, 2)), np.zeros((nt, 2))
    events: list[dict] = []
    records: list[Evidence] = []
    raw_stats: list[dict] = []
    future, reset_future, truth_future = [], [], []
    completed_trials = 0
    try:
        for i, (left, right) in enumerate(c.trials):
            a, b = int(left), int(right)
            if check is not None:
                check()
            pred = {}
            for arm in LIVE:
                if arm == "U00_reference":
                    pred[arm] = c.v[a:b]
                elif arm in RESET:
                    k = int(arm[1:])
                    reset.coefficient(k, a)
                    w, bias = resets[min(k, len(resets) - 1)]
                    pred[arm] = c.x[a:b] @ w + bias
                else:
                    if arm != "Z00" and a <= models[arm].clock:
                        raise PermissionError("earlier prediction after feedback")
                    w, bias = folded[arm]
                    pred[arm] = c.x[a:b] @ w + bias
            valid = c.labels.valid[a:b]
            truth = c.labels.direction[a:b][valid]
            counts[i], sums[i], squares[i] = len(truth), truth.sum(0), np.sum(truth**2, axis=0)
            for j, arm in enumerate(LIVE):
                output = pred[arm][valid]
                if not np.isfinite(output).all():
                    raise FloatingPointError("nonfinite model prediction; date cannot be dropped")
                ss[i, j] = np.sum((output - truth) ** 2, axis=0)
                if len(truth):
                    cosine = np.sum(output * truth, axis=1) / np.maximum(np.linalg.norm(output, axis=1), 1e-12)
                    angles[i, j] = np.degrees(np.arccos(np.clip(cosine, -1, 1))).mean()
            completed_trials = i + 1
            probe.advance(a, b, pred["P10"], valid)
            if i >= 100:
                future.append(np.stack([pred[arm][valid] for arm in NEW], axis=1))
                reset_future.append(np.stack([pred[arm][valid] for arm in RESET], axis=1))
                truth_future.append(truth)
            if (i + 1) % 5 or i >= 100:
                continue
            event, paid, _payload = broker.reveal(i, b - 1)
            paid["derived_direction_sha256"] = hashlib.sha256(event.y.tobytes() + event.valid.tobytes()).hexdigest()
            q = len(events) + 1
            events.append(paid)
            statistics = reset.observe(x[a:b], event, c.v[a:b])
            raw_stats.append(statistics)
            current = {**meta, **paid, "query": q, "count": statistics["count"]}
            record = Evidence.create(current, statistics["xx"], statistics["xy"], float(f["noise"]))
            records.append(record)
            resets.append(fold(reset.learner.coef, f))
            for arm, model in models.items():
                if q <= model.cap:
                    model.observe(record)
                    folding = time.perf_counter_ns()
                    folded[arm] = fold(model.coef, f)
                    model.events[-1]["fold_ms"] = (time.perf_counter_ns() - folding) / 1e6
            probe.update(models["P10"].coef)
    except BaseException as exc:
        # A caller can preserve current-date partial states without a scientific retry.
        exc.a3_partial = dict(  # type: ignore[attr-defined]
            completed_queries=len(events),
            feedback=events,
            histories=bundle["histories"],
            coefficients={a: m.snapshots for a, m in models.items()},
            completed_scoring_trials=completed_trials,
            trial_sse=ss[:completed_trials],
            trial_angles=angles[:completed_trials],
        )
        raise
    arrays = dict(
        trial_sse=ss,
        trial_angles=angles,
        target_trial_counts=counts,
        target_trial_sum=sums,
        target_trial_square=squares,
        future_prediction=np.concatenate(future) if future else np.empty((0, len(NEW), 2)),
        reset_snapshots=np.asarray(reset.snapshots),
        p10_latency_ms=np.asarray(probe.samples),
        p10_latency_positions=np.asarray(probe.positions, dtype=int),
    )
    arrays.update({a + "_snapshots": np.asarray(m.snapshots) for a, m in models.items()})
    rows = []
    for j, arm in enumerate(LIVE):
        whole = metrics(ss[:, j], angles[:, j], counts, sums, squares)
        later = metrics(ss[100:, j], angles[100:, j], counts[100:], sums[100:], squares[100:])
        cap = 0 if arm in ["Z00", "U00_reference"] else int(arm[1:])
        paid_prefix = events[:cap]
        base = ss[:, LIVE.index("R10")].sum(1)
        u = ss[:, LIVE.index("U00_reference")].sum(1)
        rows.append(
            dict(
                date=c.neural.date,
                arm=arm,
                cap=cap,
                queries=len(paid_prefix),
                future_r2=later["r2"],
                future_angle=later["angle"],
                future_count=later["count"],
                prequential_r2=whole["r2"],
                prequential_angle=whole["angle"],
                count=whole["count"],
                sum_y=whole["sum_y"],
                sum_yy=whole["sum_yy"],
                future_sum_y=later["sum_y"],
                future_sum_yy=later["sum_yy"],
                trial_count=nt,
                future_eligible=bool(nt > 100 and later["r2"] is not None),
                harmful_trial_share_vs_R10=float(np.mean((ss[:, j].sum(1) - base) / np.maximum(counts, 1) > 0)),
                harmful_trial_share=float(np.mean((ss[:, j].sum(1) - u) / np.maximum(counts, 1) > 0)),
                label_access="conditional_P10_history_only"
                if arm == "Z00"
                else "paid_own_prefix"
                if cap
                else "source_only",
                **{key: sum(e[key] for e in paid_prefix) for key in COSTS},
            )
        )
    table = {r["arm"]: r for r in rows}
    for arm in ["P00", "M00", "J00", "S00"]:
        rows.append(dict(table["R00"], arm=arm))
    rows.append(dict(table["R20"], arm="F20_reference", label_access="immutable_A2_reference_reproduced"))
    diagnostics = dict(
        feedback=events,
        histories=bundle["histories"],
        selection_ms=bundle["selection_ms"],
        initialization={a: m.initial_diagnostic for a, m in models.items()},
        learner_events={a: m.events for a, m in models.items()},
        history_trace={a: m.history_trace for a, m in models.items()},
        current_trace={a: m.current_trace for a, m in models.items()},
        coefficient_displacement={a: float(np.linalg.norm(m.coef - f["full_source"])) for a, m in models.items()},
        feature_construction_ms=feature_ms,
        streaming_maximum_difference=probe.maximum_difference,
        latency_scope="first up to 10000 valid scoring bins after 1000 valid scoring-bin warmup per date",
        future_start_bin=int(c.trials[100, 0]) if nt > 100 else None,
        source_fits=0,
        excluded_trials=c.neural.excluded_trials,
    )
    temporary = dict(
        records=records,
        raw_stats=raw_stats,
        reset_future_prediction=np.concatenate(reset_future) if reset_future else np.empty((0, 6, 2)),
        future_y=np.concatenate(truth_future) if truth_future else np.empty((0, 2)),
    )
    return rows, arrays, diagnostics, temporary
