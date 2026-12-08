"""Descriptive A3 artifact analysis only. No learners, recording loaders or new predictions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import resource
import time
from datetime import date as day
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigvalsh
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from neuroshift.telemetry.record import environment, git_state, new_run_dir, write_json

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/v3/transferability_artifact_analysis.json"
BUDGETS = [0, 1, 2, 5, 10, 20]
LIVE = [f"R{k:02}" for k in BUDGETS]
LIVE += [f"{f}{k:02}" for f in ["P", "M", "J"] for k in BUDGETS if k] + ["Z00", "U00_reference"]


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            value.update(block)
    return value.hexdigest()


class Reader:
    """Closed allowlist of committed artifacts; rejects a path before any filesystem access."""

    def __init__(self, root: Path, allowed: dict[str, str], array_keys: dict[str, list[str]]):
        if any(not p.startswith("results/") or ".." in Path(p).parts for p in allowed):
            raise PermissionError("only explicitly listed result artifacts")
        self.root, self.allowed, self.array_keys = root, allowed, array_keys
        self.reads: dict[str, dict] = {}

    def path(self, name: str) -> Path:
        if name not in self.allowed:
            raise PermissionError("unregistered artifact; no recording access")
        path = self.root / name
        if name not in self.reads:
            actual = digest(path)
            if actual != self.allowed[name]:
                raise ValueError("accepted artifact hash changed")
            self.reads[name] = dict(sha256=actual, array_keys=[])
        return path

    def json(self, name: str):
        return json.loads(self.path(name).read_text())

    def arrays(self, name: str, keys: list[str]) -> dict:
        if name not in self.array_keys or not set(keys).issubset(self.array_keys[name]):
            raise PermissionError("unregistered array; no future-label or recording reads")
        with np.load(self.path(name), allow_pickle=False) as archive:
            result = {k: archive[k] for k in keys}
        self.reads[name]["array_keys"] = sorted(set(self.reads[name]["array_keys"]) | set(keys))
        return result


def unpack(vector: np.ndarray, width: int) -> np.ndarray:
    result = np.zeros((*vector.shape[:-1], width, width))
    i, j = np.triu_indices(width)
    result[..., i, j] = vector
    result[..., j, i] = vector
    return result


def moments(gram: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    mass = gram[-1, -1]
    if mass <= 0:
        return None
    mean = gram[:-1, -1] / mass
    return mean, gram[:-1, :-1] / mass - np.outer(mean, mean)


def distribution_difference(a: np.ndarray, b: np.ndarray) -> tuple[float | None, float | None]:
    aa, bb = moments(a), moments(b)
    if aa is None or bb is None:
        return None, None
    ma, ca = aa
    mb, cb = bb
    denominator = (np.linalg.norm(ca) + np.linalg.norm(cb)) / 2
    return float(np.linalg.norm(ma - mb) / np.sqrt(len(ma))), (
        float(np.linalg.norm(ca - cb) / denominator) if denominator else 0.0
    )


def sensitivity(history: np.ndarray, current: np.ndarray) -> dict:
    # Eigenvalues only, not a new coefficient fit. These are response-operator
    # diagnostics under fixed data design, not probabilities or effective labels.
    values = eigvalsh(history, 10 * np.eye(len(history)) + current, check_finite=True)
    if values.min() < -1e-8:
        raise FloatingPointError("historical curvature is not positive semidefinite")
    values = np.maximum(values, 0)
    return dict(
        generalized_history_eigen_min=float(values.min()),
        generalized_history_eigen_median=float(np.median(values)),
        generalized_history_eigen_max=float(values.max()),
        mean_reset_relative_cross_response=float(np.mean(1 / (1 + values))),
        minimum_reset_relative_cross_response=float(1 / (1 + values.max())),
    )


def prediction_disagreement(delta: np.ndarray, gram: np.ndarray) -> float | None:
    if gram[-1, -1] <= 0:
        return None
    return float(np.sum(delta * (gram @ delta)) / (2 * gram[-1, -1]))


def paid_prequential(sse: np.ndarray, counts: np.ndarray, feedback: list[dict]) -> tuple[list[dict], float | None]:
    result = []
    for q, event in enumerate(feedback[:10], 1):
        index = event["index"]
        assert index == 5 * q - 1
        count = int(counts[index])
        gain = (
            float((sse[index, LIVE.index("R10")] - sse[index, LIVE.index("P10")]).sum() / (2 * count))
            if count
            else None
        )
        result.append(dict(query=q, trial_index=index, valid_bins=count, pre_reveal_MSE_gain=gain))
    valid = [r["pre_reveal_MSE_gain"] for r in result if r["pre_reveal_MSE_gain"] is not None]
    return result, float(np.mean(valid)) if valid else None


def association(rows: list[dict], predictor: str, outcome: str) -> dict:
    selected = [r for r in rows if r.get(predictor) is not None and r.get(outcome) is not None]
    x = np.array([r[predictor] for r in selected], dtype=float)
    y = np.array([r[outcome] for r in selected], dtype=float)
    rho = float(spearmanr(x, y).statistic) if len(set(x)) > 1 and len(set(y)) > 1 else None
    return dict(
        descriptor=predictor,
        outcome=outcome,
        n=len(selected),
        spearman=rho,
        scope="Descriptive, dependent familiar DEV; no predictor fit, p-value, threshold search or policy.",
    )


def csv_write(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def relative_residual(left: np.ndarray, right: np.ndarray) -> float:
    # A unit floor makes the exact zero-history identity well-defined.
    return float(np.linalg.norm(left - right) / max(np.linalg.norm(right), 1.0))


def analyse(cfg: dict, reader: Reader, out: Path) -> dict:
    run, old = cfg["A3_primary"], cfg["A2_primary"]
    frozen = reader.arrays(cfg["source_model"], ["full_source", "noise"])
    prior, noise = frozen["full_source"], float(frozen["noise"])
    width = len(prior)
    table = {(r["date"], r["arm"]): r for r in reader.json(run + "/rows.json")}
    gate = reader.json(cfg["A3_analysis"] + "/gate.json")
    assert gate["status"] == "failed" and gate["primary"] == "P10"
    history, cross = np.zeros((width, width)), np.zeros_like(prior)
    registry: list[dict] = []
    donor_days: list[dict] = []
    rows: list[dict] = []
    pairs: list[dict] = []
    paid: list[dict] = []
    equation_residual = 0.0
    for ordinal, date in enumerate(cfg["dates"]):
        if (date, "P10") not in table:
            rows.append(dict(date=date, ordinal=ordinal, status="registered_empty", historical_records=len(registry)))
            continue
        diag = reader.json(run + "/" + date + "_diagnostics.json")
        actual = diag["histories"]["P10"]
        assert actual == [dict(date=x["date"], query=x["query"], digest=x["digest"]) for x in registry]
        assert all(x["date"] < date and x["query"] <= 10 for x in actual)
        a = reader.arrays(
            run + "/" + date + ".npz", ["reset_snapshots", "P10_snapshots", "trial_sse", "target_trial_counts"]
        )
        b = reader.arrays(old + "/" + date + ".npz", ["full_query_xx", "full_query_xy", "full_query_count"])
        nqueries = min(10, len(b["full_query_count"]))
        counts = b["full_query_count"][:nqueries]
        grams = unpack(b["full_query_xx"][:nqueries], width)
        crosses = b["full_query_xy"][:nqueries].copy()
        for i, n in enumerate(counts):
            grams[i] = grams[i] / (n * noise) if n else 0
            crosses[i] = crosses[i] / (n * noise) if n else 0
        current, current_cross = grams.sum(0), crosses.sum(0)
        reset, pooled, historical = a["reset_snapshots"][nqueries], a["P10_snapshots"][-1], a["P10_snapshots"][0]
        ar = 10 * np.eye(width) + current
        for left, right in [
            (ar @ reset, 10 * prior + current_cross),
            ((10 * np.eye(width) + history) @ historical, 10 * prior + cross),
            ((ar + history) @ pooled, 10 * prior + current_cross + cross),
            ((ar + history) @ (pooled - reset), cross - history @ reset),
        ]:
            equation_residual = max(equation_residual, relative_residual(left, right))
            np.testing.assert_allclose(left, right, rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(np.trace(history), diag["history_trace"]["P10"], rtol=1e-12)
        np.testing.assert_allclose(np.trace(current), diag["current_trace"]["P10"], rtol=1e-12)
        mean_shift, cov_shift = distribution_difference(history, current)
        ages = [(day.fromisoformat(date) - day.fromisoformat(r["date"])).days for r in registry]
        events, query_gain = paid_prequential(a["trial_sse"], a["target_trial_counts"], diag["feedback"])
        paid.extend(dict(date=date, **x) for x in events)
        sse_future = a["trial_sse"][100:, LIVE.index("R10")].sum()
        sse_future -= a["trial_sse"][100:, LIVE.index("P10")].sum()
        nfuture = int(a["target_trial_counts"][100:].sum())
        p, r = table[date, "P10"], table[date, "R10"]
        eligible = date in gate["dates"]
        if eligible:
            assert nfuture == p["future_count"] == r["future_count"]
        row = dict(
            date=date,
            ordinal=ordinal,
            status="scored",
            common_future_eligible=eligible,
            historical_records=len(registry),
            current_queries=nqueries,
            current_target_scalars=p["target_scalars"],
            history_trace=float(np.trace(history)),
            current_trace=float(np.trace(current)),
            history_to_current_trace_ratio=float(np.trace(history) / np.trace(current)),
            prior_trace=10 * width,
            median_donor_age_days=float(np.median(ages)) if ages else None,
            mean_donor_age_days=float(np.mean(ages)) if ages else None,
            maximum_donor_age_days=max(ages) if ages else None,
            paid_prefix_mean_RMS_shift=mean_shift,
            paid_prefix_covariance_relative_shift=cov_shift,
            historical_reset_coefficient_distance=float(np.linalg.norm(historical - reset)),
            historical_reset_paid_prediction_MSE=prediction_disagreement(historical - reset, current),
            pooled_reset_coefficient_distance=float(np.linalg.norm(pooled - reset)),
            pooled_reset_paid_prediction_MSE=prediction_disagreement(pooled - reset, current),
            paid_prequential_MSE_gain=query_gain,
            future_MSE_gain=float(sse_future / (2 * nfuture)) if eligible else None,
            future_R2_gain=p["future_r2"] - r["future_r2"] if eligible else None,
            P10_future_R2=p["future_r2"] if eligible else None,
            R10_future_R2=r["future_r2"] if eligible else None,
            F20_future_R2=table[date, "R20"]["future_r2"] if eligible else None,
            **sensitivity(history, current),
        )
        rows.append(row)
        for donor in donor_days:
            mshift, cshift = distribution_difference(donor["gram"], current)
            pairs.append(
                dict(
                    current_date=date,
                    donor_date=donor["date"],
                    age_days=(day.fromisoformat(date) - day.fromisoformat(donor["date"])).days,
                    donor_queries=donor["queries"],
                    current_queries=nqueries,
                    paid_prefix_mean_RMS_shift=mshift,
                    paid_prefix_covariance_relative_shift=cshift,
                    coefficient_distance=float(np.linalg.norm(donor["coef"] - reset)),
                    current_paid_prediction_MSE=prediction_disagreement(donor["coef"] - reset, current),
                    donor_specific_transfer_utility_measured=False,
                )
            )
        # Publish only the real current paid prefix after all date diagnostics.
        evidence = reader.json(run + "/" + date + "_evidence.json")[:nqueries]
        registry.extend(evidence)
        history += current
        cross += current_cross
        donor_days.append(dict(date=date, queries=nqueries, gram=current, coef=reset))
    csv_write(out / "dates.csv", rows)
    csv_write(out / "donor_pairs.csv", pairs)
    csv_write(out / "paid_prequential_losses.csv", paid)
    future = [r for r in rows if r.get("common_future_eligible")]
    assert [r["date"] for r in future] == gate["dates"]
    descriptors = cfg["descriptive_association_fields"]
    correlations = [association(future, x, y) for x in descriptors for y in ["future_R2_gain", "future_MSE_gain"]]
    donor_correlations = [
        association(pairs, "age_days", y)
        for y in [
            "coefficient_distance",
            "current_paid_prediction_MSE",
            "paid_prefix_mean_RMS_shift",
            "paid_prefix_covariance_relative_shift",
        ]
    ]
    contingency = {
        str((past, later)): sum(
            (r["paid_prequential_MSE_gain"] > 0) == past and (r["future_MSE_gain"] > 0) == later for r in future
        )
        for past in [False, True]
        for later in [False, True]
    }
    summary = dict(
        status="completed_artifact_only",
        accepted_negative_checkpoint=cfg["accepted_checkpoint"],
        accepted_foundation="F20 at 03daeeb",
        new_primary_or_replacement=False,
        recording_reads=0,
        new_model_fits=0,
        new_predictions=0,
        policy_replays=0,
        parameter_searches=0,
        new_experimental_families=0,
        dates=len(rows),
        scored_dates=len(donor_days),
        future_dates=len(future),
        donor_pairs=len(pairs),
        P10_acquisition_prefix_records=len(registry),
        maximum_relative_equation_residual=equation_residual,
        descriptors=correlations,
        donor_age_associations=donor_correlations,
        paid_prefix_positive_vs_future_positive_MSE=contingency,
        all_scored_descriptor_ranges={
            key: dict(minimum=min(v), median=float(np.median(v)), maximum=max(v), n=len(v))
            for key in descriptors + ["mean_reset_relative_cross_response", "minimum_reset_relative_cross_response"]
            if (v := [r[key] for r in rows if r.get(key) is not None])
        },
        last_scored_date=rows[-1],
        original_primary_status=gate["status"],
        fundamental_limit=(
            "Unrestricted future concept shift is unidentifiable; "
            "finite failures do not prove PRI-T has no usable transfer information."
        ),
        observation_scope=cfg["measurement_limits"],
    )
    write_json(out / "summary.json", summary)
    write_json(out / "input_reads.json", reader.reads)
    plot(rows, out)
    return summary


def plot(rows: list[dict], out: Path) -> None:
    scored = [r for r in rows if r["status"] == "scored"]
    future = [r for r in rows if r.get("common_future_eligible")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes[0, 0].plot([r["ordinal"] for r in scored], [r["history_to_current_trace_ratio"] for r in scored], ".-")
    axes[0, 0].set(xlabel="Original DEV date ordinal", ylabel="Historical / current precision trace")
    axes[0, 1].plot([r["ordinal"] for r in scored], [r["mean_reset_relative_cross_response"] for r in scored], ".-")
    axes[0, 1].set(xlabel="Original DEV date ordinal", ylabel="Mean relative cross-term response")
    for ax, field, label in [
        (axes[1, 0], "historical_reset_paid_prediction_MSE", "History/reset disagreement on paid prefix"),
        (axes[1, 1], "paid_prequential_MSE_gain", "Recorded prequential paid-trial MSE gain"),
    ]:
        ax.scatter([r[field] for r in future], [r["future_R2_gain"] for r in future])
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set(xlabel=label, ylabel="P10 minus R10 future R²")
    fig.suptitle("Stored A3 DEV artifacts: descriptive only, one participant, simulated task feedback")
    fig.tight_layout()
    fig.savefig(out / "descriptive_diagnostics.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    state = git_state(ROOT)
    if state["dirty"]:
        raise RuntimeError("commit artifact-analysis code/configuration first")
    out = new_run_dir(ROOT / "results/v3/transferability", "artifact_analysis")
    started = time.monotonic()
    before = resource.getrusage(resource.RUSAGE_SELF)
    write_json(out / "environment.json", dict(environment=environment(), git=state, config=cfg))
    with threadpool_limits(limits=1):
        analyse(cfg, Reader(ROOT, cfg["allowed_artifacts"], cfg["allowed_array_keys"]), out)
    after = resource.getrusage(resource.RUSAGE_SELF)
    cpu = after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    assert cpu < cfg["analysis_CPU_ceiling"] and size < cfg["output_byte_ceiling"]
    write_json(
        out / "resources.json",
        dict(
            cpu_seconds=cpu,
            wall_seconds=time.monotonic() - started,
            output_bytes_snapshot=size,
            raw_recording_reads=0,
            new_fits=0,
            prior_A3_ledger_unchanged=True,
        ),
    )
    print(out)


if __name__ == "__main__":
    main()
