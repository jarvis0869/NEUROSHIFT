"""Registered A3 conjunction and artifact-only reconstruction, with no policy promotion."""

from __future__ import annotations

import argparse
import csv
import json
import signal
import subprocess
import traceback
from datetime import date as calendar_date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks.neurobench.v3.gate3c_a1_report import absolute, interval
from benchmarks.neurobench.v3.gate3c_a3 import BASE, CONTRACT, OLD, ROOT, Budget, verify_contract
from benchmarks.neurobench.v3.gate3c_a3_audit import audit_run
from benchmarks.neurobench.v3.gate3c_a3_eval import ARMS, COSTS
from neuroshift.telemetry.record import environment, git_state, new_run_dir, write_json


def paired(values: list | np.ndarray) -> dict:
    v = np.asarray(values, dtype=float)
    return dict(mean=float(v.mean()), iid_CI=interval(v, "iid"), block5_CI=interval(v, "block5"))


def evaluate(rows: list[dict], cfg: dict, latency: dict, completed: bool) -> dict:
    t: dict = {}
    for row in rows:
        t.setdefault(row["date"], {})[row["arm"]] = row
    dates, whole = cfg["data"]["future_panel_dates"], cfg["data"]["whole_panel_dates"]
    actual = [d for d in cfg["data"]["assessment_dates"] if d in t and t[d]["R20"]["future_eligible"]]
    actual_whole = [d for d in cfg["data"]["assessment_dates"] if d in t and t[d]["R20"]["queries"] >= 10]
    valid = all(
        d in t and all(t[d][a]["future_r2"] is not None and t[d][a]["future_angle"] is not None for a in ARMS)
        for d in dates
    )
    valid = valid and all(d in t and all(t[d][a]["prequential_r2"] is not None for a in ARMS) for d in whole)
    if not completed or actual != dates or actual_whole != whole or len(dates) < 30 or not valid:
        return dict(
            status="unevaluable",
            primary="P10",
            reason="incomplete run, fixed panel or required-score mismatch",
            dates=actual,
            whole_dates=actual_whole,
            owner_review_required=True,
            retry_authorized=False,
        )
    levels = {a: absolute(t, t, a, dates, whole, dict(primary=dict(absolute=cfg["absolute"]))) for a in ARMS}
    ni: dict = {
        "future_R2": paired([t[d]["P10"]["future_r2"] - t[d]["F20_reference"]["future_r2"] for d in dates]),
        "angle": paired([t[d]["P10"]["future_angle"] - t[d]["F20_reference"]["future_angle"] for d in dates]),
        "whole_R2": paired([t[d]["P10"]["prequential_r2"] - t[d]["F20_reference"]["prequential_r2"] for d in whole]),
    }
    bounds = cfg["noninferiority"]
    ni["passed"] = all(
        ni["future_R2"][m + "_CI"][0] > bounds["future_R2_CI_lower_strictly_greater_than"]
        and ni["whole_R2"][m + "_CI"][0] > bounds["whole_R2_CI_lower_strictly_greater_than"]
        and ni["angle"][m + "_CI"][1] < bounds["angle_difference_CI_upper_strictly_less_than_degrees"]
        for m in ["iid", "block5"]
    )
    delta = np.array([t[d]["P10"]["future_r2"] - t[d]["R10"]["future_r2"] for d in dates])
    added = paired(delta)
    added["passed"] = added["mean"] >= cfg["added_value"]["future_mean_R2_gain_min"] and all(
        added[m + "_CI"][0] > 0 for m in ["iid", "block5"]
    )
    h = cfg["harmful_transfer"]
    flags = delta < h["harm_date_if_R2_difference_less_than"]
    harm = paired(flags)
    harm.update(
        worst_difference=float(delta.min()),
        adverse_dates=[dict(date=d, delta=float(v)) for d, v in zip(dates, delta, strict=True) if v < -0.02],
    )
    harm["passed"] = bool(
        harm["mean"] <= h["harm_date_fraction_max"]
        and harm["worst_difference"] >= h["worst_date_R2_difference_min"]
        and all(harm[m + "_CI"][1] <= h["harm_fraction_CI_upper_max"] for m in ["iid", "block5"])
    )
    reduction: dict = {}
    for panel, chosen in [
        ("common_future_44", dates),
        ("all_55_acquisition_trajectory", cfg["data"]["assessment_dates"]),
    ]:
        totals = {
            a: {k: sum(t[d][a][k] for d in chosen if d in t) for k in ["queries", "target_scalars"]}
            for a in ["P10", "R20"]
        }
        reduction[panel] = dict(
            totals=totals, **{k + "_ratio": totals["P10"][k] / totals["R20"][k] for k in ["queries", "target_scalars"]}
        )
    source_scalars = 3294
    current = reduction["all_55_acquisition_trajectory"]["totals"]
    reduction["source_plus_trajectory_scalar_ratio"] = (source_scalars + current["P10"]["target_scalars"]) / (
        source_scalars + current["R20"]["target_scalars"]
    )
    reduction["passed"] = (
        reduction["common_future_44"]["queries_ratio"] == cfg["feedback_reduction"]["common_future_queries_exact_ratio"]
        and all(
            reduction[p]["queries_ratio"] <= cfg["feedback_reduction"]["post_source_query_ratio_max"]
            and reduction[p]["target_scalars_ratio"] <= cfg["feedback_reduction"]["post_source_target_scalar_ratio_max"]
            for p in ["common_future_44", "all_55_acquisition_trajectory"]
        )
        and reduction["source_plus_trajectory_scalar_ratio"]
        < cfg["feedback_reduction"]["source_plus_trajectory_scalar_ratio_strictly_less_than"]
    )
    computational = bool(latency["inherited_source_p95_ms"] < 1 and latency["P10_DEV_p95_ms"] < 1)
    criteria = dict(
        absolute=levels["P10"]["passed"],
        noninferiority=ni["passed"],
        added_value=added["passed"],
        feedback_reduction=reduction["passed"],
        harmful_transfer=harm["passed"],
        computational=computational,
        exact_panels_and_coverage=True,
    )
    return dict(
        status="passed" if all(criteria.values()) else "failed",
        primary="P10",
        criteria=criteria,
        dates=dates,
        whole_dates=whole,
        absolute=levels,
        noninferiority=ni,
        added_value=added,
        harmful_transfer=harm,
        feedback_reduction=reduction,
        latency=latency,
        default_decoding_foundation="F20 at 03daeeb remains accepted",
        diagnostic_rescue=False,
        owner_review_required=True,
        further_experiments_authorized=False,
        scope="familiar one-participant DEV, real neural recordings with simulated task-target feedback; no autonomous-intention or clinical claim",
    )


def accounting(run: Path, cfg: dict) -> tuple[dict, dict]:
    rows = json.loads((run / "rows.json").read_text())
    table = {d: {r["arm"]: r for r in rows if r["date"] == d} for d in cfg["data"]["assessment_dates"]}
    earlier: list[dict] = []
    records: dict[tuple, dict] = {}
    ledger: list[dict] = []
    latencies: list[float] = []
    timing: dict[str, list] = {}
    max_condition = 0.0
    for date in cfg["data"]["assessment_dates"]:
        if not table[date]:
            continue
        diag = json.loads((run / (date + "_diagnostics.json")).read_text())
        current = json.loads((run / (date + "_evidence.json")).read_text())
        with np.load(run / (date + ".npz"), allow_pickle=False) as archive:
            latencies.extend(archive["p10_latency_ms"].tolist())
        for arm in ARMS:
            row = table[date][arm]
            historical_cap = (
                10 if arm == "Z00" else int(arm[1:]) if arm[0] in "RPMJ" else 20 if arm == "F20_reference" else 0
            )
            acquired = [r for r in earlier if r["query"] <= historical_cap]
            actual_arm = "P10" if arm == "Z00" else arm
            used_refs = diag["histories"].get(actual_arm, [])
            used = [records[r["date"], r["query"]] for r in used_refs]
            paid = current[: row["queries"]]
            ages = [(calendar_date.fromisoformat(date) - calendar_date.fromisoformat(r["date"])).days for r in used]
            age_summary = dict(minimum=min(ages), median=float(np.median(ages)), maximum=max(ages)) if ages else None
            recency = None
            if paid and diag.get("future_start_bin") is not None:
                recency = int(diag["future_start_bin"] - paid[-1]["available"])
            cost = lambda values: {key: sum(r[key] for r in values) for key in COSTS}  # noqa: E731
            ledger.append(
                dict(
                    date=date,
                    arm=arm,
                    current_queries=len(paid),
                    historical_acquired_queries=len(acquired),
                    historical_used_queries=len(used),
                    current_cost=cost(paid),
                    historical_acquired_cost=cost(acquired),
                    historical_used_cost=cost(used),
                    conditional_not_zero_query_policy=arm == "Z00",
                    historical_used_age_days=age_summary,
                    previous_acquired_date_gap_days=(
                        calendar_date.fromisoformat(date) - calendar_date.fromisoformat(acquired[-1]["date"])
                    ).days
                    if acquired
                    else None,
                    last_current_feedback_bin=paid[-1]["available"] if paid else None,
                    current_feedback_to_common_future_bins=recency,
                )
            )
        for arm, event_list in diag["learner_events"].items():
            max_condition = max(
                max_condition,
                diag["initialization"][arm]["condition"],
                max((e["condition"] for e in event_list), default=0),
            )
            for e in event_list:
                for key in ["solve_update_ms", "fold_ms"]:
                    timing.setdefault(key, []).append(e[key])
        timing.setdefault("initialization_ms", []).extend(
            v["initialization_ms"] for v in diag["initialization"].values()
        )
        timing.setdefault("selection_ms", []).extend(diag["selection_ms"].values())
        for r in current:
            assert (date, r["query"]) not in records
            records[date, r["query"]] = r
        earlier.extend(current)
    source = json.loads((ROOT / cfg["frozen_source"]["source_label_cost_ledger"]).read_text())
    source_count = sum(s["union_target_scalars"] for s in source)
    assert source_count == 3294
    source_latency_path = ROOT / cfg["latency"]["accepted_source_evidence"]
    source_latency = json.loads(source_latency_path.read_text())
    numeric = dict(
        inherited_source_p95_ms=source_latency["p95_ms"],
        P10_DEV_timed_bins=len(latencies),
        P10_DEV_p50_ms=float(np.quantile(latencies, 0.5)) if latencies else float("inf"),
        P10_DEV_p95_ms=float(np.quantile(latencies, 0.95)) if latencies else float("inf"),
        P10_DEV_p99_ms=float(np.quantile(latencies, 0.99)) if latencies else float("inf"),
        maximum_condition=max_condition,
        zero_jitter=True,
        timing={
            key: dict(
                count=len(v),
                p50_ms=float(np.quantile(v, 0.5)),
                p95_ms=float(np.quantile(v, 0.95)),
                p99_ms=float(np.quantile(v, 0.99)),
            )
            for key, v in timing.items()
            if v
        },
        latency_scope="Includes causal P10 preprocessing and folded prediction only; update, history selection/initialization and I/O separate",
    )
    policy_totals = {}
    for family in ["R", "P", "M", "J"]:
        for cap in [0, 1, 2, 5, 10, 20]:
            selected = [r for r in earlier if r["query"] <= cap]
            policy_totals[f"{family}{cap:02}"] = dict(
                queries=len(selected),
                **{key: sum(r[key] for r in selected) for key in COSTS},
                source_target_scalars_once=source_count,
                total_source_plus_trajectory_scalars=source_count + sum(r["target_scalars"] for r in selected),
            )
    return dict(
        scope="Per-policy simulated feedback cost; no actual human acquisition. Historical columns are cumulative views, not additive new purchases across dates.",
        current_and_history_by_date=ledger,
        self_funded_trajectory_totals=policy_totals,
        experiment_unique_paid_union=len(earlier),
        events=earlier,
        source_supervision=source,
        source_supervision_once=dict(
            target_scalars=source_count, derived_vectors=sum(s["union_label_vectors"] for s in source)
        ),
        Z00="P10 funded historical bank, zero current reveals; not a self-sustaining zero-query trajectory",
        prior_A1_A2_exposure="All A3 acquisition identities already appeared in A2; no first-acquisition claim. Prior A2 failed-run repeated deliveries remain separate historical execution costs.",
        privileged_H12_H13="not used as donors or teachers; scalar/index totals remain unknown",
        U00_reference_scope="Archival contextual base-map control, less additional source supervision; not a full-prior matched cost control.",
        source_fits=0,
    ), numeric


def analyse(run: Path, out: Path, cfg: dict, old: Path = OLD) -> dict:
    rows = json.loads((run / "rows.json").read_text())
    complete = json.loads((run / "status.json").read_text())["status"] == "completed"
    with np.load(ROOT / cfg["frozen_source"]["path"], allow_pickle=False) as archive:
        frozen = {k: archive[k] for k in archive.files}
    if complete:
        audit = audit_run(run, old, cfg, frozen)
        write_json(out / "independent_audit.json", audit)
        costs, timing = accounting(run, cfg)
        write_json(out / "feedback_accounting.json", costs)
        write_json(out / "numerical_latency.json", timing)
    else:
        timing = {}
        write_json(
            out / "independent_audit.json",
            dict(status="incomplete_primary", new_source_fits=0, raw_recordings_opened=0),
        )
    gate = evaluate(rows, cfg, timing, complete)
    write_json(out / "gate.json", gate)
    fields = list(rows[0]) if rows else ["date", "arm"]
    with (out / "session_comparisons.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    text = f"# Gate 3C Amendment 3 registered primary\n\nP10 verdict: **{gate['status']}**. F20 at 03daeeb remains the accepted decoding foundation. No favorable diagnostic policy is selected.\n\n"
    if gate["status"] != "unevaluable":
        text += "| Arm | Mean future R² | Median | Positive fraction | Angle degrees | Whole R² | Absolute floor |\n|---|---:|---:|---:|---:|---:|---|\n"
        for arm, value in gate["absolute"].items():
            text += f"| {arm} | {value['mean_R2']:.6f} | {value['median_R2']:.6f} | {value['fraction_positive']:.3f} | {value['mean_angle']:.3f} | {value['whole_mean_R2']:.6f} | {value['passed']} |\n"
        text += "\n| Registered primary requirement | Passed |\n|---|---|\n"
        for key, passed in gate["criteria"].items():
            text += f"| {key} | {passed} |\n"
        text += "\n| P10 minus F20 | Mean | IID 95% | Block-five 95% |\n|---|---:|---|---|\n"
        for key in ["future_R2", "angle", "whole_R2"]:
            p = gate["noninferiority"][key]
            text += f"| {key} | {p['mean']:.6f} | {p['iid_CI']} | {p['block5_CI']} |\n"
        text += f"\nAdded value over reset R10: {gate['added_value']}. Harmful transfer: {gate['harmful_transfer']}. Feedback-cost criteria: {gate['feedback_reduction']}.\n"
        text += f"\nIndependent reconstruction: {audit['total_checks']} checks; maximum coefficient difference {audit['maximum_coefficient_difference']:.6g}, maximum metric difference {audit['maximum_metric_difference']:.6g}. Every historical view, paid prefix and new coefficient is reconstructed. Full future R² and angles are rebuilt from saved predictions; whole R² from shared score moments. Whole angles remain descriptive saved per-trial summaries.\n"
        text += "\nAll three previously adverse F20 dates remain with full weight. Complete date/arm scores, target moments, harmful-trial shares and current costs are in session_comparisons.csv. Historical used/acquired/source costs and conditional Z00 funding are in feedback_accounting.json. No history posterior, source likelihood or duplicate acquisition was added as new data.\n"
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        caps = [0, 1, 2, 5, 10, 20]
        for family, label in [("R", "Reset"), ("P", "Pooled"), ("M", "Most recent"), ("J", "Random")]:
            y = [gate["absolute"][f"{family}{k:02}"]["mean_R2"] for k in caps]
            axes[0].plot(caps, y, marker="o", label=label)
            x = [costs["self_funded_trajectory_totals"][f"{family}{k:02}"]["target_scalars"] for k in caps]
            axes[1].plot(x, y, marker="o", label=label)
        for ax in axes:
            ax.axhline(0.2, color="black", ls="--", label="Registered mean floor")
            ax.set_ylabel("Mean common-future R²")
            ax.legend()
        axes[0].set_xlabel("Current and historical per-date query cap")
        axes[1].set_xlabel("Total longitudinal post-source target scalars")
        fig.suptitle("PRI-T familiar DEV: real recordings, simulated feedback; no policy selection")
        fig.tight_layout()
        fig.savefig(out / "learning_curves.png", dpi=160)
        plt.close(fig)
    text += "\nThe fixed 44-date future and 52-date whole panels include cold start and every adverse date. This is repeated one-participant DEV replay, not independent validation, human-intention verification, reliable autonomous correction or clinical evidence. Budget curves are diagnostic, and both history and current cost vary. All original absolute and transfer thresholds remain unchanged.\n\nStop for owner review; no retuning, weighting, forgetting, alternative selection, protected data, hardware or external submission.\n"
    (out / "REPORT.md").write_text(text)
    return gate


def require_committed_run(run: Path, root: Path = ROOT) -> None:
    relative = run.relative_to(root)
    tracked = set(subprocess.check_output(["git", "ls-files", "--", str(relative)], cwd=root, text=True).splitlines())
    actual = {str(p.relative_to(root)) for p in run.rglob("*") if p.is_file()}
    if not actual or not actual.issubset(tracked):
        raise RuntimeError("commit every raw-run artifact before independent analysis")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    cfg, _contract = verify_contract()
    run = args.run.resolve()
    if not run.is_relative_to(BASE.resolve()) or not run.name.endswith("_primary"):
        raise PermissionError("not the approved A3 primary")
    if list(BASE.glob("*_analysis")):
        raise RuntimeError("analysis already attempted; preserve and stop")
    require_committed_run(run)
    out = new_run_dir(BASE, "analysis")
    budget = Budget(1000)
    write_json(out / "environment.json", dict(git=git_state(ROOT), environment=environment(), contract=str(CONTRACT)))
    try:
        with threadpool_limits(limits=1):
            gate = analyse(run, out, cfg)
        write_json(
            out / "status.json", dict(status="completed", primary_status=gate["status"], owner_review_required=True)
        )
    except BaseException as exc:
        write_json(out / "status.json", dict(status="failed", error=str(exc), traceback=traceback.format_exc()))
        raise
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
        write_json(out / "resources.json", dict(stage="analysis", **budget.record()))
        print(out)


if __name__ == "__main__":
    main()
