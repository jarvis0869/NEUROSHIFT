"""Read existing A2 JSON artifacts only; summarize adverse dates and storage arithmetic."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = Path("results/v3/gate3c_a2/20261207T193634Z_restart_primary")
PREFLIGHT = Path("results/v3/gate3c_a2/20261207T193105Z_restart_preflight/preflight.json")
DATES = ["2018-01-08", "2018-01-17", "2018-06-11"]


def analyse() -> dict:
    inputs = [RUN / "rows.json", PREFLIGHT]
    rows = json.loads((ROOT / inputs[0]).read_text())
    preflight = json.loads((ROOT / PREFLIGHT).read_text())
    adverse = []
    for date in DATES:
        path = RUN / (date + "_diagnostics.json")
        inputs.append(path)
        events = json.loads((ROOT / path).read_text())["learner_events"]["full"]
        selected = {
            a: next(r for r in rows if r["date"] == date and r["arm"] == a) for a in ["F00", "F10", "F20", "H13"]
        }
        f = selected["F20"]
        n = f["future_count"]
        variance = [yy / n - (y / n) ** 2 for y, yy in zip(f["future_sum_y"], f["future_sum_yy"], strict=True)]
        adverse.append(
            dict(
                date=date,
                rows=selected,
                future_target_variance_per_axis=variance,
                max_condition=max(e["condition"] for e in events),
                max_relative_residual=max(e["relative_residual"] for e in events),
                jitter_values=sorted({e["jitter"] for e in events}),
                query_count=len(events),
                F20_minus_F10=f["future_r2"] - selected["F10"]["future_r2"],
            )
        )
    bins = sum(d["future_bins"] for d in preflight["dates"])
    trials = sum(r["trial_count"] for r in rows if r["arm"] == "F20")
    # Three memory families, five nonzero caps, plus one conditional pooled-10-history zero-current probe.
    # The self-funded zero-cap trajectories alias source-only; the probe is not a zero-cost trajectory.
    predictions = 16 * bins * 2 * 8
    coefficients = 3 * sum(k + 1 for k in [1, 2, 5, 10, 20]) * 53 * 193 * 2 * 8
    trial_metrics = 16 * trials * 10 * 8
    storage = dict(
        future_bins=bins,
        scored_trials=trials,
        new_future_prediction_bytes=predictions,
        canonical_coefficient_bytes_upper=coefficients,
        trial_metric_bytes_upper=trial_metrics,
        baseline_reproduction_bytes=4000000,
        ledger_metadata_margin_bytes=60000000,
        retained_upper_bound_bytes=predictions + coefficients + trial_metrics + 4000000 + 60000000,
        retained_ceiling_bytes=700000000,
        scratch_ceiling_bytes=100000000,
        engineering_and_reserve_bytes=200000000,
        total_ceiling_bytes=1000000000,
        old_A2_artifacts_copied_bytes=0,
        source_fits=0,
        scope="Uncompressed float64 logical bound; no storage reduction may weaken registered reconstruction.",
    )
    assert storage["retained_upper_bound_bytes"] <= storage["retained_ceiling_bytes"]
    assert storage["retained_ceiling_bytes"] + 100000000 + 200000000 == 1000000000
    panel = set(json.loads((ROOT / "configs/v3/gate3c_amendment2.json").read_text())["data"]["future_panel_dates"])
    inputs.append(Path("configs/v3/gate3c_amendment2.json"))
    cost = {}
    for name, chosen in [("common_future_44", panel), ("all_55_trajectory", {r["date"] for r in rows})]:
        cost[name] = {
            a: {
                k: sum(t[k] for t in rows if t["date"] in chosen and t["arm"] == a)
                for k in ["queries", "target_scalars", "target_change_indices", "derived_label_vectors"]
            }
            for a in ["F10", "F20"]
        }
    return dict(
        status="artifact_only_proposal_analysis",
        analysis_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        registered_schedule_costs_from_A2=cost,
        raw_recordings_opened=0,
        new_model_fits=0,
        new_memory_policies_evaluated=0,
        accepted_checkpoint="03daeebdd9f457459bd4242d8524f39457dda219",
        adverse=adverse,
        storage=storage,
        input_sha256={str(p): hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in inputs},
    )


def report(result: dict) -> str:
    text = "# Existing-artifact analysis of the three adverse F20 dates\n\n"
    text += (
        "Prepared for the Amendment 3 proposal. All observations below come from accepted A2 JSON outputs; "
        "no recording, new fit or memory experiment was used. The dates were identified before this "
        "amendment and remain in every registered panel.\n\n"
        "| Date | F00 R² | F10 R² | F20 R² | H13 R² (privileged) | F20 angle | Valid future bins |\n"
        "|---|---:|---:|---:|---:|---:|---:|\n"
    )
    for d in result["adverse"]:
        r = d["rows"]
        scores = " | ".join(f"{r[a]['future_r2']:.6f}" for a in ["F00", "F10", "F20", "H13"])
        text += f"| {d['date']} | {scores} | {r['F20']['future_angle']:.3f}° | {r['F20']['future_count']} |\n"
    text += (
        "\n| Date | Max penalized condition | Max solve residual | Future target variance, x/y |\n|---|---:|---:|---|\n"
    )
    for d in result["adverse"]:
        text += (
            f"| {d['date']} | {d['max_condition']:.3f} | {d['max_relative_residual']:.3g} | "
            f"{d['future_target_variance_per_axis']} |\n"
        )
    text += (
        "\nAll saved solves are finite, zero-jitter and below the registered numerical limits; "
        "target variances are far above the degeneracy threshold. This supplies no evidence of the "
        "archival-metadata bug causing these scores. It does not prove numerical implementation can "
        "never fail or identify the physiological cause.\n\n"
        "On both January dates, F10 and F20 have poorer R² than the source-only map while their "
        "angular errors are lower. On June 11, F20 improves angular error over F10 while worsening "
        "future R², and its whole-session R² is positive. Squared-error magnitude and angular "
        "alignment are different criteria; feedback improvement is neither monotonic nor uniform "
        "across scoring periods. The two January privileged H13 references also remain negative. "
        "H13 is positive on June 11, with different labels, timing and fitting weights. It cannot "
        "isolate a causal explanation or establish a matched-budget rescue.\n\n"
        "Possible explanations include source/current mapping shift, unrepresentative early queries, "
        "within-session change and imperfect task-direction labels. These remain hypotheses. "
        "No new decoder, gain, exclusion, regularizer or donor filter is chosen from these dates. "
        "A3 must report their full pooled/reset/recent/random comparisons alongside all other dates, "
        "including memory mass, canonical solve diagnostics, coefficient displacement, paid payload "
        "and chronological donor ages. These diagnostics cannot change a run or rescue the primary.\n"
    )
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyse()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.output / "ADVERSE_DATES.md").write_text(report(result))
    print(json.dumps(result["storage"], indent=2))


if __name__ == "__main__":
    main()
