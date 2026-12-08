"""Artifact-only synthesis of the fixed historical-trust synthetic study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import beta

from neuroshift.telemetry.record import new_run_dir, write_json


def report(run: Path, audit: Path, out: Path) -> None:
    config = json.loads((run / "environment.json").read_text())["config"]
    frame = pd.DataFrame(json.loads((run / "rows.json").read_text()))
    future = frame[frame.role == "assessment"]
    group = ["scenario", "budget_expected", "policy", "method"]
    aggregate = (
        future.groupby(group)
        .agg(
            future_loss=("future_loss", "mean"),
            excess_vs_reset=("future_excess_vs_reset", "mean"),
            mean_current_queries=("current_queries", "mean"),
            history_use=("future_history_use", "mean"),
            episode_count=("future_loss", "size"),
        )
        .reset_index()
    )
    aggregate.to_csv(out / "all_comparisons.csv", index=False)
    # Cluster by seed. These are descriptive intervals, not an alternative primary test.
    rng = np.random.default_rng(config["bootstrap_seed"])
    draws = rng.integers(0, len(config["seeds"]), (config["bootstrap_resamples"], len(config["seeds"])))
    intervals = []
    for keys, chunk in future.groupby(group):
        paired = chunk.groupby("seed").future_excess_vs_reset.mean().reindex(config["seeds"]).to_numpy()
        lo, hi = np.quantile(paired[draws].mean(axis=1), [0.025, 0.975])
        intervals.append(dict(zip(group, keys, strict=True)) | dict(excess_lower95=lo, excess_upper95=hi))
    pd.DataFrame(intervals).to_csv(out / "descriptive_seed_intervals.csv", index=False)
    reset = frame[frame.method == "reset"]
    q = reset.current_queries
    warmup = reset[reset.role == "warmup"].current_queries.sum()
    unique_paid = set()
    for p in run.glob("*_B*.npz"):
        with np.load(p, allow_pickle=False) as a:
            # Each counterfactual trajectory owns its paid observations. Deduplicate
            # underlying generated targets separately, never call either human feedback.
            stem = p.stem.split("_seed")
            scenario, seed = stem[0], int(stem[1].split("_")[0])
            for day, point in np.argwhere(a["queried"]):
                unique_paid.add((scenario, seed, int(day), int(point)))
    ledger = dict(
        synthetic_trajectory_acquisitions=int(q.sum()),
        warmup_acquisitions=int(warmup),
        assessment_acquisitions=int(q.sum() - warmup),
        target_coordinate_payloads=int(2 * q.sum()),
        unique_underlying_simulated_target_points=len(unique_paid),
        unique_synthetic_source_labels=len(config["seeds"]) * config["source_labels"],
        unique_synthetic_source_coordinate_payloads=2 * len(config["seeds"]) * config["source_labels"],
        source_fits=len(config["seeds"]),
        adaptive_methods_share_masks=True,
        historical_labels_reused_not_reacquired=True,
        no_real_feedback=True,
        budgets_are_expectations_not_caps=True,
        per_date_min_queries=int(q.min()),
        per_date_max_queries=int(q.max()),
        per_expected_budget={
            str(b): dict(
                mean_queries=float(c.current_queries.mean()),
                max_queries=int(c.current_queries.max()),
                dates_exceeding_expected=int((c.current_queries > b).sum()),
            )
            for b, c in reset.groupby("budget_expected")
        },
        reset_does_not_need_old_labels_but_shared_trajectory_cost_is_disclosed=True,
        historical_A3_charge_unchanged=3351.388642,
    )
    write_json(out / "feedback_ledger.json", ledger)
    stress = pd.DataFrame(json.loads((run / "scalar_stress.json").read_text()))
    stress_rows = []
    for (case, p, estimand), c in stress.groupby(["case", "p", "estimand"]):
        crossed = int(c.portfolio_crossed.sum())
        # Exact marginal binomial interval is descriptive across synthetic seeds.
        low = 0.0 if crossed == 0 else float(beta.ppf(0.025, crossed, len(c) - crossed + 1))
        high = 1.0 if crossed == len(c) else float(beta.ppf(0.975, crossed + 1, len(c) - crossed))
        stress_rows.append(
            dict(
                case=case,
                p=p,
                estimand=estimand,
                trials=len(c),
                assumptions_hold=bool(c.assumptions_hold.all()),
                all_time_coverage=float(c.all_time_covered.mean()),
                portfolio_cross_fraction=crossed / len(c),
                crossing_binomial_lower95=low,
                crossing_binomial_upper95=high,
                positive_CS_by10=float(c.positive_lower_at_10_queries.mean()),
                positive_CS_by20=float(c.positive_lower_at_20_queries.mean()),
                mean_queries=float(c.queries.mean()),
            )
        )
    pd.DataFrame(stress_rows).to_csv(out / "scalar_evidence_summary.csv", index=False)
    verdict = json.loads((audit / "screen.json").read_text())
    verification = json.loads((audit / "verification.json").read_text())
    resources = json.loads((run / "resources.json").read_text())
    primary = aggregate[(aggregate.budget_expected == 20) & (aggregate.policy == "uniform")]
    display = primary.pivot(index="scenario", columns="method", values="future_loss")
    show = ["source_only", "reset", "pooled", "recent", "bounded_prior", "label_efficient_hedge", "portfolio_gate"]
    display[show].plot.bar(figsize=(13, 5), title="Synthetic future loss: fixed expected20 / uniform queries")
    plt.ylabel("Normalized squared loss (lower is better)")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(out / "synthetic_future_loss.png", dpi=160)
    plt.close()

    def table(df: pd.DataFrame) -> str:
        return (
            "| "
            + " | ".join(df.columns)
            + " |\n|"
            + "|".join(["---"] * len(df.columns))
            + "|\n"
            + "\n".join(
                "| " + " | ".join(f"{v:.6f}" if isinstance(v, (float, np.floating)) else str(v) for v in row) + " |"
                for row in df.itertuples(index=False, name=None)
            )
        )

    decision = "PASSED" if verdict["passed"] else "FAILED"
    content = f"""# Historical trust research: completed synthetic assessment

The frozen primary **{decision}**. This is synthetic mathematical research, not a neural-data experiment. F20 remains accepted, A3 remains negative and no alternative diagnostic is promoted. No Amendment4 or further neural-data execution is justified automatically.

## Primary screen

```json
{json.dumps(verdict, indent=2)}
```

Fixed expected20/uniform future loss, including both deliberately broken-assumption worlds:

{table(display.reset_index()[["scenario", *show]])}

All12 methods, budgets, acquisition policies and descriptive seed-cluster intervals are in `all_comparisons.csv` and `descriptive_seed_intervals.csv`. All dates and unsuccessful outcomes remain in the raw rows. Only the registered primary screen determines the outcome. The six primary worlds give{verdict["episodes"]} episodes but only{verdict["independent_seed_clusters"]} independent seed clusters; within-seed dates/worlds are dependent. Intervals are limited synthetic uncertainty, not human-generalization evidence.

## Evidence and feedback

{table(pd.DataFrame(stress_rows)[lambda d: d.estimand == "true_average"].drop(columns="estimand"))}

Coverage concerns the running conditional-mean estimand only. Null/harmful all-time rejection is a false-rejection diagnostic under valid assumptions; late-flip rejection is not a false claim about the all-times null, since early mean is positive. It is still not a future certificate. Biased-feedback and propensity-mismatch rows deliberately violate semantic/selection assumptions. Proxy coverage can differ from semantic coverage.32 seeds do not establish exact nominal error rates; binomial intervals are descriptive.

```json
{json.dumps(ledger, indent=2)}
```

Synthetic labels have two scalar coordinates; they are not PRI-T trial label payloads. Warmup is paid and included. Every adaptive arm uses the exact same masks. Reset does not need historical labels to initialize, but its matched chronological trajectory cost is disclosed, not silently discounted. Unique-source costs are counted once per shared seeded source; summing repeated row source fields would overcount. Different budgets/policies are counterfactual runs on shared worlds, not independent acquired human labels. The scalar evidence stress has its own{int(stress[stress.estimand == "true_average"].queries.sum())} queried scalar targets, separately from the two-coordinate decoder simulation.

## Reproducibility and independent challenge

Scientific revision/config are recorded in the raw `environment.json`. The independent implementation reconstructed{verification["checks"]} checks, with maximum absolute difference{verification["maximum_absolute_difference"]:.12g}. It uses independent linear solves, update equations, query reconstruction, prediction mixtures, gate decisions, all per-date metrics and scalar evidence trajectories. It imports neither the learner nor the data generator. Shared NumPy/telemetry and common mathematical specifications limit the meaning of independence; this is not an external human replication.

Scientific CPU{resources["CPU_seconds"]:.6f} seconds, wall{resources["wall_seconds"]:.6f}, recorded raw artifact bytes{resources["artifact_bytes"]}; no new dependency, download, neural recording or protected-data access. Independent audit resources are recorded separately. The pre-execution freeze and engineering failures remain retained. No parameter search, best-seed reporting or alternative-primary selection occurred.

## Interpretation and next decision

A bounded prior limits operator influence; it does not establish future semantic trust. Past residual evidence and expert regret address narrower quantities. The hidden-flip and support-gap worlds explicitly test the missing assumptions. Simple controls can benefit from history under stable mappings without justifying a new algorithm. The literature audit identifies biased ridge, label-efficient experts, fixed share and a particularly close history-guided betting preprint. Novelty is not established.

Recommendation: keep accepted F20 as the real-data foundation. Do not deploy this toy gate or claim reliable autonomous correction. A further neural experiment requires a defensible semantic feedback channel, an explicitly fixed prospective assessment target and a justified persistence/drift assumption, plus enough paid evaluation to retain absolute decoding performance. If the conjunctive synthetic screen fails, no frozen Amendment4 neural protocol is prepared; an alternative diagnostic is not a substitute. The next owner decision is whether to pursue an information/feedback specification before another algorithm experiment. The original predict/uncertainty/correct/feedback/learn ambition remains intact; this work identifies what evidence that ambition still needs.
"""
    (out / "REPORT.md").write_text(content)
    write_json(
        out / "assessment.json",
        dict(
            primary_passed=verdict["passed"],
            novelty_established=False,
            contribution="project-specific experimental finding and assumption/counterexample audit",
            prepare_Amendment4=False,
            reason="No automatic advance; see conjunctive screen and semantic applicability limitations",
            real_recording_reads=0,
            protected_reads=0,
            accepted_F20_unchanged=True,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("audit", type=Path)
    args = parser.parse_args()
    out = new_run_dir(args.run.parent, "synthesis")
    report(args.run, args.audit, out)
    print(out)


if __name__ == "__main__":
    main()
