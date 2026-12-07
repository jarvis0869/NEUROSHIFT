"""Independent artifact-only Gate 2 rederivation, criteria and figures."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmarks.neurobench.v2.gate1 import sha
from benchmarks.neurobench.v2.gate2 import ROOT, Budget, arrays
from benchmarks.neurobench.v2.gate2_metrics import classification, errors, policy_row, ranking
from benchmarks.neurobench.v2.gate2_models import read_probability
from benchmarks.neurobench.v2.report import bootstrap
from neuroshift.telemetry.record import git_state, new_run_dir, write_json
from neuroshift.v2.correction import candidates, multiplier, select_predictions


def avg(values: list[Any]) -> float | None:
    return float(np.mean(values)) if values and all(v is not None for v in values) else None


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def probability_diagnostics(
    target: np.ndarray,
    scores: dict[str, np.ndarray],
    energy: np.ndarray,
    edges: np.ndarray,
    valid: np.ndarray,
    actual_loss: np.ndarray,
) -> dict[str, Any]:
    strata = np.searchsorted(edges, energy)
    result = {}
    for name, score in scores.items():
        sub = []
        for j in range(5):
            ok = valid & (strata == j)
            sub.append(dict(stratum=j, **classification(target[ok], score[ok], score[ok])))
        pooled = classification(target[valid], score[valid], score[valid])
        order = np.argsort(score[valid])
        risk = {}
        selective_loss = {}
        for coverage in (0.2, 0.5, 0.8, 1.0):
            selected = order[: max(1, int(len(order) * coverage))]
            risk[str(coverage)] = float(target[valid][selected].mean())
            selective_loss[str(coverage)] = float(actual_loss[valid][selected].mean())
        result[name] = dict(
            strata=sub,
            pooled=pooled,
            macro_auroc=avg([s["auroc"] for s in sub]),
            risk_coverage=risk,
            selective_mse=selective_loss,
            worst_error=float(actual_loss[valid].max()),
        )
    return result


def rederive(assessment: Path, out: Path) -> dict[str, Any]:
    start = time.process_time()
    env = json.loads((assessment / "environment.json").read_text())
    design = Path(env["design_path"])
    if not design.exists():
        design = ROOT / "results/v2/gate2" / design.name
    cfg = json.loads((assessment / "config.json").read_text())
    selection = json.loads((design / "selection.json").read_text())
    rows = []
    feedback = []
    f1 = []
    f3 = []
    uncertainty = []
    loaded: dict[tuple[str, str], dict[str, Any]] = {}
    diagnostics = []
    cumulative: dict[str, Any] = {}
    for sid, allocation in itertools.product(cfg["assessment"], cfg["allocations"]):
        folder = assessment / (sid + "_" + allocation)
        z = arrays(folder / "prediction_bank.npz")
        q = z["bank"]
        y = z["labels"]
        m = z["mask"]
        var = z["var"]
        e = errors(y, q, m, var)
        actions = arrays(folder / "actions.npz")
        recorded = json.loads((folder / "rows.json").read_text())
        by = {r["method"]: r for r in recorded}
        for name, ch in actions.items():
            other = q
            if name in ("no_bounds", "no_rate_limit"):
                other = q.copy()
                gain = (
                    z["raw_gain"]
                    if name == "no_bounds"
                    else multiplier(z["raw_gain"], selection[allocation]["cap"], 1e12)
                )
                other[:, :5] = candidates(q[:, 0], gain, np.arange(5) / 4)
            measured = policy_row(e if other is q else errors(y, other, m, var), ch.astype(int))
            assert abs(measured["r2"] - by[name]["r2"]) < 1e-10, (sid, allocation, name)
            row = dict(by[name])
            rows.append(row)
            if name not in ("wrong_2x", "wrong_rotation"):
                pred = select_predictions(other, ch)
                diag = dict(session=sid, allocation=allocation, method=name)
                rest = np.all(np.abs(y) < 1e-3, axis=1)
                for label, stratum in [("rest", rest), ("movement", ~rest)]:
                    use = m & stratum
                    diag[label + "_bins"] = int(use.sum())
                    diag[label + "_mse"] = float(np.mean((y[use] - pred[use]) ** 2 / var)) if use.any() else None
                early = z["eval_mask"] & (np.arange(len(y)) < 1500)
                diag["first30s_mse"] = float(np.mean((y[early] - pred[early]) ** 2 / var)) if early.any() else None
                diag["axis_rmse"] = np.sqrt(np.mean((y[m] - pred[m]) ** 2, axis=0)).tolist()
                diagnostics.append(diag)
                if name in ("U", "fixed_selected", "verified", "retrospective_oracle"):
                    ee = errors(y, other, m, var)
                    losses = ee["mse"][np.arange(len(ch)), ch]
                    cumulative[sid + "/" + allocation + "/" + name] = np.cumsum(np.where(ee["eligible"], losses, 0))
                uncertainty.append(
                    dict(
                        session=sid,
                        allocation=allocation,
                        method=name,
                        intervals=[bootstrap(y, pred, q[:, 0], m, b * 50) for b in cfg["bootstrap"]["blocks_s"]],
                    )
                )
        for seconds in cfg["prefix_seconds"]:
            name = f"supervised_residual_{seconds}s"
            p = arrays(folder / f"supervised_prefix{seconds}.npz")["predictions"]
            er = errors(y, np.stack([q[:, 0], p], axis=1), m, var)
            measured = policy_row(er, np.ones(len(er["count"]), dtype=int))
            assert abs(measured["r2"] - by[name]["r2"]) < 1e-10
            rows.append(by[name])
            uncertainty.append(
                dict(
                    session=sid,
                    allocation=allocation,
                    method=name,
                    intervals=[bootstrap(y, p, q[:, 0], m, b * 50) for b in cfg["bootstrap"]["blocks_s"]],
                )
            )
        if allocation == "all":
            hp = arrays(folder / "historical_h5_predictions.npz")["predictions"]
            row = by["historical_H5_normalization_gate"]
            assert (
                abs(
                    row["r2"]
                    - policy_row(
                        errors(y, np.stack([q[:, 0], hp], axis=1), m, var), np.ones(len(e["count"]), dtype=int)
                    )["r2"]
                )
                < 1e-10
            )
            rows.append(row)
            continue
        b = arrays(design / f"{allocation}_source_final.npz")
        score = arrays(folder / "scores.npz")
        adv = score["conditional"] - score["conditional"][:, [0]]
        utility = e["mse"][:, [0]] - e["mse"]
        for indices, label in [
            ([5, 6], "primary_static_gain"),
            ([6], "gain_only"),
            ([1, 2, 3, 4], "bounded"),
            ([7, 8], "artificial_negative_controls"),
        ]:
            for kind, signal in [
                ("conditional", adv[:, indices]),
                ("history_null", np.zeros_like(adv[:, indices])),
                ("movement", np.broadcast_to(score["ranking_movement"][:, None], adv[:, indices].shape)),
                ("timeshift", np.broadcast_to(score["ranking_timeshift"][:, None], adv[:, indices].shape)),
            ]:
                for lag in (0, 1):
                    x = signal[:-1] if lag else signal
                    u = utility[1:, indices] if lag else utility[:, indices]
                    valid = e["eligible"][1:] & e["eligible"][:-1] if lag else e["eligible"]
                    prob = (
                        read_probability(b, "score_calibration").predict(x.reshape(-1, 1)).reshape(x.shape)
                        if kind == "conditional"
                        else (x if kind in ("movement", "timeshift") else None)
                    )
                    f1.append(
                        dict(
                            session=sid,
                            allocation=allocation,
                            candidates=label,
                            score=kind,
                            lag_windows=lag,
                            **ranking(x, u, valid, prob),
                        )
                    )
        # Block shuffle is an offline negative control, never a source of online decisions.
        blocks = [np.arange(a, min(a + 30, len(utility))) for a in range(0, len(utility), 30)]
        order = np.random.default_rng(0).permutation(len(blocks))
        shuffled = np.concatenate([blocks[i] for i in order])
        f1.append(
            dict(
                session=sid,
                allocation=allocation,
                candidates="primary_static_gain",
                score="block_shuffled_utility",
                lag_windows=0,
                **ranking(adv[:, [5, 6]], utility[shuffled][:, [5, 6]], e["eligible"] & e["eligible"][shuffled]),
            )
        )
        strata = np.searchsorted(b["energy_edges"], e["energy"])
        probabilities = {name: score[name] for name in ("error", "error_movement", "error_timeshift")}
        for idx, target_name in [(5, "static_error"), (0, "active_U_error")]:
            target = e["mse"][:, idx] > b["error_cuts"][strata]
            result = probability_diagnostics(
                target, probabilities, e["energy"], b["energy_edges"], e["eligible"], e["mse"][:, idx]
            )
            f3.append(dict(session=sid, allocation=allocation, target=target_name, results=result))
        fb_actions = arrays(folder / "feedback_actions.npz")
        fb_rows = json.loads((folder / "feedback_rows.json").read_text())
        for row in fb_rows:
            ch = fb_actions[row["method"]].astype(int)
            result = policy_row(e, ch)
            assert abs(row["r2"] - result["r2"]) < 1e-10
            feedback.append(row)
            if row["noise"] == 0 and row["delay_s"] == 5 and row["seed"] == 0:
                pred = select_predictions(q, ch)
                uncertainty.append(
                    dict(
                        session=sid,
                        allocation=allocation,
                        method=row["method"],
                        intervals=[bootstrap(y, pred, q[:, 0], m, b * 50) for b in cfg["bootstrap"]["blocks_s"]],
                    )
                )
        loaded[sid, allocation] = dict(adv=adv, utility=utility, valid=e["eligible"])
    for allocation in cfg["feedback_allocations"]:
        for sid, other in [("S4", "S5"), ("S5", "S4")]:
            x, v = loaded[sid, allocation], loaded[other, allocation]
            n = min(len(x["adv"]), len(v["utility"]))
            f1.append(
                dict(
                    session=sid,
                    allocation=allocation,
                    candidates="primary_static_gain",
                    score="mismatched_session",
                    lag_windows=0,
                    **ranking(x["adv"][:n, [5, 6]], v["utility"][:n, [5, 6]], x["valid"][:n] & v["valid"][:n]),
                )
            )
    aggregates = []
    for sid in cfg["assessment"]:
        for name in list(dict.fromkeys(r["method"] for r in rows if r["allocation"] != "all")):
            group = [r for r in rows if r["session"] == sid and r["method"] == name and r["allocation"] != "all"]
            aggregates.append(
                dict(
                    session=sid,
                    method=name,
                    allocations=len(group),
                    **{
                        k: avg([r[k] for r in group])
                        for k in (
                            "r2",
                            "delta_U",
                            "normalized_mse",
                            "cumulative_window_error",
                            "harmful_share",
                            "coverage",
                            "harmful_acceptance",
                        )
                    },
                    worst_partition_delta=min(r["delta_U"] for r in group),
                    accepted_support_all=all(r["accepted_support_20"] for r in group),
                )
            )
    criteria = {}
    summary_f1 = []
    summary_f3 = []
    for sid in cfg["assessment"]:
        primary = [
            r
            for r in f1
            if r["session"] == sid
            and r["candidates"] == "primary_static_gain"
            and r["lag_windows"] == 0
            and r["score"] == "conditional"
        ]
        same = {
            name: [
                r
                for r in f1
                if r["session"] == sid
                and r["candidates"] == "primary_static_gain"
                and r["lag_windows"] == 0
                and r["score"] == name
            ]
            for name in ("movement", "timeshift")
        }
        rho = avg([r["spearman"] for r in primary])
        auc = avg([r["auroc"] for r in primary])
        base_auc = {name: avg([r["auroc"] for r in group]) for name, group in same.items()}
        adequate = len(primary) == 5 and all(r["adequate_support"] for r in primary)
        f1pass = bool(
            adequate
            and rho is not None
            and rho >= 0.3
            and auc is not None
            and auc >= 0.65
            and all(v is not None and auc > v for v in base_auc.values())
        )
        summary_f1.append(
            dict(
                session=sid,
                spearman=rho,
                auroc=auc,
                baseline_auroc=base_auc,
                adequate_support=adequate,
                passes=f1pass,
                evaluation_status="evaluated"
                if adequate and rho is not None and auc is not None
                else "underpowered_or_undefined",
            )
        )
        by = {r["method"]: r for r in aggregates if r["session"] == sid}
        verified = by["verified"]
        u = by["U"]
        f2 = bool(
            f1pass
            and verified["cumulative_window_error"] < u["cumulative_window_error"]
            and verified["coverage"] >= 0.2
            and verified["harmful_acceptance"] is not None
            and verified["harmful_acceptance"] <= 0.1
            and verified["delta_U"] >= -0.005
            and verified["accepted_support_all"]
        )
        c2 = bool(
            verified["delta_U"] >= 0.02
            and verified["harmful_share"] <= u["harmful_share"]
            and verified["worst_partition_delta"] >= -0.005
        )
        criteria[sid] = dict(
            F1=f1pass,
            F2=f2,
            C2=c2,
            verified=verified,
            fixed_correction_at_least_verified=by["fixed_selected"]["r2"] >= verified["r2"],
        )
        for target in ("static_error", "active_U_error"):
            group = [r for r in f3 if r["session"] == sid and r["target"] == target]
            macro = avg([r["results"]["error"]["macro_auroc"] for r in group])
            movement = avg([r["results"]["error_movement"]["macro_auroc"] for r in group])
            support = all(
                min(r["results"]["error"]["pooled"][k] for k in ("positives", "negatives")) >= 20 for r in group
            )
            result = dict(
                session=sid,
                target=target,
                macro_auroc=macro,
                movement_macro_auroc=movement,
                adequate_support=support,
                evaluation_status="evaluated"
                if support and macro is not None and movement is not None
                else "underpowered_or_undefined",
                passes=bool(
                    support and macro is not None and macro >= 0.65 and movement is not None and movement <= 0.55
                ),
            )
            summary_f3.append(result)
            criteria[sid]["F3_" + target] = result["passes"]
    feedback_summary = []
    for kind, interval, delay, noise, seed, sid in itertools.product(
        cfg["feedback_types"],
        cfg["feedback_intervals"],
        cfg["feedback_delays"],
        cfg["feedback_noise"],
        cfg["seeds"],
        cfg["assessment"],
    ):
        group = [
            r
            for r in feedback
            if (r["kind"], r["interval_s"], r["delay_s"], r["noise"], r["seed"], r["session"])
            == (kind, interval, delay, noise, seed, sid)
        ]
        row = dict(
            session=sid,
            kind=kind,
            interval_s=interval,
            delay_s=delay,
            noise=noise,
            seed=seed,
            **{
                k: avg([r[k] for r in group])
                for k in (
                    "r2",
                    "delta_U",
                    "harmful_share",
                    "coverage",
                    "harmful_acceptance",
                    "queries",
                    "arrived_queries",
                    "normalized_mse",
                )
            },
            worst_partition_delta=min(r["delta_U"] for r in group),
            accepted_support_all=all(r["accepted_support_20"] for r in group),
        )
        row["accuracy_pass"] = bool(row["delta_U"] >= 0.02 and row["worst_partition_delta"] >= -0.005)
        row["decision_pass"] = bool(
            row["coverage"] >= 0.2
            and row["harmful_acceptance"] is not None
            and row["harmful_acceptance"] <= 0.1
            and row["delta_U"] >= -0.005
            and row["accepted_support_all"]
        )
        row["strict_C2_pass"] = bool(row["accuracy_pass"] and row["harmful_share"] == 0)
        feedback_summary.append(row)
    minimum = []
    for kind, delay, noise in itertools.product(cfg["feedback_types"], cfg["feedback_delays"], cfg["feedback_noise"]):
        feasible = []
        for interval in cfg["feedback_intervals"]:
            group = [
                r
                for r in feedback_summary
                if (r["kind"], r["delay_s"], r["noise"], r["interval_s"]) == (kind, delay, noise, interval)
            ]
            if len(group) == 6 and all(r["accuracy_pass"] and r["decision_pass"] for r in group):
                feasible.append(interval)
        minimum.append(
            dict(
                kind=kind,
                delay_s=delay,
                noise=noise,
                largest_successful_interval_s=max(feasible) if feasible else None,
                all_C2_including_zero_harm=False
                if not feasible
                else all(
                    r["strict_C2_pass"]
                    for r in feedback_summary
                    if r["kind"] == kind
                    and r["delay_s"] == delay
                    and r["noise"] == noise
                    and r["interval_s"] == max(feasible)
                ),
            )
        )
    for name, value in [
        ("rows", rows),
        ("feedback_rows", feedback),
        ("f1", f1),
        ("f3", f3),
        ("uncertainty", uncertainty),
        ("aggregates", aggregates),
        ("criteria", criteria),
        ("f1_summary", summary_f1),
        ("f3_summary", summary_f3),
        ("feedback_summary", feedback_summary),
        ("feedback_minimum", minimum),
    ]:
        write_json(out / (name + ".json"), value)
    for name, value in [
        ("headroom_and_policies", rows),
        ("feedback_grid", feedback),
        ("f1", f1),
        ("partition_averages", aggregates),
        ("feedback_summary", feedback_summary),
    ]:
        write_csv(out / (name + ".csv"), value)
    write_json(out / "diagnostics.json", diagnostics)
    np.savez_compressed(out / "cumulative_error.npz", **cumulative)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for ax, sid in zip(axs, ("S4", "S5"), strict=True):
        for name in ("U", "fixed_selected", "verified", "retrospective_oracle"):
            vals = [cumulative[sid + "/p" + str(i) + "/" + name] for i in range(5)]
            ax.plot(np.mean(vals, axis=0), label=name)
        ax.set(title=sid, xlabel="Completed one-second window", ylabel="Cumulative normalized window loss")
        ax.legend(fontsize=8)
    fig.suptitle("Real H1 familiar assessments: equal-weight channel-partition means")
    fig.savefig(out / "cumulative_error.png", dpi=160)
    plt.close(fig)
    figure(out, aggregates, feedback_summary, summary_f1, summary_f3)
    text = report(assessment, design, rows, aggregates, summary_f1, summary_f3, feedback_summary, minimum, criteria)
    text += "\n## Primary descriptive uncertainty\n\nIntervals below use paired 30-second moving blocks and 10000 draws. They describe these familiar sessions, with no participant-level inference.\n\n| Session / allocation / method | 95% interval for ΔR² vs matching U |\n|---|---|\n"
    for record in uncertainty:
        if (
            record["allocation"] == "all"
            and record["method"]
            in (
                "ungated_gain",
                "fixed_selected",
                "supervised_residual_10s",
                "supervised_residual_30s",
                "supervised_residual_60s",
            )
        ) or record["method"] == "verified":
            interval = record["intervals"][1]["delta_U_ci95"]
            text += f"| {record['session']} / {record['allocation']} / {record['method']} | [{interval[0]:+.6f}, {interval[1]:+.6f}] |\n"
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    show = [
        r
        for r in uncertainty
        if r["allocation"] == "all"
        and r["method"]
        in (
            "ungated_gain",
            "fixed_selected",
            "supervised_residual_10s",
            "supervised_residual_30s",
            "supervised_residual_60s",
        )
    ]
    for j, record in enumerate(show):
        point = next(
            r["delta_U"]
            for r in rows
            if r["session"] == record["session"] and r["allocation"] == "all" and r["method"] == record["method"]
        )
        lo, hi = record["intervals"][1]["delta_U_ci95"]
        ax.plot([lo, hi], [j, j], color="tab:blue" if record["session"] == "S4" else "tab:orange")
        ax.scatter([point], [j], color="black", s=12)
    ax.set_yticks(np.arange(len(show)), [r["session"] + " " + r["method"] for r in show], fontsize=8)
    ax.axvline(0, color="gray", ls=":")
    ax.axvline(0.02, color="green", ls=":")
    ax.set(
        xlabel="ΔR² over U, descriptive 95% paired block interval",
        title="Real H1 familiar assessments: all-channel supervised and source-only references",
    )
    fig.savefig(out / "headroom_intervals.png", dpi=160)
    plt.close(fig)
    (out / "REPORT.md").write_text(text)
    ledger = dict(
        cpu_seconds=time.process_time() - start,
        assessment=str(assessment.relative_to(ROOT)),
        research_revision=env["git"]["commit"],
        analysis_revision=git_state(ROOT),
        artifact_sha256=sha(assessment / "config.json"),
    )
    write_json(out / "analysis_resources.json", ledger)
    return dict(rows=len(rows), feedback=len(feedback), criteria=criteria, cpu_seconds=ledger["cpu_seconds"])


def figure(
    out: Path, rows: list[dict[str, Any]], fb: list[dict[str, Any]], f1: list[dict[str, Any]], f3: list[dict[str, Any]]
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    methods = [
        "U",
        "ungated_gain",
        "fixed_selected",
        "verified",
        "movement_gate",
        "timeshift_gate",
        "retrospective_oracle",
        "previous_window_label_oracle",
    ]
    for sid, color in [("S4", "tab:blue"), ("S5", "tab:orange")]:
        group = {r["method"]: r for r in rows if r["session"] == sid}
        axes[0, 0].plot(np.arange(len(methods)), [group[n]["delta_U"] for n in methods], "o-", label=sid, color=color)
        for name in methods[1:-1]:
            axes[0, 1].scatter(group[name]["coverage"], group[name]["harmful_share"], color=color)
    axes[0, 0].set_xticks(np.arange(len(methods)), [n.replace("_", "\n") for n in methods], fontsize=8)
    axes[0, 0].axhline(0.02, ls=":", color="gray")
    axes[0, 0].set_ylabel("Mean partition R² gain over matched U")
    axes[0, 0].legend()
    axes[0, 1].set(
        xlabel="Correction coverage",
        ylabel="Harmful-window share",
        title="Real recordings: accuracy does not certify safety",
    )
    for kind, mark in [("preference", "o"), ("anchor", "s"), ("error", "^")]:
        for sid, style in [("S4", "-"), ("S5", "--")]:
            points = [
                r
                for r in fb
                if r["kind"] == kind
                and r["session"] == sid
                and r["noise"] == 0
                and r["delay_s"] == 5
                and r["seed"] == 0
            ]
            axes[1, 0].plot(
                [1 / r["interval_s"] for r in points],
                [r["delta_U"] for r in points],
                style + mark,
                label=kind + " " + sid,
            )
    axes[1, 0].set(
        xlabel="Simulated queries / second",
        ylabel="Mean partition ΔR²",
        title="Simulated feedback, delay 5 s, no noise",
    )
    axes[1, 0].legend(fontsize=7)
    x = np.arange(len(f1))
    axes[1, 1].bar(x - 0.15, [r["auroc"] if r["auroc"] is not None else np.nan for r in f1], 0.3, label="Utility AUROC")
    d = [r for r in f3 if r["target"] == "static_error"]
    axes[1, 1].bar(
        x + 0.15,
        [r["macro_auroc"] if r["macro_auroc"] is not None else np.nan for r in d],
        0.3,
        label="Energy-conditioned error AUROC",
    )
    axes[1, 1].axhline(0.65, ls=":", color="gray")
    axes[1, 1].set_xticks(x, [r["session"] for r in f1])
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].legend(fontsize=8)
    fig.suptitle("Gate 2: familiar H1 development assessments; five partitions are sensitivity checks")
    fig.savefig(out / "tradeoffs.png", dpi=160)
    plt.close(fig)


def report(
    assessment: Path,
    design: Path,
    rows: list[dict[str, Any]],
    aggregate: list[dict[str, Any]],
    f1: list[dict[str, Any]],
    f3: list[dict[str, Any]],
    fb: list[dict[str, Any]],
    minimum: list[dict[str, Any]],
    criteria: dict[str, Any],
) -> str:
    lines = [
        "# Gate 2 report",
        "",
        f"Raw assessment: `{assessment.relative_to(ROOT)}`. Frozen design: `{design.relative_to(ROOT)}`.",
        "",
        "This amendment was informed by Gate 1 development results. Historical C0 failed and C1 was not evaluable; neither is reclassified. S4/S5 are familiar, open-loop attempted-kinematic development assessments from one participant. No independent validation or intention-awareness claim is supported.",
        "",
        "## Repaired all-channel supervised reference",
        "",
        "| Method | S4 R² / ΔU | S5 R² / ΔU |",
        "|---|---|---|",
    ]
    for name in [
        "U",
        "ungated_gain",
        "fixed_selected",
        "supervised_residual_10s",
        "supervised_residual_30s",
        "supervised_residual_60s",
        "historical_H5_normalization_gate",
    ]:
        cells = []
        for sid in ("S4", "S5"):
            r = next(r for r in rows if r["session"] == sid and r["allocation"] == "all" and r["method"] == name)
            cells.append(f"{r['r2']:.6f} / {r['delta_U']:+.6f}")
        lines.append("| " + name + " | " + " | ".join(cells) + " |")
    lines += [
        "",
        "The residual readout operates on full causal U features, shrinks to the existing function and includes exact U. Lambda is selected on S3, not assessment labels. Each prefix refit receives only its stated 10/30/60-second calibration labels; `headroom_and_policies.csv` records the actual counts. This finite reference is achievable supervised performance, never an information-theoretic ceiling.",
        "",
        "## Independent-channel policies",
        "",
        "| Policy | S4 ΔR² / harm / coverage | S5 ΔR² / harm / coverage |",
        "|---|---|---|",
    ]
    names = [
        "U",
        "static",
        "ungated_gain",
        "fixed_selected",
        "verified",
        "movement_gate",
        "timeshift_gate",
        "history_only_verifier",
        "no_bounds",
        "no_rate_limit",
        "no_abstention",
        "no_rollback",
        "matched_random_0",
        "online_random_0",
        "retrospective_oracle",
        "previous_window_label_oracle",
    ]
    for name in names:
        cells = []
        for sid in ("S4", "S5"):
            r = next(r for r in aggregate if r["session"] == sid and r["method"] == name)
            cells.append(f"{r['delta_U']:+.6f} / {r['harmful_share']:.3f} / {r['coverage']:.3f}")
        lines.append("| " + name + " | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Values above are equal-weight partition means. Every partition is retained; these are not five independent replicates. The all-channel table separately exposes the channel reservation cost. Harm means excess equal-axis source-variance loss >.02. Coverage alone is not safety, and pooled R² uses different output weights. The current-window oracle uses retrospective labels; the previous-window-label oracle assumes dense immediate label feedback and diagnoses temporal persistence. Both are nondeployable information diagnostics. The exact matched-coverage random reassignment uses retrospective information and are nondeployable diagnostics; online random uses only design-frozen acceptance probability.",
        "",
        "## F1 utility ranking and F3 confounding",
        "",
        "| Session | Primary F1 rho | F1 AUROC | F1 support/pass |",
        "|---|---|---|---|",
    ]
    for r in f1:
        lines.append(f"| {r['session']} | {r['spearman']} | {r['auroc']} | {r['adequate_support']} / {r['passes']} |")
    lines += [
        "",
        "Primary F1 combines the prespecified static and uncapped-gain comparisons against U. Gain-only, bounded strengths, one-window-delayed utility, artificial negative controls, candidate-independent nulls, block-shuffled utility and mismatched-session results are all in `f1.json`. Pooling candidate identities can make a ranking easier; gain-only and next-window results must be checked before attributing a causal correction capability. A behavior-conditioned neural score uses source semantic labels and an invariance assumption; held-out channels do not independently measure intention.",
        "",
        "| Session / target | Energy-conditioned AUROC | Movement AUROC | F3 support/pass |",
        "|---|---|---|---|",
    ]
    for r in f3:
        lines.append(
            f"| {r['session']} / {r['target']} | {r['macro_auroc']} | {r['movement_macro_auroc']} | {r['adequate_support']} / {r['passes']} |"
        )
    lines += [
        "",
        "Undefined strata are retained as not evaluable. Static-error detection alone does not establish awareness of active U mistakes. Calibration, prevalence, AUPRC, per-stratum outcomes and risk/coverage are recorded in `f3.json`.",
        "",
        "## Simulated feedback comparisons",
        "",
        "| Regime / query interval / session | ΔR² | harm | coverage | harmful acceptance |",
        "|---|---|---|---|---|",
    ]
    for r in fb:
        if r["noise"] == 0 and r["delay_s"] == 5 and r["seed"] == 0:
            lines.append(
                f"| {r['kind']} / {r['interval_s']}s / {r['session']} | {r['delta_U']:+.6f} | {r['harmful_share']:.3f} | {r['coverage']:.3f} | {r['harmful_acceptance']} |"
            )
    lines += [
        "",
        "These are simulated revelations of H1 labels, not human feedback. Binary preference/error payloads reveal one bit, derived by a simulator from an entire labelled query window. Anchors reveal one noisy seven-dimensional label vector. Error-bit queries are candidate-specific counterfactual requests. These assumptions supply information absent in the neural-only system and must remain visible. Feedback received at the end of k+delay affects k+delay+1 onward. Information gathered in the first60 seconds counts toward the total budget.",
        "",
        "The complete grid covers three query intervals, three delays, three noise levels, three seeds, three semantic regimes, five partitions and two sessions. `feedback_grid.csv` records every run. Zero-noise seeds need not be independent. `feedback_minimum.json` reports the smallest successful tested rate only when all seeds and both sessions meet the specified accuracy and decision criteria; no universal minimum or human-information-rate claim follows.",
        "",
        "## Prespecified verdicts",
        "",
        "```json",
        json.dumps(criteria, indent=2),
        "```",
        "",
        "F2 requires F1 as well as improvement, safety, coverage and support. C2 additionally requires +.02 R² in both sessions and zero increase in the operational harmful-window share. The strict criterion is not replaced with an aggregate gain or all-rejection policy. Actual preference/anchor/error statistics update from feedback; no episodic state retrieval or recalled bias mechanism is reused.",
        "",
        "## Uncertainty, reproducibility and limits",
        "",
        "`uncertainty.json` contains 10000-draw paired moving-block intervals at10/30/60 seconds for every neural policy/reference and clean delay5 seed0 feedback budgets. They are descriptive within-session intervals. Full feedback seed/noise/delay outcomes and every ablation are retained. Session and partition results must not be pooled as independent subjects.",
        "",
        "Design search trials, selected caps/rates/margins/lambdas, source and OOF models, verifier parameters/variance, input hashes, labels, prediction banks, all actions, proposals, rejections, rollbacks, semantic-event schedules/payloads/state updates and resource ledgers are preserved. Report metrics are independently recomputed from those artifacts. Neural APIs receive no target labels. Feedback-assisted learning has an explicit separate API. All results concern fixed replay trajectories; closed-loop user co-adaptation and causal task benefit remain untested.",
        "",
        "Gate3 independent validation remains stopped pending owner review and an approved untouched-data manifest and power plan.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("assessment", type=Path)
    args = ap.parse_args()
    if git_state(ROOT)["dirty"]:
        raise RuntimeError("commit analysis code first")
    out = new_run_dir(ROOT / "results/v2/gate2", "analysis")
    budget = Budget(out, json.loads((args.assessment / "config.json").read_text()))
    try:
        print(json.dumps(rederive(args.assessment, out), indent=2))
        budget.check()
    finally:
        write_json(out / "resources.json", budget.record())
        print("ANALYSIS_DIRECTORY=" + str(out))


if __name__ == "__main__":
    main()
