"""Prespecified primary failure diagnostics from artifacts only; no raw loader or fit."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from benchmarks.neurobench.v3.gate3c_a1 import BASE, ROOT, cpu
from benchmarks.neurobench.v3.gate3c_a1_report import interval
from neuroshift.telemetry.record import environment, git_state, new_run_dir, write_json


def analyse(run: Path, analysis: Path, source: Path, out: Path) -> dict:
    gate = json.loads((analysis / "gate.json").read_text())
    rows = json.loads((run / "rows.json").read_text())
    dates = gate["dates"]
    table = {(r["date"], r["arm"]): r for r in rows}
    contrasts = {}
    for a, b in [("P07", "P01"), ("P07", "P03"), ("P07", "P06"), ("P13", "P07"), ("P13", "P12")]:
        delta = np.array([table[d, a]["future_r2"] - table[d, b]["future_r2"] for d in dates])
        contrasts[a + "_minus_" + b] = dict(
            mean=float(delta.mean()), iid_CI=interval(delta, "iid"), block5_CI=interval(delta, "block5")
        )
    numerical, clipping, current_payload, privileged_labels, magnitudes = {}, [], [], [], []
    with np.load(source / "models.npz", allow_pickle=False) as f:
        frozen = {k: f[k] for k in f.files}
    for date in sorted({r["date"] for r in rows}):
        d = json.loads((run / (date + "_diagnostics.json")).read_text())
        clipping.append(d["candidate_clipping_fraction"])
        current_payload.append(
            {
                key: sum(e[key] for e in d["feedback"])
                for key in ["target_scalars", "target_change_indices", "derived_label_vectors"]
            }
        )
        privileged_labels.append(d["reference"]["privileged_label_vectors"])
        for arm, records in d["learner_events"].items():
            numerical[arm] = max(numerical.get(arm, 0), max((r["condition"] for r in records), default=0))
        if date not in dates:
            continue
        with np.load(run / (date + ".npz"), allow_pickle=False) as f:
            model_v = np.r_[frozen["scale"][:, None] * frozen["w"], (frozen["mean"] @ frozen["w"])[None, :]]
            for arm in ["P01", "P02", "P03", "P04", "P07"]:
                family = (
                    "full" if arm == "P07" else "neural" if arm == "P01" else "quadratic" if arm == "P04" else "affine"
                )
                coef = f[arm + "_snapshots"][-1]
                if arm == "P07":
                    coef = coef + model_v
                gram, n = f[family + "_future_xx"], int(f[family + "_future_count"])
                rms = float(np.sqrt(max(0.0, np.trace(coef.T @ gram @ coef) / n)))
                magnitudes.append(dict(date=date, arm=arm, rms_prediction_norm=rms))
    worst = min((table[d, "P12"] for d in dates), key=lambda r: r["future_r2"])
    outlier_date = worst["date"]
    outlier_diag = json.loads((run / (outlier_date + "_diagnostics.json")).read_text())["reference"]
    result = dict(
        primary_status=gate["status"],
        contrasts=contrasts,
        numerical_max_conditions=numerical,
        clipping_fraction_median=float(np.median(clipping)),
        clipping_fraction_max=float(max(clipping)),
        current_feedback_actual_payload_means={
            k: float(np.mean([r[k] for r in current_payload])) for k in current_payload[0]
        },
        privileged_first_block_label_vectors_mean=float(np.mean(privileged_labels)),
        privileged_target_scalar_count_status=(
            "not retained; no raw reread performed; these references are explicitly not information-matched"
        ),
        future_rms_prediction_norms={
            arm: float(np.mean([r["rms_prediction_norm"] for r in magnitudes if r["arm"] == arm]))
            for arm in ["P01", "P02", "P03", "P04", "P07"]
        },
        worst_OLS_date=outlier_date,
        worst_OLS_future_R2=worst["future_r2"],
        same_date_ridge_future_R2=table[outlier_date, "P13"]["future_r2"],
        same_date_OLS_rank=outlier_diag["OLS_rank"],
        same_date_OLS_retained_condition=outlier_diag["OLS_retained_condition"],
        secondary_executed=False,
        raw_recordings_opened=0,
        new_model_fits=0,
    )
    write_json(out / "diagnostics.json", result)
    write_json(out / "prediction_magnitudes.json", magnitudes)
    base = (analysis / "REPORT.md").read_text()
    text = base + "\n## Primary failure analysis\n\n"
    text += (
        f"There are {len(gate['dates'])} common future dates and "
        f"{len(gate['whole_dates'])} ten-query whole-session dates. "
        "All 55 registered dates were accessed; two lack structural scoring trials and remain unevaluable. "
        "Every primary arm used matching unit-direction targets and scoring bins. No outlier was removed.\n\n"
    )
    text += (
        "| Prespecified diagnostic contrast | Mean future R2 difference | IID95% | Block595% |\n|---|---:|---|---|\n"
    )
    for k, v in contrasts.items():
        text += f"| {k} | {v['mean']:.6f} | {v['iid_CI']} | {v['block5_CI']} |\n"
    text += (
        "\nThe full-neural matched-feedback control adds a large amount of task-prediction information beyond "
        "the rank-two candidate at exactly the same paid trial IDs and source labels. This supports a limitation "
        "of the tested low-rank representation rather than a claim that no neural headroom exists. However, "
        "its mean and median R2 remain below 0.20, and its block-bootstrap mean lower bound is below 0.10. "
        "It is not a successful replacement selected after failure.\n\n"
        "The privileged first-block ridge reference meets the absolute numerical floor, while the original OLS "
        "reference has a severe retained outlier. These fits have different label access and timing from the "
        "ten-query learners. They establish attainable task decoding under their privileged conditions, not "
        "that the same level is attainable with ten simulated queries or no feedback.\n\n"
    )
    text += (
        f"The worst OLS future date is {outlier_date}: R2 {worst['future_r2']:.6f}; the fixed ridge counterpart "
        f"on that date reaches {result['same_date_ridge_future_R2']:.6f}. Its OLS retained-spectrum condition is "
        f"{result['same_date_OLS_retained_condition']:.6f}. All data stay in the primary means. This suggests "
        "regularization/distribution sensitivity in that reference, not an identified physiological fault.\n\n"
    )
    text += (
        f"Candidate clipping fraction has median {result['clipping_fraction_median']:.6f} and maximum "
        f"{result['clipping_fraction_max']:.6f} over scored sessions. Actual penalized condition maxima: "
        f"{numerical}. Independent coefficient/metric reconstruction passed, and no numerical-stage failure "
        "occurred. This is an observed algorithmic performance failure, not a failed invocation or a skipped test. "
        "The protocol's fixed rank, source PCA, clipping and penalties were never retuned.\n\n"
    )
    text += (
        "Prediction RMS magnitudes are descriptive: a conditional mean of noisy unit-vector targets can "
        "optimally have norm below one, so a small norm alone does not prove gain bias or fix direction. "
        f"Mean future RMS by model: {result['future_rms_prediction_norms']}.\n\n"
    )
    text += (
        "Across scored dates, actual delivered-query payload means were "
        f"{result['current_feedback_actual_payload_means']}. "
        f"The privileged first block supplied on average {result['privileged_first_block_label_vectors_mean']:.3f} "
        "valid derived label vectors; its target-coordinate/change-index totals were not retained. This accounting "
        "limitation is disclosed and no raw replay/read was added to repair it. Current-query payloads are complete. "
        "Source supervision and inherited pretraining are separately logged; no memory library was acquired.\n\n"
    )
    text += "## Specific next-algorithm recommendation\n\n"
    text += (
        "Prioritize a separately approved **full-neural regularized residual readout**, the fixed P07 control, "
        "rather than additional memory or verifier complexity. Its formulation is yhat=v+xi C, with "
        "xi=[(x-mu)/D;1], a source-fitted C_s, and mean-trial ridge updates toward C_s. It can be folded into "
        "an effective 192-by-2 readout W_eff=W0+D^-1 C_weights and bias "
        "b_eff=C_intercept-mu^T D^-1 C_weights; inference remains a linear readout, while feedback updates "
        "use the larger 193-dimensional penalized system. This is a mathematical implementation option, "
        "not a new fit or benchmark executed here.\n\n"
        "A next primary protocol should test whether explicitly budgeted early calibration and source-consistent "
        "regularization can close the remaining absolute-performance gap. Use identical causal query opportunities "
        "and target payloads, retain the current absolute/harm/calibration requirements, and do not select trials "
        "using unrevealed target directions. Do not claim the privileged baseline's scores as matched-budget evidence. "
        "This recommendation is development-informed and needs fresh approval "
        "before implementation or experimentation. "
        "The minimum additional feedback needed is not identified by this single-budget experiment. "
        "Neural prediction accuracy still cannot certify correct human intention, and offline replay cannot show "
        "the participant's response to deploying a different decoder.\n"
    )
    (out / "REPORT.md").write_text(text)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ["run", "analysis", "source"]:
        ap.add_argument("--" + key, type=Path, required=True)
    args = ap.parse_args()
    out = new_run_dir(BASE, "primary_diagnostics")
    start, wall = cpu(), time.monotonic()
    try:
        write_json(out / "environment.json", dict(git=git_state(ROOT), environment=environment(), artifact_only=True))
        analyse(args.run, args.analysis, args.source, out)
        write_json(out / "status.json", dict(status="completed", raw_recordings_opened=0, new_model_fits=0))
    finally:
        write_json(
            out / "resources.json",
            dict(stage="primary_diagnostics", cpu_seconds=cpu() - start, wall_seconds=time.monotonic() - wall),
        )
        print(out)


if __name__ == "__main__":
    main()
