"""Artifact-only Amendment 2 motivation. No model fit, raw loader or prediction change."""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
r = Path(__file__).resolve().parents[1]
base = r / "results/v3/gate3c_a1"
out = args.output
out.mkdir(parents=True, exist_ok=False)
t = time.process_time()
read = {}


def loadj(p):
    read[str(p.relative_to(r))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return json.loads(p.read_text())


def loadnp(p, keys):
    read[str(p.relative_to(r))] = hashlib.sha256(p.read_bytes()).hexdigest()
    with np.load(p, allow_pickle=False) as f:
        return {k: f[k] for k in keys}


source = base / "20261207T153547Z_source"
run = base / "20261207T153623Z_primary"
gate = loadj(base / "20261207T154133Z_analysis/gate.json")
prior_diag = loadj(base / "20261207T155102Z_primary_diagnostics/diagnostics.json")
rows = loadj(run / "rows.json")
sup = loadj(source / "source_supervision.json")
f = loadnp(source / "models.npz", ["scale", "w", "matrix", "noise", "full_source"])
basis = np.c_[f["scale"][:, None] * f["w"], f["scale"][:, None] * f["matrix"]]
u, s, _ = np.linalg.svd(basis, full_matrices=False)
rank = int(np.sum(s > s[0] * 1e-10))
u = u[:, :rank]
perdate = []
for date in gate["dates"]:
    arr = loadnp(run / (date + ".npz"), ["P07_snapshots", "full_query_xx", "full_query_count"])
    c = arr["P07_snapshots"][-1]
    w = f["scale"][:, None] * f["w"] + c[:-1]
    perp = w - u @ (u.T @ w)
    G = sum(
        g / (n * float(f["noise"])) for g, n in zip(arr["full_query_xx"], arr["full_query_count"], strict=True) if n > 0
    )
    eig = np.linalg.eigvalsh((G + G.T) / 2)
    eig = np.maximum(eig, 0)
    d = loadj(run / (date + "_diagnostics.json"))
    cost = {
        k: sum(e[k] for e in d["feedback"])
        for k in ["target_scalars", "target_change_indices", "derived_label_vectors"]
    }
    perdate.append(
        dict(
            date=date,
            full_weight_energy_outside_linear_rank_two_span=float(np.sum(perp**2) / np.sum(w**2)),
            effective_design_df=float(np.sum(eig / (10 + eig))),
            precision_condition=float((10 + eig[-1]) / (10 + eig[0])),
            privileged_derived_label_vectors=d["reference"]["privileged_label_vectors"],
            **cost,
        )
    )
source_cost = []
for d in sup:
    tr = d["trials"]
    inh = d["inherited_reference_supervision"]
    source_cost.append(
        dict(
            date=d["date"],
            source_prior_trials=len(tr),
            source_prior_target_scalars=sum(t["target_scalars"] for t in tr),
            source_prior_target_change_indices=sum(t["target_change_indices"] for t in tr),
            source_prior_label_vectors=sum(t["label_vectors"] for t in tr),
            inherited_reference=inh,
            union_target_scalars=d["union_target_scalars"],
            union_label_vectors=d["union_label_vectors"],
        )
    )
metrics = {a: gate["absolute"][a] for a in ["P01", "P02", "P03", "P04", "P06", "P07", "P08", "P13"]}
result = dict(
    status="artifact_only_motivation_not_new_experiment",
    checkpoint="2b85d5e62529ab4d227cf7936f498531314d0ec0",
    primary_status_unchanged=gate["status"],
    common_future_dates=gate["dates"],
    source_noise_variance=float(f["noise"]),
    linear_rank_two_neural_span_rank=rank,
    mean_offspan_coefficient_energy=float(
        np.mean([x["full_weight_energy_outside_linear_rank_two_span"] for x in perdate])
    ),
    median_offspan_coefficient_energy=float(
        np.median([x["full_weight_energy_outside_linear_rank_two_span"] for x in perdate])
    ),
    mean_effective_design_df=float(np.mean([x["effective_design_df"] for x in perdate])),
    effective_design_df_range=[
        min(x["effective_design_df"] for x in perdate),
        max(x["effective_design_df"] for x in perdate),
    ],
    caveat=(
        "Offspan energy is Euclidean weight energy in source-standardized coordinates, not explained "
        "predictive information, loss attribution, or a fitted ablation. "
        "Clipped P01 is not globally a linear-span model."
    ),
    absolute_gaps=dict(
        mean_R2=0.2 - metrics["P07"]["mean_R2"],
        median_R2=0.2 - metrics["P07"]["median_R2"],
        block5_lower_mean_R2=0.1 - metrics["P07"]["block5"]["R2_CI"][0],
    ),
    source_cost=source_cost,
    source_union_target_scalars=sum(d["union_target_scalars"] for d in sup),
    source_union_label_vectors=sum(d["union_label_vectors"] for d in sup),
    current_cost_means_common_future_44={
        k: float(np.mean([x[k] for x in perdate]))
        for k in [
            "target_scalars",
            "target_change_indices",
            "derived_label_vectors",
            "privileged_derived_label_vectors",
        ]
    },
    current_cost_means_all_scored_53=prior_diag["current_feedback_actual_payload_means"],
    metrics=metrics,
    contrasts=prior_diag["contrasts"],
    raw_recordings_opened=0,
    new_model_fits=0,
    secondary_experiments=0,
    arithmetic_costs=dict(
        feature_rows=193,
        output_parameters=193 * 2,
        gram_bytes=193**2 * 8,
        information_bytes=193 * 2 * 8,
        gram_plus_info_bytes=(193**2 + 193 * 2) * 8,
        factor_extra_bytes=193**2 * 8,
        cholesky_leading_flops=193**3 / 3,
        twenty_factorizations_leading_flops=20 * 193**3 / 3,
        crossproduct_flops_per_trial_bin=2 * 193**2,
        folded_readout_MAC_per_bin=192 * 2,
        legacy_affine_readout_MAC_per_bin=2 * 2,
        update_frequency_hz="one per fifth completed trial, at most20 per date",
    ),
    input_sha256=read,
    artifact_only_cpu_seconds=time.process_time() - t,
)
(out / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
with (out / "session_diagnostics.csv").open("w") as h:
    writer = csv.DictWriter(h, fieldnames=list(perdate[0]))
    writer.writeheader()
    writer.writerows(perdate)
print(
    json.dumps(
        {
            k: v
            for k, v in result.items()
            if k not in ["metrics", "source_cost", "input_sha256", "common_future_dates", "contrasts"]
        },
        indent=2,
    )
)
