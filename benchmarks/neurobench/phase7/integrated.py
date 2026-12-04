"""Phase 7: integrated self-correcting loop vs simpler systems, with ablations.

    python -m benchmarks.neurobench.phase7.integrated

Validation streams (S4, S5 tails): natural; single injected causes (6 known + unseen crosstalk);
recurring output bias (3 x 40 s). Seeds 500-501 (new). Meta-models from design folds only.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
from sklearn.metrics import r2_score

from benchmarks.neurobench.phase2.root_cause import REPO, load
from benchmarks.neurobench.phase3.detection import tail
from benchmarks.neurobench.phase4.attribution import make_fold, segment
from benchmarks.neurobench.phase5.correction import CFG, build_meta, pm_bins, wins_err
from neuroshift.attribution import attribution_features
from neuroshift.correction import Components, run_loop
from neuroshift.decoders.linear import train_mask
from neuroshift.perturb import KNOWN, UNSEEN, sample
from neuroshift.preprocessing.causal import NormParams, features_from_smoothed, smooth
from neuroshift.telemetry.record import environment, git_state, new_run_dir, write_json

W = 50
FULL = Components(targeted=True, memory=True)
SYSTEMS = {
    "1_static": Components(renorm=False),
    "2_ungated_U": Components(),
    "3a_detection_only_monitor": Components(),  # detects and logs; no action (outputs = U)
    "3b_detection_only_abstain": Components(abstain_risk=0.5),
    "4_correction_no_memory": Components(targeted=True),
    "5_full_neuroshift": FULL,
    "5g_full_plus_gain": replace(FULL, gain=True),
    "abl_no_hysteresis": replace(FULL, persist=1, release=1),
    "abl_no_bias_removal": replace(FULL, remove_bias=False),
    "abl_no_noise_hold": replace(FULL, hold_noise=False, freeze_on_noise=False),
    "abl_no_dropout_fill": replace(FULL, fill_dropout=False),
    "abl_no_renorm": replace(FULL, renorm=False),
}


def r2(p, y, m):
    return float(r2_score(y[m], p[m], multioutput="variance_weighted")) if m.sum() > 100 else float("nan")


def main() -> None:
    held, _ = load()
    out = new_run_dir(REPO / "results/phase7/integrated", "integrated")
    write_json(out / "environment.json", {"env": environment(), "git": git_state(REPO)})
    att, gain, rest_ref = build_meta(held)
    rows: list[dict[str, Any]] = []
    for k in (4, 5):
        dec, ref, ts = make_fold(held, k)
        ov = np.concatenate([s.labels.kinematics[train_mask(s)] for s in held[:k]]).var(axis=0)

        def run_all(x, ib, y, m, scen, extra, t0=None):
            pmx = pm_bins(x, dec, ref)
            labx = list(
                att.predict(attribution_features(x, dec.predict_smoothed(smooth(x, CFG)) + ib, dec, ref, ts, W))
            )
            res = {}
            for name, comp in SYSTEMS.items():
                lg = run_loop(
                    x, dec, comp, pmx, labx, gain, ts.mean_counts, injected_bias=ib, rest_ref=rest_ref, memory_state={}
                )
                res[name] = (lg, wins_err(lg.predictions, y, m, ov))
            idx = np.arange(len(x))
            for name, (lg, e) in res.items():
                post = idx >= (t0 if t0 is not None else 0)
                d = e - res["2_ungated_U"][1]
                rows.append(
                    {
                        "fold": k,
                        "scenario": scen,
                        **extra,
                        "system": name,
                        "r2": r2(lg.predictions, y, m),
                        "r2_event": r2(lg.predictions, y, m & post) if t0 is not None else float("nan"),
                        "r2_stable": r2(lg.predictions, y, m & ~post) if t0 is not None else float("nan"),
                        "harmful_windows_vs_U": int(np.nansum(d > 0.02)),
                        "helpful_windows_vs_U": int(np.nansum(d < -0.02)),
                        "targeted_interventions": int(
                            sum(
                                any(a.startswith(("fill", "hold", "debias", "recall")) for a in acts)
                                for acts in lg.interventions
                            )
                        ),
                    }
                )

        nat = tail(held[k], 5000)
        run_all(
            nat.stream.spikes,
            np.zeros((nat.stream.n_bins, len(ov))),
            nat.labels.kinematics,
            nat.labels.eval_mask,
            "natural",
            {},
        )
        s_te = smooth(nat.stream.spikes, CFG)
        ref_pred = features_from_smoothed(s_te, NormParams.fit(s_te), CFG) @ dec.w + dec.b
        rows.append(
            {
                "fold": k,
                "scenario": "natural",
                "system": "R_falcon_session_norm_noncausal",
                "r2": r2(ref_pred, nat.labels.kinematics, nat.labels.eval_mask),
            }
        )
        seg = segment(held[k], 5000, 14000)
        n, c = seg.stream.spikes.shape
        y, m = seg.labels.kinematics, seg.labels.eval_mask
        for kind in [x for x in KNOWN if x != "none"] + UNSEEN:
            for seed in (500, 501):
                rng = np.random.default_rng(1000 * k + seed)
                pert = sample(kind, n, c, np.sqrt(ref.out_var), rng)
                x = pert.apply(seg.stream.spikes, rng)
                run_all(x, pert.output_bias(n, len(ov)), y, m, "single", {"kind": kind, "seed": seed}, pert.t0)
        for seed in (500, 501):
            rng = np.random.default_rng(1000 * k + seed + 7)
            ib = np.zeros((n, len(ov)))
            bvec = rng.choice([-1, 1], size=len(ov)) * rng.uniform(1.0, 2.0) * np.sqrt(ref.out_var)
            for a in (2000, 6000, 10000):
                ib[a : a + 2000] = bvec
            run_all(seg.stream.spikes, ib, y, m, "recurring_bias", {"seed": seed}, 2000)
        print("fold", k)
    write_json(out / "rows.json", rows)
    print(out)


if __name__ == "__main__":
    main()
