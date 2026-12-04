"""Phase 5: targeted correction vs the strongest baseline (ungated adaptation U).

    python -m benchmarks.neurobench.phase5.correction

Meta-models (attributor, gain table, rest reference) are fit on design folds S1-S3 only.
Validation: S4, S5 tails, natural streams and perturbed segments (seeds 200-202).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import r2_score

from benchmarks.neurobench.phase2.compare import CFG
from benchmarks.neurobench.phase2.root_cause import REPO, load
from benchmarks.neurobench.phase3.detection import tail
from benchmarks.neurobench.phase4.attribution import SEG, make_fold, run_kind, segment
from neuroshift.attribution import Attributor, attribution_features
from neuroshift.correction import Components, GainTable, run_loop
from neuroshift.decoders.linear import train_mask
from neuroshift.perturb import KNOWN, UNSEEN, sample
from neuroshift.preprocessing.causal import features_from_smoothed, smooth
from neuroshift.telemetry.record import environment, git_state, new_run_dir, write_json

W = 50
POLICIES = {
    "S_static": Components(renorm=False),
    "U_ungated": Components(),
    "U+gain": Components(gain=True),
    "T_targeted": Components(targeted=True),
    "T_targeted+gain": Components(targeted=True, gain=True),
}


def pm_bins(spikes, dec, ref):
    return ref.move_clf.predict_proba(features_from_smoothed(smooth(spikes, CFG), dec.norm, CFG))[:, 1]


def build_meta(held):
    """Attributor, gain table and rest reference from design folds only."""
    X, y, P, Y, PM, M = [], [], [], [], [], []
    rest_outs = []
    for k in (1, 2, 3):
        dec, ref, ts = make_fold(held, k)
        sess = segment(held[k], 0, SEG)
        for kind in KNOWN:
            for seed in range(3):
                F, _ = run_kind(sess, dec, ref, ts, kind, 1000 * k + seed)
                X.append(F)
                y += [kind] * len(F)
        full = held[k]
        pm = pm_bins(full.stream.spikes, dec, ref)
        lg = run_loop(full.stream.spikes, dec, Components(), pm, None)
        P.append(lg.predictions)
        Y.append(full.labels.kinematics)
        PM.append(pm)
        M.append(full.labels.eval_mask)
        for s in held[:k]:
            ps = dec.predict_smoothed(smooth(s.stream.spikes, CFG))
            rest_outs.append(ps[pm_bins(s.stream.spikes, dec, ref) < 0.3])
    att = Attributor(KNOWN).fit(np.concatenate(X), np.array(y))
    gain = GainTable.fit(np.concatenate(P), np.concatenate(Y), np.concatenate(PM), np.concatenate(M))
    return att, gain, np.concatenate(rest_outs).mean(0)


def wins_err(pred, y, m, ov):
    K = int(np.ceil(len(pred) / W))
    e = np.full(K, np.nan)
    for k in range(K):
        a, b = k * W, min((k + 1) * W, len(pred))
        mm = m[a:b]
        if mm.mean() >= 0.5:
            e[k] = float(np.mean((y[a:b][mm] - pred[a:b][mm]) ** 2 / ov))
    return e


def r2(pred, y, m):
    return float(r2_score(y[m], pred[m], multioutput="variance_weighted")) if m.sum() > 100 else float("nan")


def main() -> None:
    held, _ = load()
    out = new_run_dir(REPO / "results/phase5/correction", "correction")
    write_json(out / "environment.json", {"env": environment(), "git": git_state(REPO)})
    att, gain, rest_ref = build_meta(held)
    write_json(out / "meta.json", {"gain_edges": gain.edges, "gains": gain.gains, "rest_ref": rest_ref, "tau": att.tau})
    rows: list[dict[str, Any]] = []
    for k in (4, 5):
        dec, ref, ts = make_fold(held, k)
        ov = np.concatenate([s.labels.kinematics[train_mask(s)] for s in held[:k]]).var(axis=0)
        # natural stream
        nat = tail(held[k], 5000)
        sp = nat.stream.spikes
        pm = pm_bins(sp, dec, ref)
        lab = list(att.predict(attribution_features(sp, dec.predict_smoothed(smooth(sp, CFG)), dec, ref, ts, W)))
        base = None
        for name, comp in POLICIES.items():
            lg = run_loop(sp, dec, comp, pm, lab, gain, ts.mean_counts, rest_ref=rest_ref)
            e = wins_err(lg.predictions, nat.labels.kinematics, nat.labels.eval_mask, ov)
            if name == "U_ungated":
                base = e
            targ = sum(any(a.startswith(("fill", "hold", "debias")) for a in acts) for acts in lg.interventions)
            rows.append(
                {
                    "fold": k,
                    "stream": "natural",
                    "policy": name,
                    "r2": r2(lg.predictions, nat.labels.kinematics, nat.labels.eval_mask),
                    "targeted_interventions": int(targ),
                    "windows": len(e),
                    "_e": e,
                }
            )
        for r in rows:
            if r["fold"] == k and r["stream"] == "natural":
                d = r.pop("_e") - base
                r["harmful_windows_vs_U"] = int(np.nansum(d > 0.02))
        # perturbed segments
        seg = segment(held[k], 5000, SEG)
        y, m = seg.labels.kinematics, seg.labels.eval_mask
        clean_pm = pm_bins(seg.stream.spikes, dec, ref)
        clean_U = run_loop(seg.stream.spikes, dec, Components(), clean_pm, None).predictions
        e_clean = wins_err(clean_U, y, m, ov)
        for kind in [c for c in KNOWN if c != "none"] + UNSEEN:
            for seed in range(200, 203):
                rng = np.random.default_rng(1000 * k + seed)
                n, c = seg.stream.spikes.shape
                pert = sample(kind, n, c, np.sqrt(ref.out_var), rng)
                x = pert.apply(seg.stream.spikes, rng)
                ib = pert.output_bias(n, len(ov))
                pmx = pm_bins(x, dec, ref)
                labx = list(
                    att.predict(attribution_features(x, dec.predict_smoothed(smooth(x, CFG)) + ib, dec, ref, ts, W))
                )
                k0 = pert.t0 // W
                post = np.arange(n) >= pert.t0
                pre = ~post
                pols = dict(POLICIES)
                if kind in KNOWN:
                    pols["O_oracle_cause"] = Components(oracle_cause=kind)
                res_e = {}
                for name, comp in pols.items():
                    lg = run_loop(
                        x,
                        dec,
                        comp,
                        pmx,
                        labx,
                        gain,
                        ts.mean_counts,
                        injected_bias=ib,
                        rest_ref=rest_ref,
                        oracle_t0=pert.t0,
                    )
                    e = wins_err(lg.predictions, y, m, ov)
                    res_e[name] = e
                    diff = e[k0:] - e_clean[k0:]
                    roll = np.convolve(np.nan_to_num(diff), np.ones(10) / 10, mode="valid")
                    rec = np.flatnonzero(roll < 0.05)
                    first_hold = next(
                        (
                            i
                            for i, a in enumerate(lg.interventions)
                            if i >= k0 and any(t.startswith(("fill", "hold", "debias")) for t in a)
                        ),
                        None,
                    )
                    rows.append(
                        {
                            "fold": k,
                            "stream": "perturbed",
                            "kind": kind,
                            "seed": seed,
                            "policy": name,
                            "r2": r2(lg.predictions, y, m),
                            "r2_stable": r2(lg.predictions, y, m & pre),
                            "r2_event": r2(lg.predictions, y, m & post),
                            "recovered": bool(rec.size),
                            "recovery_latency_s": float(rec[0] * W * 0.02) if rec.size else float("nan"),
                            "correct_attribution_frac": float(np.mean(np.array(labx[k0 + 5 :]) == kind))
                            if kind in KNOWN
                            else float("nan"),
                            "first_targeted_intervention_s": float((first_hold - k0) * W * 0.02)
                            if first_hold is not None
                            else float("nan"),
                        }
                    )
                for r in rows[-len(pols) :]:
                    d = res_e[r["policy"]][k0:] - res_e["U_ungated"][k0:]
                    r["harmful_windows_vs_U"] = int(np.nansum(d > 0.02))
                    r["helpful_windows_vs_U"] = int(np.nansum(d < -0.02))
        print("fold", k, "done")
    write_json(out / "rows.json", rows)
    print(out)


if __name__ == "__main__":
    main()


def design_check() -> None:
    """Natural design tails (S2, S3 from bin 12,000: outside the attributor's training segment)."""
    import sys

    held, _ = load()
    att, gain, rest_ref = build_meta(held)
    for k in (2, 3):
        dec, ref, ts = make_fold(held, k)
        nat = tail(held[k], 12000)
        sp = nat.stream.spikes
        pm = pm_bins(sp, dec, ref)
        lab = list(att.predict(attribution_features(sp, dec.predict_smoothed(smooth(sp, CFG)), dec, ref, ts, W)))
        for name, comp in POLICIES.items():
            lg = run_loop(sp, dec, comp, pm, lab, gain, ts.mean_counts, rest_ref=rest_ref)
            print(
                k,
                name,
                round(r2(lg.predictions, nat.labels.kinematics, nat.labels.eval_mask), 4),
                sum(any(a.startswith(("fill", "hold", "debias")) for a in x) for x in lg.interventions),
                file=sys.stdout,
            )
