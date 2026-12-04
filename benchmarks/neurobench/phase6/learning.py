"""Phase 6: does past experience improve future decoding?

    python -m benchmarks.neurobench.phase6.learning

A. Cross-session warm start (natural data). One decoder trained on S0 decodes S1..S5 in order, as a
   deployed device would. Memory stores each session's final adapted normalisation, keyed by the
   session's mean rate vector over its first 2 s. A new session starts from: training norm (cold U),
   the previous session's state (last-state), or the retrieved nearest state (episodic memory).
   Design sessions: S1-S3; validation: S4, S5.
B. Recurring errors (injected). On S4/S5 tails, the same output bias or dropout recurs three times
   (40 s on, 40 s off). Memoryless T vs T with memory. Unseen check: a different bias each time.
C. Retention. After the sequence, revisit S1's first 30 s with last-state vs retrieved state.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import r2_score

from benchmarks.neurobench.phase2.compare import ALPHA, CFG
from benchmarks.neurobench.phase2.root_cause import REPO, load
from benchmarks.neurobench.phase3.detection import tail
from benchmarks.neurobench.phase4.attribution import make_fold, segment
from benchmarks.neurobench.phase5.correction import build_meta, pm_bins, wins_err
from neuroshift.attribution import attribution_features
from neuroshift.correction import Components, run_loop
from neuroshift.decoders.linear import fit_linear, train_mask
from neuroshift.detection.features import DetectorReference
from neuroshift.preprocessing.causal import NormParams, smooth
from neuroshift.telemetry.record import environment, git_state, new_run_dir, write_json

W = 50


def r2(p, y, m):
    return float(r2_score(y[m], p[m], multioutput="variance_weighted")) if m.sum() > 100 else float("nan")


def final_norm(spikes, dec, start: NormParams, lookback=1500, blend=0.5):
    """State of U at the end of a stream (replays U's update rule)."""
    s = smooth(spikes, dec.cfg)
    norm = start.copy()
    for b in range(500, len(s) + 1, W):
        x = s[max(0, b - lookback) : b]
        norm = NormParams(
            (1 - blend) * norm.mean + blend * x.mean(0), np.maximum((1 - blend) * norm.std + blend * x.std(0), 1e-3)
        )
    return norm


def part_a(held) -> dict[str, Any]:
    dec = fit_linear(held[:1], CFG, ALPHA)
    ref = DetectorReference.build(held[:1], dec)
    memory: list[tuple[np.ndarray, NormParams, str]] = []
    last: NormParams | None = None
    res: dict[str, Any] = {}
    for k in range(1, 6):
        sess = held[k]
        sp, y, m = sess.stream.spikes, sess.labels.kinematics, sess.labels.eval_mask
        pm = pm_bins(sp, dec, ref)
        key = sp[:100].mean(0)
        starts = {"cold_U": None, "last_state": last}
        if memory:
            d = [np.linalg.norm(np.log(key + 1e-2) - np.log(kk + 1e-2)) for kk, _, _ in memory]
            starts["retrieved"] = memory[int(np.argmin(d))][1]
            starts["consolidated_mean"] = NormParams(
                np.mean([n.mean for _, n, _ in memory], 0), np.mean([n.std for _, n, _ in memory], 0)
            )
        row = {}
        for name, st in starts.items():
            if name != "cold_U" and st is None:
                continue
            p = run_loop(sp, dec, Components(), pm, None, warm_norm=st).predictions
            n10, n30 = int(10 / 0.02), int(30 / 0.02)
            idx = np.arange(len(p))
            row[name] = {
                "r2_first10s": r2(p, y, m & (idx < n10)),
                "r2_first30s": r2(p, y, m & (idx < n30)),
                "r2_full": r2(p, y, m),
            }
        res[sess.session_id] = {"split": "design" if k <= 3 else "validation", **row}
        fn = final_norm(sp, dec, dec.norm)
        memory.append((key, fn, sess.session_id))
        last = fn
    # C. retention: revisit S1 after S5
    s1 = held[1]
    sp, y, m = s1.stream.spikes, s1.labels.kinematics, s1.labels.eval_mask
    pm = pm_bins(sp, dec, ref)
    key = sp[:100].mean(0)
    d = [np.linalg.norm(np.log(key + 1e-2) - np.log(kk + 1e-2)) for kk, _, _ in memory]
    retrieved = memory[int(np.argmin(d))]
    n30 = int(30 / 0.02)
    idx = np.arange(len(sp))
    ret = {}
    for name, st in (("cold_U", None), ("last_state_after_S5", last), ("retrieved", retrieved[1])):
        p = run_loop(sp, dec, Components(), pm, None, warm_norm=st).predictions
        ret[name] = {"r2_first30s": r2(p, y, m & (idx < n30)), "r2_full": r2(p, y, m)}
    ret["retrieved_session"] = retrieved[2]
    return {"warm_start": res, "retention_revisit_S1": ret}


def part_b(held, att, gain, rest_ref) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in (4, 5):
        dec, ref, ts = make_fold(held, k)
        ov = np.concatenate([s.labels.kinematics[train_mask(s)] for s in held[:k]]).var(axis=0)
        seg = segment(held[k], 5000, 14000)
        n, c = seg.stream.spikes.shape
        y, m = seg.labels.kinematics, seg.labels.eval_mask
        on = [(2000 + i * 4000, 2000 + i * 4000 + 2000) for i in range(3)]  # 40 s on, 40 s off, x3
        for kind in ("bias", "dropout", "bias_unseen"):
            for seed in (300, 301, 302):
                rng = np.random.default_rng(1000 * k + seed)
                x = seg.stream.spikes.astype(float).copy()
                ib = np.zeros((n, len(ov)))
                ch = rng.choice(c, size=int(0.3 * c), replace=False)
                bvec = rng.choice([-1, 1], size=len(ov)) * rng.uniform(1.0, 2.0) * np.sqrt(ref.out_var)
                for i, (a, b) in enumerate(on):
                    if kind == "dropout":
                        x[a:b, ch] = 0
                    elif kind == "bias":
                        ib[a:b] = bvec
                    else:  # a different bias each time: memory should not help, and must not hurt
                        ib[a:b] = rng.choice([-1, 1], size=len(ov)) * rng.uniform(1.0, 2.0) * np.sqrt(ref.out_var)
                pmx = pm_bins(x, dec, ref)
                labx = list(
                    att.predict(attribution_features(x, dec.predict_smoothed(smooth(x, CFG)) + ib, dec, ref, ts, W))
                )
                for name, comp in (
                    ("T_memoryless", Components(targeted=True)),
                    ("T_memory", Components(targeted=True, memory=True)),
                ):
                    mem: dict = {}
                    p = run_loop(
                        x,
                        dec,
                        comp,
                        pmx,
                        labx,
                        gain,
                        ts.mean_counts,
                        injected_bias=ib,
                        rest_ref=rest_ref,
                        memory_state=mem,
                    ).predictions
                    e = wins_err(p, y, m, ov)
                    per = []
                    for a, b in on:
                        ka, kb = a // W, b // W
                        ev = e[ka:kb]
                        good = np.flatnonzero(np.convolve(np.nan_to_num(ev), np.ones(5) / 5, mode="valid") < 1.0)
                        per.append(
                            {
                                "r2_event": r2(p, y, m & (np.arange(n) >= a) & (np.arange(n) < b)),
                                "mean_window_error": float(np.nanmean(ev)),
                                "latency_to_err_below_1_s": float(good[0] * W * 0.02) if good.size else float("nan"),
                            }
                        )
                    out.setdefault(f"{kind}/{name}", []).append(
                        {"fold": k, "seed": seed, "occurrences": per, "r2_full": r2(p, y, m)}
                    )
    return out


def main() -> None:
    held, _ = load()
    out = new_run_dir(REPO / "results/phase6/learning", "learning")
    write_json(out / "environment.json", {"env": environment(), "git": git_state(REPO)})
    res = {"A_C": part_a(held)}
    att, gain, rest_ref = build_meta(held)
    res["B"] = part_b(held, att, gain, rest_ref)
    write_json(out / "learning.json", res)
    print(out)


if __name__ == "__main__":
    main()
