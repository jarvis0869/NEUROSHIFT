"""Hypothesis verdicts from stored final-evaluation artifacts, using the rules frozen in the config.

Statistics are session-level (n = 7). Windows and bins are never treated as independent.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import binomtest, wilcoxon

TIE = 0.002


def by_config(rows: list[dict[str, Any]], key: str = "r2") -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for r in rows:
        out.setdefault(r["config"], {})[r["session"]] = r[key]
    return out


def paired(a: dict[str, float], b: dict[str, float], seed: int = 0, draws: int = 10_000) -> dict[str, Any]:
    """Session-level paired comparison of b against a (b - a).

    Relative change is undefined for a nonpositive baseline mean R². Return None
    (JSON null) in that case; absolute differences remain the primary statistic.
    """
    sess = sorted(a, key=lambda s: int(s[1:]))
    d = np.array([b[s] - a[s] for s in sess])
    baseline_mean = float(np.mean([a[s] for s in sess]))
    out: dict[str, Any] = {
        "sessions": sess,
        "diff": d.tolist(),
        "n": len(d),
        "mean": float(d.mean()),
        "median": float(np.median(d)),
        "n_better": int((d > 0).sum()),
        "n_worse": int((d < 0).sum()),
        "relative_mean_pct": float(100 * d.mean() / baseline_mean) if baseline_mean > 0 else None,
    }
    nz = d[d != 0]
    out["sign_test_p_two_sided"] = (
        float(binomtest(int((nz > 0).sum()), len(nz), 0.5).pvalue) if len(nz) else float("nan")
    )
    out["wilcoxon_exact_p_two_sided"] = float(wilcoxon(d, method="exact").pvalue) if len(nz) else float("nan")
    rng = np.random.default_rng(seed)
    boots = rng.choice(d, size=(draws, len(d)), replace=True).mean(axis=1)
    out["bootstrap_ci95_mean"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    return out


def harm_share(rows: list[dict[str, Any]], cfgname: str) -> float:
    rs = [r for r in rows if r["config"] == cfgname]
    return sum(r["harmful_windows"] for r in rs) / max(1, sum(r["windows"] for r in rs))


def detect_verdict(det: list[dict[str, Any]], target: str, scores: list[str]) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for sc in scores:
        v = [r["auroc"] for r in det if r["target"] == target and r["score"] == sc]
        arr = np.array(v, dtype=float)
        res[sc] = {
            "per_session": v,
            "mean": float(np.nanmean(arr)),
            "n_above_0p5": int(np.nansum(arr > 0.5)),
            "meets": bool(np.nanmean(arr) > 0.60 and np.nansum(arr > 0.5) >= 5),
        }
    return res


def compute(
    rows: list[dict[str, Any]], det: list[dict[str, Any]], seed: int = 0, draws: int = 10_000
) -> dict[str, Any]:
    r2 = by_config(rows)
    S, U = r2["S_static"], r2["U_ungated"]
    pu = paired(S, U, seed, draws)
    v: dict[str, Any] = {"paired_U_vs_S": pu}
    if abs(pu["mean"]) < TIE:
        h2 = "tie (not supported)"
    elif pu["n_better"] >= 5 and pu["mean"] >= TIE:
        h2 = "supported"
    else:
        h2 = "not supported"
    v["H2_primary"] = {"verdict": h2, "rule": "U > S in >= 5/7 sessions and mean(U - S) >= 0.002"}
    v["H4_U"] = {
        "verdict": "supported" if min(U.values()) >= min(S.values()) else "not supported",
        "worst_U": min(U.values()),
        "worst_S": min(S.values()),
    }
    gain_u = pu["mean"]
    h3 = {}
    for x in ("G_phase1_gate", "C4_consistency_tol0.0"):
        px = paired(S, r2[x], seed, draws)
        hx, hu = harm_share(rows, x), harm_share(rows, "U_ungated")
        ok = hx < hu and px["mean"] >= 0.5 * gain_u
        h3[x] = {
            "verdict": "supported" if ok else "not supported",
            "harm_share": hx,
            "harm_share_U": hu,
            "mean_gain": px["mean"],
            "half_U_gain": 0.5 * gain_u,
            "paired_vs_S": px,
            "paired_vs_U": paired(U, r2[x], seed, draws),
        }
    v["H3_secondary"] = h3
    G = r2["G_phase1_gate"]
    v["H4_gated"] = {
        "verdict": "supported" if min(G.values()) >= min(S.values()) else "not supported",
        "worst_G": min(G.values()),
        "worst_S": min(S.values()),
    }
    h1 = detect_verdict(det, "window_error", ["shift_diag", "disagreement", "jump"])
    v["H1"] = {
        "verdict": "supported" if any(x["meets"] for x in h1.values()) else "not supported",
        "scores": h1,
        "note": "three scores tested; a pass by one score is not corrected for multiplicity",
    }
    h1b = detect_verdict(det, "correctable_error", ["shift_diag", "disagreement"])
    v["H1b_new"] = {
        "verdict": "supported" if any(x["meets"] for x in h1b.values()) else "not supported",
        "scores": h1b,
        "note": "formulated after development; target uses a label-informed reference (see audit)",
    }
    v["H5"] = {"verdict": "failed on development data; not re-tested"}
    return v


def main() -> None:
    import json
    import sys
    from pathlib import Path

    d = Path(sys.argv[1])
    rows = json.loads((d / "rows.json").read_text())
    det = json.loads((d / "detection.json").read_text())
    import yaml

    cfg = yaml.safe_load((d / "config.json").read_text())
    seeds = cfg["evaluation"]["seeds"]
    res = compute(rows, det, seeds["bootstrap_seed"], seeds["bootstrap_draws"])
    (d / "verdicts.json").write_text(json.dumps(res, indent=1))
    print({k: (x["verdict"] if isinstance(x, dict) and "verdict" in x else "") for k, x in res.items()})


if __name__ == "__main__":
    main()
