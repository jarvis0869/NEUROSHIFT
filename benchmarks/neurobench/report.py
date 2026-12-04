"""Generate REPORT.md from a run directory. No number is typed by hand.

python -m benchmarks.neurobench.report results/<run_dir>
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon


def _load(d: Path, name: str) -> Any:
    return json.loads((d / name).read_text())


def _fmt(x: float, nd: int = 3) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def paired(a: dict[str, float], b: dict[str, float]) -> dict[str, Any]:
    sess = sorted(set(a) & set(b))
    d = np.array([b[s] - a[s] for s in sess])
    out: dict[str, Any] = {
        "n": len(d),
        "mean_diff": float(d.mean()) if len(d) else float("nan"),
        "better": int((d > 0).sum()),
        "worse": int((d < 0).sum()),
    }
    if len(d) >= 2 and np.any(d != 0):
        out["wilcoxon_p"] = float(wilcoxon(d, method="exact").pvalue) if len(d) <= 25 else float(wilcoxon(d).pvalue)
        rng = np.random.default_rng(0)
        boots = [rng.choice(d, size=len(d), replace=True).mean() for _ in range(10_000)]
        out["boot_ci"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    return out


def build(d: Path) -> str:
    cfg = _load(d, "config.json")
    env = _load(d, "environment.json")
    rows = _load(d, "sessions.json")
    det = _load(d, "detection.json")
    run = _load(d, "run.json")
    prov = "SYNTHETIC (plumbing check, not evidence)" if cfg["data"]["source"] == "synthetic" else "real recordings"

    full = [r for r in rows if "scored_after_s" not in r]
    by: dict[str, dict[str, float]] = defaultdict(dict)
    for r in full:
        by[r["strategy"]][r["session"]] = r["r2"]
    sessions = sorted({r["session"] for r in full}, key=lambda s: (len(s), s))
    lines = [
        f"# NeuroBench report: {cfg['name']}",
        "",
        f"Data: **{prov}**. Generated from `{d.name}` by `benchmarks/neurobench/report.py`.",
        "",
        f"Commit `{env['git']['commit']}`, dirty={env['git']['dirty']}. "
        f"Python {env['env']['python']}, {env['env']['platform']}, {env['env']['cpu_count']} CPUs.",
        "",
        f"Train: {env['data'].get('train', '')}. Test: {env['data'].get('test', '')}.",
        "",
        "## R² per session (FALCON variance-weighted, eval_mask bins)",
        "",
        "| Strategy | " + " | ".join(sessions) + " | mean | worst |",
        "|---|" + "---|" * (len(sessions) + 2),
    ]
    for strat, vals in by.items():
        v = [vals.get(s, float("nan")) for s in sessions]
        lines.append(
            f"| {strat} | "
            + " | ".join(_fmt(x) for x in v)
            + f" | {_fmt(float(np.nanmean(v)))} | {_fmt(float(np.nanmin(v)))} |"
        )
    lines += [
        "",
        "## Paired comparison against A_static (session level)",
        "",
        "| Strategy | n | mean ΔR² | better / worse | exact Wilcoxon p | bootstrap 95% CI (descriptive) |",
        "|---|---|---|---|---|---|",
    ]
    for strat in by:
        if strat == "A_static" or strat.startswith("H_"):
            continue
        p = paired(by["A_static"], by[strat])
        ci = p.get("boot_ci")
        lines.append(
            f"| {strat} | {p['n']} | {_fmt(p['mean_diff'])} | {p['better']} / {p['worse']} | "
            f"{_fmt(p.get('wilcoxon_p', float('nan')))} | "
            f"{'n/a' if ci is None else f'[{ci[0]:.3f}, {ci[1]:.3f}]'} |"
        )

    adapt = [r for r in full if "accepted" in r]
    if adapt:
        lines += [
            "",
            "## Updates and their retrospective effect",
            "",
            "Effect = change in error over the next horizon if the candidate is applied, other things "
            "equal (EXPERIMENT_PROTOCOL.md §4).",
            "",
            "| Strategy | accepted | harmful | beneficial | harmful fraction | rejected | rejected that would "
            "have helped | rejected that would have harmed | rollbacks |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        agg: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for r in adapt:
            for k in (
                "accepted",
                "accepted_harmful",
                "accepted_beneficial",
                "rejected",
                "rejected_would_help",
                "rejected_would_harm",
                "n_rollback",
            ):
                agg[r["strategy"]][k] += int(r.get(k, 0))
        for strat, a in agg.items():
            hf = a["accepted_harmful"] / a["accepted"] if a["accepted"] else float("nan")
            lines.append(
                f"| {strat} | {a['accepted']} | {a['accepted_harmful']} | {a['accepted_beneficial']} | "
                f"{_fmt(hf)} | {a['rejected']} | {a['rejected_would_help']} | {a['rejected_would_harm']} | "
                f"{a['n_rollback']} |"
            )

    st_rows = [r for r in full if "harmful_windows" in r]
    if st_rows:
        lines += [
            "",
            "## Deployed state against static, per 1 s window",
            "",
            "Harmful window: adaptive window error exceeds static by > 0.02 (training-variance units).",
            "",
            "| Strategy | windows | harmful | beneficial | harmful fraction | worst excess error |",
            "|---|---|---|---|---|---|",
        ]
        sv: dict[str, list[dict]] = defaultdict(list)
        for r in st_rows:
            sv[r["strategy"]].append(r)
        for strat, rs in sv.items():
            w = sum(x["windows_scored"] for x in rs)
            h = sum(x["harmful_windows"] for x in rs)
            b = sum(x["beneficial_windows"] for x in rs)
            lines.append(
                f"| {strat} | {w} | {h} | {b} | {_fmt(h / w if w else float('nan'))} | "
                f"{_fmt(max(x['worst_window_excess_error'] for x in rs))} |"
            )
    lines += [
        "",
        "## Do label-free scores predict the static decoder's window error? (H1)",
        "",
        "| Score | " + " | ".join(sessions) + " | mean AUROC | sessions > 0.5 |",
        "|---|" + "---|" * (len(sessions) + 2),
    ]
    for score in ("shift", "disagreement", "jump", "pred_magnitude"):
        vals = {r["session"]: r["auroc"] for r in det if r["score"] == score}
        v = [vals.get(s, float("nan")) for s in sessions]
        lines.append(
            f"| {score} | "
            + " | ".join(_fmt(x) for x in v)
            + f" | {_fmt(float(np.nanmean(v)))} | {int(np.nansum(np.array(v) > 0.5))}/{len(v)} |"
        )

    cut = [r for r in rows if "scored_after_s" in r]
    if cut:
        after = cut[0]["scored_after_s"]
        lines += [
            "",
            f"## Limited supervision (Mode C): all strategies scored after the first {after} s",
            "",
            "| Strategy | label s / session | mean R² | worst |",
            "|---|---|---|---|",
        ]
        g: dict[str, list[float]] = defaultdict(list)
        lab: dict[str, int] = {}
        for r in cut:
            g[r["strategy"]].append(r["r2"])
            lab[r["strategy"]] = r["label_bins"]
        for strat, v in g.items():
            lines.append(
                f"| {strat} | {lab[strat] * 0.02:.0f} | {_fmt(float(np.mean(v)))} | {_fmt(float(np.min(v)))} |"
            )

    lat = [r for r in full if "median_ms_per_window" in r]
    lines += [
        "",
        "## Compute",
        "",
        f"Fit {run['fit_seconds']:.2f} s; total {run['runtime_seconds']:.1f} s; peak traced memory "
        f"{run['peak_traced_mb']:.1f} MB; decoder parameters {run['n_params']}; ensemble {run['n_ensemble']}.",
        "",
        "| Strategy | median ms / window (scores + policy) | p95 ms / window |",
        "|---|---|---|",
    ]
    lt: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for r in lat:
        lt[r["strategy"]].append((r["median_ms_per_window"], r["p95_ms_per_window"]))
    for strat, tv in lt.items():
        lines.append(f"| {strat} | {np.median([x[0] for x in tv]):.2f} | {np.max([x[1] for x in tv]):.2f} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    d = Path(sys.argv[1])
    text = build(d)
    (d / "REPORT.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
