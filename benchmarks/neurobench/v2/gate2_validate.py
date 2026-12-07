"""Artifact-only independent Gate 2 integrity, coverage, timing and metric checks."""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import r2_score

from benchmarks.neurobench.v2.gate1 import sha
from benchmarks.neurobench.v2.gate2 import ROOT, arrays
from neuroshift.v2.correction import FeedbackEvent, feedback_replay, select_predictions


def validate(assessment: Path) -> dict[str, Any]:
    cfg = json.loads((assessment / "config.json").read_text())
    env = json.loads((assessment / "environment.json").read_text())
    design = ROOT / "results/v2/gate2" / Path(env["design_path"]).name
    freeze = json.loads((ROOT / "configs/v2/gate2_assessment.json").read_text())
    checks = []

    def check(name: str, value: bool) -> None:
        checks.append(dict(name=name, passed=bool(value)))

    check("assessment_completed", json.loads((assessment / "status.json").read_text())["status"] == "completed")
    check("design_completed", json.loads((design / "status.json").read_text())["status"] == "completed")
    for name, directory in [("design", design), ("assessment", assessment)]:
        e = json.loads((directory / "environment.json").read_text())
        check(name + "_clean_committed_revision", not e["git"]["dirty"])
        code = subprocess.check_output(["git", "show", e["git"]["commit"] + ":configs/v2/gate2.json"], cwd=ROOT)
        import hashlib

        check(name + "_config_matches_commit", hashlib.sha256(code).hexdigest() == e["config_sha256"])
        read = json.loads((directory / "read_log.json").read_text())
        expected = cfg["final_sources"] if name == "design" else cfg["assessment"]
        check(
            name + "_only_approved_roles",
            set(r["session"] for r in read) == set(expected) and all(r["split"] == "held_in_calib" for r in read),
        )
        manifest = json.loads((directory / "input_manifest.json").read_text())
        hashes = {r["file"]: r["sha256"] for r in manifest["files"]}
        check(name + "_every_input_hash_matches", all(hashes.get(r["file"]) == r["sha256"] for r in read))
    for path, expected in freeze["sha256"].items():
        check("freeze/" + path, sha(design / path) == expected)
    protected = 0
    tree = subprocess.check_output(
        ["git", "ls-tree", "-r", cfg["baseline_commit"], "--", "results"], cwd=ROOT, text=True
    )
    for line in tree.splitlines():
        header, path = line.split("\t", 1)
        actual = subprocess.check_output(["git", "hash-object", "--", path], cwd=ROOT, text=True).strip()
        check("preserved/" + path, actual == header.split()[2])
        protected += 1
    baseline_tags = {
        "v1-research-baseline": "aa4379bf5568fa72a46b5918585c3c97c4899b5a",
        "phase1-dev-baseline": "0ff15be4e916edd1c749f4d32ac8891f49984c9a",
        "v0.2-adaptation-milestone": "5a24fb2a818af29a5f6c699dbd562857a9da530f",
    }
    for tag, value in baseline_tags.items():
        check("tag/" + tag, subprocess.check_output(["git", "rev-parse", tag], cwd=ROOT, text=True).strip() == value)
    total_feedback = 0
    total_rows = 0
    worst = 0.0
    for sid, allocation in itertools.product(cfg["assessment"], cfg["allocations"]):
        folder = assessment / (sid + "_" + allocation)
        z = arrays(folder / "prediction_bank.npz")
        b = arrays(design / f"{allocation}_source_final.npz")
        y, q, m = z["labels"], z["bank"], z["mask"]
        check(
            sid + allocation + "_disjoint_channel_firewall",
            not np.intersect1d(b["a"], b["b"]).size
            and len(b["a"]) + len(b["b"]) == 176
            and b["w"].shape[0] == 4 * len(b["a"])
            and b["movement_w"].shape[0] == 4 * len(b["a"]),
        )
        rowlist = json.loads((folder / "rows.json").read_text())
        total_rows += len(rowlist)
        by = {r["method"]: r for r in rowlist}
        actions = arrays(folder / "actions.npz")
        for name, ch in actions.items():
            if name in ("no_bounds", "no_rate_limit"):
                continue
            p = select_predictions(q, ch)
            r = float(r2_score(y[m], p[m], multioutput="variance_weighted"))
            difference = abs(r - by[name]["r2"])
            worst = max(worst, difference)
            check(sid + "/" + allocation + "/" + name, difference < 2e-10)
        for seconds in cfg["prefix_seconds"]:
            rec = arrays(folder / f"supervised_prefix{seconds}.npz")
            check(
                f"{sid}/{allocation}/prefix{seconds}_label_budget",
                bool(
                    np.all(rec["indices"] < seconds * 50)
                    and np.all(z["eval_mask"][rec["indices"]])
                    and len(rec["indices"]) == by[f"supervised_residual_{seconds}s"]["calibration_label_vectors"]
                ),
            )
            r = float(r2_score(y[m], rec["predictions"][m], multioutput="variance_weighted"))
            check(
                f"{sid}/{allocation}/prefix{seconds}_r2", abs(r - by[f"supervised_residual_{seconds}s"]["r2"]) < 2e-10
            )
        if allocation == "all":
            # The frozen algorithm/source allocation must still reproduce Gate 1 U.
            gate1 = arrays(ROOT / "results/v2/gate1/20261204T230238Z_C0_C1_F0" / f"{sid}_predictions.npz")
            check(sid + "_matches_Gate1_U", bool(np.allclose(q[:, 0], gate1["prefix/60/U"], rtol=2e-7, atol=1e-6)))
            continue
        with gzip.open(folder / "events.json.gz", "rt") as f:
            logs = json.load(f)
        for name, events in logs.items():
            check(
                sid + allocation + name + "_later_window_only",
                all(e["effective_window"] == e["observed_window"] + 1 for e in events),
            )
            check(
                sid + allocation + name + "_action_replays",
                all(actions[name][k + 1] == event["selected"] for k, event in enumerate(events[:-1])),
            )
        rows = json.loads((folder / "feedback_rows.json").read_text())
        total_feedback += len(rows)
        expected = {
            f"{kind}_interval{i}_delay{d}_noise{n}_seed{s}"
            for kind, i, d, n, s in itertools.product(
                cfg["feedback_types"],
                cfg["feedback_intervals"],
                cfg["feedback_delays"],
                cfg["feedback_noise"],
                cfg["seeds"],
            )
        }
        check(
            sid + allocation + "_complete_feedback_grid",
            set(r["method"] for r in rows) == expected and len(rows) == len(expected),
        )
        fb = arrays(folder / "feedback_actions.npz")
        # Recompute every feedback R² through independent sklearn, without raw data.
        denominator = np.sum((y[m] - y[m].mean(0)) ** 2)
        sse = np.zeros((len(next(iter(fb.values()))), 5))
        for k in range(len(sse)):
            mm = m[k * 50 : (k + 1) * 50]
            yy = y[k * 50 : (k + 1) * 50][mm]
            qq = q[k * 50 : (k + 1) * 50, :5][mm]
            sse[k] = np.sum((yy[:, None] - qq) ** 2, axis=(0, 2))
        for row in rows:
            ch = fb[row["method"]]
            r = 1 - float(sse[np.arange(len(ch)), ch].sum() / denominator)
            check(sid + allocation + "/" + row["method"], abs(r - row["r2"]) < 2e-10)
        with gzip.open(folder / "feedback_events.jsonl.gz", "rt") as f:
            for line in f:
                rec = json.loads(line)
                name = rec["policy"]
                check(
                    sid + allocation + "/" + name + "_event_timing",
                    all(e["available_window"] > e["window"] for e in rec["schedule"]),
                )
                check(
                    sid + allocation + "/" + name + "_update_availability",
                    all(u["event"] < u["window"] for u in rec["updates"]),
                )
                if "_interval15_delay5_noise0_seed0" in name:
                    kind = name.split("_")[0]
                    events = [
                        FeedbackEvent(e["window"], e["available_window"], kind, e["candidate"], np.array(e["payload"]))
                        for e in rec["schedule"]
                        if e["eligible"]
                    ]
                    ch, _ = feedback_replay(events, kind, len(sse))
                    check(sid + allocation + "/" + name + "_replayed_learning", np.array_equal(ch, fb[name]))
    expected = (
        len(cfg["feedback_allocations"])
        * len(cfg["assessment"])
        * len(
            list(
                itertools.product(
                    cfg["feedback_types"],
                    cfg["feedback_intervals"],
                    cfg["feedback_delays"],
                    cfg["feedback_noise"],
                    cfg["seeds"],
                )
            )
        )
    )
    check("feedback_complete_all_sessions_partitions", total_feedback == expected)
    resource_files = list((ROOT / "results/v2/gate2").glob("*/resources.json"))
    recorded_cpu = sum(json.loads(p.read_text())["cpu_seconds"] for p in resource_files)
    artifact_bytes = sum(p.stat().st_size for p in (ROOT / "results/v2/gate2").rglob("*") if p.is_file())
    check("recorded_CPU_within_budget", recorded_cpu < cfg["budget"]["cpu_seconds"])
    check("artifacts_within_budget", artifact_bytes < cfg["budget"]["scratch_bytes"])
    return dict(
        all_checks_pass=all(r["passed"] for r in checks),
        checks=checks,
        protected_prior_result_files=protected,
        comparison_rows=total_rows,
        feedback_rows=total_feedback,
        max_r2_discrepancy=worst,
        recorded_cpu_seconds=recorded_cpu,
        artifact_bytes=artifact_bytes,
        research_revision=env["git"]["commit"],
        design_revision=json.loads((design / "environment.json").read_text())["git"]["commit"],
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("assessment", type=Path)
    args = ap.parse_args()
    result = validate(args.assessment)
    print(json.dumps(result, indent=2))
    if not result["all_checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
