"""Final-evaluation pipeline: guards, one-shot rule, end-to-end on synthetic data, verdict rules."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from benchmarks.neurobench.final import evaluate as E
from benchmarks.neurobench.final.verdicts import compute, paired

CFG_PATH = Path(__file__).parents[2] / "configs/h1_final.yaml"


def load_cfg():
    return yaml.safe_load(CFG_PATH.read_text())


def _walk(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from _walk(v, f"{prefix}{k}.")
        else:
            yield f"{prefix}{k}", v


def test_final_config_has_no_unset_values():
    assert not [k for k, v in _walk(load_cfg()) if v is None]


def test_guards(monkeypatch):
    cfg = load_cfg()
    monkeypatch.delenv(E.HELDOUT_ENV, raising=False)
    with pytest.raises(PermissionError):
        E.check_approved({**cfg, "approved": False})
    with pytest.raises(PermissionError, match=E.HELDOUT_ENV):
        E.check_approved({**cfg, "approved": True})


def test_one_shot_rule(tmp_path):
    att = tmp_path / "ATTEMPTS.jsonl"
    rec = E.check_attempts(att, "abc", None)
    att.write_text(json.dumps(rec) + "\n")
    with pytest.raises(PermissionError, match="runs once"):
        E.check_attempts(att, "abc", None)
    with pytest.raises(PermissionError, match="identical"):
        E.check_attempts(att, "different", "network failure")
    assert E.check_attempts(att, "abc", "network failure")["attempt"] == 2


def test_run_final_end_to_end_on_synthetic(tmp_path, syn):
    """The exact computation of the reserved run, on synthetic sessions (plumbing only)."""
    cfg = load_cfg()
    cfg["decoder"]["alpha"] = 5.0
    cfg["strategies"]["fewshot"]["alpha"] = 5.0
    cfg["strategies"]["fewshot"]["budgets_s"] = [5, 10]
    cfg["evaluation"]["fewshot_scored_after_s"] = 10
    train = syn["train"]
    test = [s for s in syn["test"]] * 4  # 8 streams so verdict statistics have n >= 7
    test = [
        type(s)(
            type(s.stream)(**{**s.stream.__dict__, "session_id": f"S{i}"}),
            type(s.labels)(**{**s.labels.__dict__, "session_id": f"S{i}"}),
            s.split,
        )
        for i, s in enumerate(test)
    ]
    E.run_final(cfg, train, test, tmp_path)
    rows = json.loads((tmp_path / "rows.json").read_text())
    det = json.loads((tmp_path / "detection.json").read_text())
    arr = np.load(tmp_path / "arrays.npz")
    configs = {r["config"] for r in rows}
    assert {"S_static", "U_ungated", "G_phase1_gate", "C4_consistency_tol0.0", "R_reference_pooled"} <= configs
    # identical evaluation bins: every strategy has an r2_after_cut on the same cut
    assert all("r2_after_cut" in r for r in rows)
    # per-window accept arrays align with windows for every adaptive strategy
    for r in rows:
        if "updates" in r:
            acc = arr[f"{r['session']}/{r['config']}/accept"]
            assert len(acc) == len(arr[f"{r['session']}/bounds"])
            assert acc.sum() == r["updates"]
    v = compute([r for r in rows], det)
    assert v["H2_primary"]["verdict"] in ("supported", "not supported", "tie (not supported)")


def test_paired_statistics_known_values():
    a = {f"S{i}": 0.0 for i in range(6, 13)}
    b = {f"S{i}": 0.1 for i in range(6, 13)}
    p = paired(a, b)
    assert p["n_better"] == 7 and p["mean"] == pytest.approx(0.1)
    assert p["wilcoxon_exact_p_two_sided"] == pytest.approx(2 / 2**7)
    assert p["sign_test_p_two_sided"] == pytest.approx(2 / 2**7)
    assert p["relative_mean_pct"] is None


@pytest.mark.parametrize("baseline, expected", [(0.0, None), (-0.1, None), (0.2, 50.0)])
def test_relative_change_handles_nonpositive_r2_without_warnings(baseline, expected):
    a = {f"S{i}": baseline for i in range(7)}
    b = {s: v + 0.1 for s, v in a.items()}
    with np.errstate(divide="raise", invalid="raise"):
        result = paired(a, b)
    assert result["mean"] == pytest.approx(0.1)
    if expected is None:
        assert result["relative_mean_pct"] is None
        assert '"relative_mean_pct": null' in json.dumps(result)
    else:
        assert result["relative_mean_pct"] == pytest.approx(expected)


def test_verdicts_figures_and_report_run_on_synthetic_output(tmp_path, syn):
    """Report and figure generators consume exactly the artifacts run_final writes."""
    import shutil

    from benchmarks.neurobench.final import figures, report
    from benchmarks.neurobench.final.verdicts import compute

    cfg = load_cfg()
    cfg["decoder"]["alpha"] = 5.0
    cfg["strategies"]["fewshot"]["alpha"] = 5.0
    cfg["evaluation"]["fewshot_scored_after_s"] = 30
    test = []
    for i in range(7):
        s = syn["test"][i % 2]
        test.append(
            type(s)(
                type(s.stream)(**{**s.stream.__dict__, "session_id": f"S{i + 6}"}),
                type(s.labels)(**{**s.labels.__dict__, "session_id": f"S{i + 6}"}),
                s.split,
            )
        )
    run = tmp_path / "run"
    run.mkdir()
    E.run_final(cfg, syn["train"], test, run)
    rows = json.loads((run / "rows.json").read_text())
    det = json.loads((run / "detection.json").read_text())
    (run / "verdicts.json").write_text(json.dumps(compute(rows, det)))
    (run / "environment.json").write_text(
        json.dumps(
            {
                "attempt": {"attempt": 1},
                "git": {"commit": "0" * 40, "dirty": False},
                "config_sha256": "x",
                "cache_sha256": {"held_in_calib": "a" * 64, "held_out_calib": "b" * 64},
                "env": {"python": "3", "platform": "p", "cpu_count": 1},
            }
        )
    )
    dev = tmp_path / "dev"
    dev.mkdir()
    shutil.copy(run / "rows.json", dev / "rows.json")
    import sys

    sys.argv = ["figures", str(run)]
    figures.main()
    assert len(list((run / "figures").glob("*.png"))) == 8
    text = report.build(run, dev)
    assert "Exposure notice" in text and "S12" in text
    assert "n/a" in text  # synthetic baselines include nonpositive R²
