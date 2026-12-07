"""End-to-end synthetic smoke for Gate 2C amendment 2 (NEUROSHIFT_SLOW=1 to run)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

import benchmarks.neurobench.v2.gate2c as g
import benchmarks.neurobench.v2.gate2c_a2 as a2
from neuroshift.data.synthetic import SyntheticSpec, make_session, make_tuning


@pytest.mark.skipif(os.environ.get("NEUROSHIFT_SLOW") != "1", reason="slow end-to-end smoke")
def test_amendment2_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    spec = SyntheticSpec(n_dims=7, n_bins=16000)
    tun = make_tuning(spec, np.random.default_rng(0))
    sess = {f"S{i}": make_session(spec, tun, 10 + i, f"S{i}") for i in range(6)}
    meta = {
        "files": [{"session": s, "part": p, "n_bins": 8000} for s in sess for p in (1, 2)],
        "session_bins": {s: 16000 for s in sess},
    }
    man = tmp_path / "m.json"
    man.write_text(json.dumps(meta))
    reads: list[list[str]] = []

    def fake(ids, _m, log):
        reads.append(ids)
        return [sess[i] for i in ids]

    for mod in (g, a2):
        monkeypatch.setattr(mod, "load_allowed", fake)
        monkeypatch.setattr(mod, "REPO", tmp_path)
        monkeypatch.setattr(mod, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(g, "MANIFEST", man)
    cfg = json.loads(g.CFG.read_text())
    src = tmp_path / "results/a_source"
    src.mkdir(parents=True)
    g.stage_source(src, cfg)
    cfg["source_freeze"] = {"path": "results/a_source", "freeze_sha256": g.sha(src / "freeze.json")}
    gc = tmp_path / "gc.json"
    gc.write_text(json.dumps(cfg))
    monkeypatch.setattr(g, "CFG", gc)
    cfg2 = json.loads(a2.CFG.read_text())
    ac = tmp_path / "a2.json"
    ac.write_text(json.dumps(cfg2))
    monkeypatch.setattr(a2, "CFG", ac)
    s2 = tmp_path / "results/b_source2"
    s2.mkdir()
    summ = a2.stage_source2(s2, cfg2)
    assert set(summ["c_L"]) == {"1", "5", "25", "50"}
    cfg2["source2_freeze"] = {"path": "results/b_source2", "freeze_sha256": g.sha(s2 / "freeze.json")}
    dev = tmp_path / "results/c_dev2B"
    dev.mkdir()
    crit = a2.stage_dev2B(dev, cfg2)
    assert {f"D{i}" for i in range(1, 9)} <= set(crit)
    assert reads[-1] == ["S2", "S3", "S4", "S5"] and ["S0", "S1"] in reads
    with pytest.raises(PermissionError):
        a2.stage_dev2B(tmp_path / "results/d_dev2B", cfg2)
