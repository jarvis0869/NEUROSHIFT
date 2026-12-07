"""End-to-end synthetic smoke of Gate 2C source and development stages (NEUROSHIFT_SLOW=1 to run; about 5 min)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

import benchmarks.neurobench.v2.gate2c as g
from neuroshift.data.synthetic import SyntheticSpec, make_session, make_tuning


@pytest.mark.skipif(os.environ.get("NEUROSHIFT_SLOW") != "1", reason="slow end-to-end smoke")
def test_gate2c_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    spec = SyntheticSpec(n_dims=7, n_bins=16000)
    tun = make_tuning(spec, np.random.default_rng(0))
    drift = np.random.default_rng(9).normal(0, 0.1, 48)
    sess = {f"S{i}": make_session(spec, tun, 10 + i, f"S{i}", offset=drift * i / 5) for i in range(6)}
    meta = {
        "files": [{"session": s, "part": p, "n_bins": 8000} for s in sess for p in (1, 2)],
        "session_bins": {s: 16000 for s in sess},
    }
    man = tmp_path / "m.json"
    man.write_text(json.dumps(meta))
    reads: list[list[str]] = []
    monkeypatch.setattr(g, "load_allowed", lambda ids, _m, log: reads.append(ids) or [sess[i] for i in ids])
    monkeypatch.setattr(g, "MANIFEST", man)
    monkeypatch.setattr(g, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(g, "REPO", tmp_path)
    cfg = json.loads(g.CFG.read_text())
    cfgp = tmp_path / "c.json"
    cfgp.write_text(json.dumps(cfg))
    monkeypatch.setattr(g, "CFG", cfgp)
    src = tmp_path / "results/a_source"
    src.mkdir(parents=True)
    g.stage_source(src, cfg)
    cfg["source_freeze"] = {"path": "results/a_source", "freeze_sha256": g.sha(src / "freeze.json")}
    dev = tmp_path / "results/b_dev"
    dev.mkdir()
    res = g.stage_dev(dev, cfg)
    assert reads == [["S0", "S1"], ["S2", "S3", "S4", "S5"]]
    assert "natural_chronological" in res["B"] and "dropout" in res["N"]
    with pytest.raises(PermissionError):
        g.stage_dev(tmp_path / "results/c_dev", cfg)
