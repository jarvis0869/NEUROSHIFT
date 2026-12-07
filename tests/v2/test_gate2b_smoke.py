"""End-to-end synthetic smoke of the Gate 2B source freeze and Experiment A stages (no real data)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import benchmarks.neurobench.v2.gate2b as g
from benchmarks.neurobench.v2.gate2b_data import STAGE_SESSIONS
from neuroshift.data.synthetic import SyntheticSpec, make_session, make_tuning


class _Budget:
    def __init__(self, *_a, **_k) -> None:
        pass

    def check(self) -> None:
        return None


def test_source_then_A_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    spec = SyntheticSpec(n_dims=7, n_bins=26000)
    tuning = make_tuning(spec, np.random.default_rng(0))
    drift = np.random.default_rng(9).normal(0, 0.15, 48)
    sess = {f"S{i}": make_session(spec, tuning, 10 + i, f"S{i}", offset=drift * i / 3) for i in range(4)}
    meta = {
        "files": [{"session": s, "part": p, "n_bins": 13000} for s in sess for p in (1, 2)],
        "session_bins": {s: 26000 for s in sess},
    }
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps(meta))
    cfg = json.loads(g.CFG.read_text())
    cfg["bootstrap"]["draws"] = 50
    reads: list[list[str]] = []

    def fake_read(ids, _meta, log, stage):
        assert set(ids) <= set(STAGE_SESSIONS[stage])
        reads.append(ids)
        return [sess[i] for i in ids]

    monkeypatch.setattr(g, "read", fake_read)
    monkeypatch.setattr(g, "MANIFEST", man)
    monkeypatch.setattr(g, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(g, "REPO", tmp_path)
    monkeypatch.setattr(g, "Budget", _Budget)
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg))
    monkeypatch.setattr(g, "CFG", cfg_path)
    src = tmp_path / "results/x_source"
    src.mkdir(parents=True)
    summary = g.stage_source(src, cfg)
    assert reads == [["S0", "S1"]]
    assert set(summary["selected"]) >= {"A0", "A1", "movement", "time", "history"}
    rec = json.loads((src / "freeze.json").read_text())
    assert "frozen.pkl" in rec["artifacts"] and "fits/pipeline_final.npz" in rec["artifacts"]
    cfg["source_freeze"] = {"path": "results/x_source", "freeze_sha256": g.sha(src / "freeze.json")}
    out = tmp_path / "results/y_A"
    out.mkdir()
    gate = g.stage_A(out, cfg)
    assert reads[-1] == ["S2", "S3"]
    assert set(gate["tiers"]) == {"A0", "A1_seed0"} and isinstance(gate["A_passed"], bool)
    rows = json.loads((out / "rows.json").read_text())
    assert {"S2", "S3"} == set(rows)
    # One-shot: a second A attempt is refused; a tampered freeze is refused.
    with pytest.raises(PermissionError):
        g.stage_A(tmp_path / "results/z_A", cfg)
    (src / "frozen.pkl").write_bytes(b"tampered")
    with pytest.raises(ValueError):
        g.verify_freeze(cfg)
