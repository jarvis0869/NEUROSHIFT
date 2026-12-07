"""Reject unauthorized scientific scope changes in the unexecuted A2 proposal."""

from __future__ import annotations

import copy
import json
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PROPOSAL = runpy.run_path(str(ROOT / "scripts/check_gate3c_amendment2.py"))
CONFIG, check, validate_config = (PROPOSAL[name] for name in ["CONFIG", "check", "validate_config"])


def test_proposal_preserves_negative_checkpoint_without_raw_access(monkeypatch):
    original = Path.open

    def guarded(self, *args, **kwargs):
        assert "/data/raw/" not in str(self)
        assert "/data/cache/" not in str(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    result = check()
    assert result["execution_approved"] is False
    assert result["new_scientific_fits"] == result["raw_recordings_opened"] == 0
    assert result["historical_result_blobs_preserved"] > 1122


@pytest.mark.parametrize(
    "key,value",
    [
        (("execution_approved",), True),
        (("absolute", "mean_R2_min"), 0.1),
        (("curve", "query_budgets"), [0, 5, 10, 20, 40]),
        (("model", "penalty"), 1),
        (("model", "memory"), True),
        (("model", "source_refit"), True),
        (("execution_gates", "protected_data_approved"), True),
        (("budget", "cpu_seconds"), 14400),
    ],
)
def test_scientific_scope_mutations_rejected(key, value):
    cfg = copy.deepcopy(json.loads(CONFIG.read_text()))
    target = cfg
    for part in key[:-1]:
        target = target[part]
    target[key[-1]] = value
    with pytest.raises(AssertionError):
        validate_config(cfg)
