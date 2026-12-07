"""Lock the proposed A3 experiment scope without implementing or running memory."""

from __future__ import annotations

import copy
import json
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MODULE = runpy.run_path(str(ROOT / "scripts/check_gate3c_amendment3.py"))


def test_proposal_is_artifact_only_and_keeps_accepted_F20(monkeypatch):
    original = Path.open

    def guarded(self, *args, **kwargs):
        assert "/data/raw/" not in str(self) and "/data/cache/" not in str(self)
        assert self.suffix != ".mat"
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    result = MODULE["check"]()
    assert result["execution_approved"] is False and result["accepted_F20_preserved"] is True
    assert result["new_memory_policies_evaluated"] == result["new_model_fits"] == result["raw_recordings_opened"] == 0


@pytest.mark.parametrize(
    "path,value",
    [
        (("execution_approved",), True),
        (("primary_id",), "M10"),
        (("accepted_decoder", "penalty"), 1),
        (("accepted_decoder", "noise_variance"), 1),
        (("accepted_decoder", "source_refit"), True),
        (("memory", "prior_copies"), 2),
        (("memory", "history_cap_matches_current_cap"), False),
        (("memory", "teacher_labels_per_date"), 20),
        (("memory", "history_weight_search"), True),
        (("memory", "forgetting"), 0.9),
        (("memory", "prior_or_posterior_as_donor"), True),
        (("memory", "selective_similarity_retrieval"), True),
        (("memory", "zero_current_probe", "self_funded_zero_query_policy"), True),
        (("noninferiority", "future_R2_CI_lower_strictly_greater_than"), -0.1),
        (("harmful_transfer", "drop_adverse_dates"), True),
        (("feedback_reduction", "post_source_target_scalar_ratio_max"), 0.9),
        (("data", "raw_source_access"), True),
        (("budget", "cpu_seconds"), 14400),
        (("execution_gates", "automatic_retries"), 1),
        (("execution_gates", "protected_data_approved"), True),
        (("execution_gates", "diagnostic_rescue"), True),
    ],
)
def test_unapproved_scope_or_weakened_criteria_rejected(path, value):
    cfg = copy.deepcopy(json.loads((ROOT / "configs/v3/gate3c_amendment3.json").read_text()))
    target = cfg
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(AssertionError):
        MODULE["validate_config"](cfg)
