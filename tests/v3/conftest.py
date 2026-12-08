"""Isolate mutable A3 attempt storage; committed-artifact tests use explicit immutable paths.

The original hash-bound pre-data unit tests must also work after an actual run fills
the production directory. A fresh BASE models the initial attempt state without
changing the production preflight, assertions, thresholds or frozen test source.
The completed-directory rejection is tested separately against its real artifacts.
"""

from __future__ import annotations

import pytest

from benchmarks.neurobench.v3 import gate3c_a3


@pytest.fixture(autouse=True)
def isolate_a3_attempt_storage(tmp_path, monkeypatch):
    base = tmp_path / "a3_attempt"
    base.mkdir()
    monkeypatch.setattr(gate3c_a3, "BASE", base)
