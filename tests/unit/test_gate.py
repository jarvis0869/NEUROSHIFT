import numpy as np

from neuroshift.policy.gate import Gate, GateConfig, ungated_config
from neuroshift.preprocessing.causal import NormParams

ref = NormParams(np.zeros(3), np.ones(3))


def gate(**kw):
    return Gate(GateConfig(**kw), ref)


def test_observe_before_minimum_window():
    d = gate(min_observation_bins=100).decide(50, shift=9, dis_current=1, dis_candidate=0.1)
    assert d.action == "OBSERVE"


def test_trigger_blocks_when_quiet():
    g = gate(min_observation_bins=0, shift_trigger=1.0, disagreement_trigger=0.5)
    assert g.decide(10, shift=0.5, dis_current=0.2, dis_candidate=0.0).action == "CONTINUE"
    assert g.decide(10, shift=2.0, dis_current=0.2, dis_candidate=0.0).action == "ACCEPT"


def test_acceptance_requires_margin():
    g = gate(min_observation_bins=0, accept_margin=0.1)
    assert g.decide(10, 1, dis_current=1.0, dis_candidate=0.95).action == "REJECT"
    assert g.decide(10, 1, dis_current=1.0, dis_candidate=0.85).action == "ACCEPT"


def test_budget():
    g = gate(min_observation_bins=0, max_updates=1)
    assert g.decide(10, 1, 1.0, 0.5).action == "ACCEPT"
    assert g.decide(10, 1, 1.0, 0.5).action == "REJECT"


def test_projection_bounds_step():
    g = gate(max_mean_shift_sd=0.5, std_ratio_bounds=(0.8, 1.25))
    cand = NormParams(np.array([2.0, -0.1, 0.0]), np.array([3.0, 1.0, 0.1]))
    p, n = g.project(ref, cand)
    np.testing.assert_allclose(p.mean, [0.5, -0.1, 0.0])
    np.testing.assert_allclose(p.std, [1.25, 1.0, 0.8])
    assert n == 3


def test_rollback_then_freeze():
    g = gate(rollback_margin=0.1, max_rollbacks=2)
    assert g.check_rollback(1.05, 1.0) is None
    assert g.check_rollback(1.2, 1.0).action == "ROLLBACK"
    assert not g.frozen
    g.check_rollback(1.2, 1.0)
    assert g.frozen
    assert g.decide(10_000, 1, 1, 0).action == "FROZEN"


def test_ungated_accepts_everything_after_observation():
    g = Gate(ungated_config(), ref)
    assert g.decide(10_000, 0.0, 0.1, 5.0).action == "ACCEPT"
    cand = NormParams(np.full(3, 100.0), np.full(3, 100.0))
    p, n = g.project(ref, cand)
    assert n == 0 and p is cand
