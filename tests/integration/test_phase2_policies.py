"""Phase 2 policies: causality, no label access, determinism, and rule behaviour."""

import inspect
from dataclasses import replace

import numpy as np
import pytest

from neuroshift.decoders.linear import fit_ensemble, fit_linear, train_mask
from neuroshift.policy import phase2 as P
from neuroshift.preprocessing.causal import FeatureConfig, NormParams, smooth


@pytest.fixture(scope="module")
def setup(syn):
    cfg = FeatureConfig(n_lags=3, lag_stride=4)
    dec = fit_linear(syn["train"], cfg, 5.0)
    members = fit_ensemble(syn["train"], cfg, 5.0)
    ov = np.concatenate([s.labels.kinematics[train_mask(s)] for s in syn["train"]]).var(axis=0)
    ref = P.Reference.build([smooth(s.stream.spikes, cfg) for s in syn["train"]], dec, k=5)
    return {"dec": dec, "members": members, "ov": ov, "ref": ref, "test": syn["test"]}


class _AlwaysYes:
    def predict_proba(self, x):
        return np.tile([0.0, 1.0], (len(x), 1))


def policies(su):
    d, ref = su["dec"], su["ref"]
    return [
        P.Static(),
        P.RunningNorm(),
        P.ShiftTriggered(ref, 0.5),
        P.ShiftTriggered(ref, 0.5, cusum_h=2.0),
        P.BoundedRateEMA(0.05),
        P.ConsistencyChecked(d, ref, 0.1),
        P.UtilityGated(d, su["members"], ref, su["ov"], _AlwaysYes()),
    ]


def test_module_never_reads_labels():
    src = inspect.getsource(P)
    assert "kinematics" not in src and "eval_mask" not in src
    assert "labels" not in inspect.signature(P.replay_policy).parameters


@pytest.mark.parametrize("i", range(7))
def test_no_future_dependence(setup, i):
    s = setup["test"][0].stream
    cut = 1000
    fut = s.spikes.copy()
    fut[cut:] = np.random.default_rng(1).poisson(8.0, size=fut[cut:].shape)
    a = P.replay_policy(s, setup["dec"], policies(setup)[i])
    b = P.replay_policy(replace(s, spikes=fut), setup["dec"], policies(setup)[i])
    np.testing.assert_array_equal(a.predictions[:cut], b.predictions[:cut])
    assert a.actions[: cut // 50] == b.actions[: cut // 50]


@pytest.mark.parametrize("i", range(7))
def test_deterministic(setup, i):
    s = setup["test"][1].stream
    a = P.replay_policy(s, setup["dec"], policies(setup)[i])
    b = P.replay_policy(s, setup["dec"], policies(setup)[i])
    np.testing.assert_array_equal(a.predictions, b.predictions)


def test_static_policy_equals_batch(setup):
    s = setup["test"][0].stream
    log = P.replay_policy(s, setup["dec"], P.Static())
    np.testing.assert_allclose(
        log.predictions, setup["dec"].predict_smoothed(smooth(s.spikes, setup["dec"].cfg)), atol=1e-10
    )


def test_phase2_running_norm_matches_phase1_engine(setup, syn):
    """U reimplemented in the Phase 2 engine must equal Phase 1 ungated replay."""
    from neuroshift.policy.gate import ungated_config
    from neuroshift.replay.engine import StrategySpec, replay

    s = setup["test"][0].stream
    p2 = P.replay_policy(s, setup["dec"], P.RunningNorm())
    p1 = replay(s, setup["dec"], setup["members"], setup["ov"], StrategySpec("u", True, ungated_config()))
    np.testing.assert_allclose(p2.predictions, p1.predictions, atol=1e-10)


def test_trigger_threshold_comes_from_training_windows(setup):
    ref = setup["ref"]
    pol = P.ShiftTriggered(ref, 0.9)
    assert pol.thr == pytest.approx(np.quantile(ref.window_scores["mahal"], 0.9))


def test_consistency_rejects_destructive_candidate(setup):
    """A candidate that inflates every input must look less consistent than the current state."""
    d, ref = setup["dec"], setup["ref"]
    s = smooth(setup["test"][0].stream.spikes, d.cfg)[:1500]
    bad = NormParams(d.norm.mean - 5 * d.norm.std, d.norm.std)
    assert P.output_inconsistency(s, d, bad, ref) > P.output_inconsistency(s, d, d.norm, ref)


def test_mahalanobis_detects_known_shift(setup):
    d, ref = setup["dec"], setup["ref"]
    s = smooth(setup["test"][0].stream.spikes, d.cfg)[:500]
    assert P.mahalanobis_pc(s * 3.0, ref) > P.mahalanobis_pc(s, ref)


def test_final_eval_refuses_unapproved_and_without_opt_in(monkeypatch):
    from pathlib import Path

    import yaml

    from benchmarks.neurobench.phase2.final_eval import check_approved

    cfg = yaml.safe_load((Path(__file__).parents[2] / "configs/h1_final_proposed.yaml").read_text())
    assert cfg["approved"] is False
    with pytest.raises(PermissionError, match="not approved"):
        check_approved(cfg)
    monkeypatch.delenv("NEUROSHIFT_ALLOW_HELDOUT", raising=False)
    with pytest.raises(PermissionError, match="NEUROSHIFT_ALLOW_HELDOUT"):
        check_approved({**cfg, "approved": True})
