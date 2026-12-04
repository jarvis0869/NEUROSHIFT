"""Replay causality, determinism and leakage tests on synthetic sessions."""

import inspect
from dataclasses import replace

import numpy as np
import pytest

from benchmarks.neurobench import metrics as M
from neuroshift.policy.gate import GateConfig, ungated_config
from neuroshift.preprocessing.causal import smooth
from neuroshift.replay import engine
from neuroshift.replay.engine import StrategySpec, replay

STRATS = [
    StrategySpec("static", adapt=False),
    StrategySpec("ungated", adapt=True, gate=ungated_config()),
    StrategySpec("gated", adapt=True, gate=GateConfig(min_observation_bins=200)),
]


def test_replay_api_has_no_label_argument():
    params = inspect.signature(replay).parameters
    assert "labels" not in params and "session" not in params
    src = inspect.getsource(engine)
    assert "kinematics" not in src and "eval_mask" not in src


@pytest.mark.parametrize("spec", STRATS, ids=lambda s: s.name)
def test_predictions_do_not_depend_on_future_bins(syn, spec):
    s = syn["test"][0].stream
    window = 50
    cut = 20 * window  # a window boundary
    future = s.spikes.copy()
    future[cut:] = np.random.default_rng(9).poisson(10.0, size=future[cut:].shape)
    a = replay(s, syn["dec"], syn["members"], syn["out_var"], spec, window)
    b = replay(replace(s, spikes=future), syn["dec"], syn["members"], syn["out_var"], spec, window)
    np.testing.assert_array_equal(a.predictions[:cut], b.predictions[:cut])
    ev_a = [(e.window, e.action) for e in a.events if e.window < cut // window]
    ev_b = [(e.window, e.action) for e in b.events if e.window < cut // window]
    assert ev_a == ev_b


def test_static_replay_equals_batch_prediction(syn):
    s = syn["test"][0].stream
    log = replay(s, syn["dec"], syn["members"], syn["out_var"], STRATS[0], 50)
    batch = syn["dec"].predict_smoothed(smooth(s.spikes, syn["cfg"]))
    np.testing.assert_allclose(log.predictions, batch, atol=1e-10)


@pytest.mark.parametrize("spec", STRATS, ids=lambda s: s.name)
def test_deterministic(syn, spec):
    s = syn["test"][1].stream
    a = replay(s, syn["dec"], syn["members"], syn["out_var"], spec)
    b = replay(s, syn["dec"], syn["members"], syn["out_var"], spec)
    np.testing.assert_array_equal(a.predictions, b.predictions)
    assert [e.action for e in a.events] == [e.action for e in b.events]


def test_accepted_update_affects_only_later_windows(syn):
    s = syn["test"][0].stream
    log = replay(s, syn["dec"], syn["members"], syn["out_var"], STRATS[1], 50)
    first = next(e for e in log.events if e.action == "ACCEPT")
    static = replay(s, syn["dec"], syn["members"], syn["out_var"], STRATS[0], 50)
    np.testing.assert_array_equal(log.predictions[: first.bin_end], static.predictions[: first.bin_end])
    assert not np.allclose(log.predictions[first.bin_end :], static.predictions[first.bin_end :])


def test_rollback_restores_checkpoint(syn):
    s = syn["test"][0].stream
    # Force rollbacks: zero rollback margin, accept anything.
    spec = StrategySpec(
        "rb",
        adapt=True,
        gate=GateConfig(
            min_observation_bins=0, accept_margin=-10.0, rollback_margin=-1.0, max_rollbacks=2, use_bounds=False
        ),
    )
    log = replay(s, syn["dec"], syn["members"], syn["out_var"], spec, 50)
    rbs = [e for e in log.events if e.action == "ROLLBACK"]
    assert len(rbs) == 2
    assert any(e.action == "FROZEN" for e in log.events)
    # After rollback, the restored normalisation is the checkpoint recorded in the event.
    ev = rbs[0]
    nxt = next(e for e in log.events if e.window == ev.window and e.action != "ROLLBACK")
    np.testing.assert_array_equal(nxt.norm_before.mean, ev.norm_candidate.mean)


def test_channel_mismatch_is_rejected(syn):
    s = syn["test"][0].stream
    bad = replace(s, spikes=s.spikes[:, :-1])
    with pytest.raises(ValueError, match="channels"):
        replay(bad, syn["dec"], syn["members"], syn["out_var"], STRATS[0])


def test_identical_candidate_is_neutral(syn):
    sess = syn["test"][0]
    log = replay(sess.stream, syn["dec"], syn["members"], syn["out_var"], STRATS[1], 50)
    for e in log.events:
        e.norm_candidate = e.norm_before
    eff = M.update_effects(log, sess.labels, syn["dec"], smooth(sess.stream.spikes, syn["cfg"]), syn["out_var"], 200)
    assert eff and all(abs(e["delta"]) < 1e-12 and e["effect"] == "neutral" for e in eff)


def test_running_norm_recovers_large_gain_shift():
    """Controlled check: a large uniform gain change is what re-normalisation can undo.

    This is a correctness check of the adapter on a known shift, not a claim that
    re-normalisation helps under natural drift (on mild synthetic drift it can hurt).
    """
    from neuroshift.data.synthetic import SyntheticSpec, make_session, make_tuning
    from neuroshift.decoders.linear import fit_ensemble, fit_linear, train_mask
    from neuroshift.preprocessing.causal import FeatureConfig

    spec = SyntheticSpec(n_channels=24, n_bins=6000)
    rng = np.random.default_rng(11)
    tuning = make_tuning(spec, rng)
    train = [make_session(spec, tuning, i, f"t{i}") for i in range(3)]
    shifted = make_session(spec, tuning, 99, "shift", gain=np.full(24, 3.0))
    cfg = FeatureConfig(n_lags=1)
    dec, members = fit_linear(train, cfg, 5.0), fit_ensemble(train, cfg, 5.0)
    ov = np.concatenate([s.labels.kinematics[train_mask(s)] for s in train]).var(axis=0)
    a = replay(shifted.stream, dec, members, ov, STRATS[0])
    b = replay(shifted.stream, dec, members, ov, STRATS[1])
    assert M.r2_falcon(b.predictions, shifted.labels) > M.r2_falcon(a.predictions, shifted.labels) + 0.1


def test_heldout_config_refuses_unfrozen_values():
    from pathlib import Path

    import yaml

    from benchmarks.neurobench.runner import check_frozen

    cfg = yaml.safe_load((Path(__file__).parents[2] / "configs/h1_heldout.yaml").read_text())
    with pytest.raises(ValueError, match="unfrozen"):
        check_frozen(cfg)


def test_strided_history_replay_equals_batch(syn):
    from neuroshift.decoders.linear import fit_ensemble, fit_linear
    from neuroshift.preprocessing.causal import FeatureConfig

    cfg = FeatureConfig(n_lags=4, lag_stride=5)
    dec = fit_linear(syn["train"], cfg, 5.0)
    members = fit_ensemble(syn["train"], cfg, 5.0)
    s = syn["test"][0].stream
    log = replay(s, dec, members, syn["out_var"], STRATS[0], 50)
    np.testing.assert_allclose(log.predictions, dec.predict_smoothed(smooth(s.spikes, cfg)), atol=1e-10)
