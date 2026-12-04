"""Phases 3-7: causality, label isolation, perturbation reproducibility, hysteresis and memory."""

import inspect
from dataclasses import replace

import numpy as np
import pytest

from neuroshift import attribution as A
from neuroshift import correction as C
from neuroshift.detection import features as D
from neuroshift.perturb import KNOWN, UNSEEN, sample
from neuroshift.preprocessing.causal import FeatureConfig


@pytest.fixture(scope="module")
def su(syn):
    from neuroshift.decoders.linear import fit_linear

    cfg = FeatureConfig(n_lags=2, lag_stride=4)
    dec = fit_linear(syn["train"], cfg, 5.0)
    ref = D.DetectorReference.build(syn["train"], dec, n_members=3, k=5)
    ts = A.TrainingStats.build([s.stream.spikes for s in syn["train"]], dec)
    return {"dec": dec, "ref": ref, "ts": ts, "test": syn["test"]}


def test_modules_do_not_read_labels():
    for mod in (C, A):
        src = inspect.getsource(mod)
        assert "kinematics" not in src and "eval_mask" not in src
    # The detection reference reads training labels only (movement classifier, output variance).
    assert "labels" not in inspect.signature(D.window_features).parameters


def _future_changed(spikes, cut):
    f = spikes.copy()
    f[cut:] = np.random.default_rng(3).poisson(9.0, size=f[cut:].shape)
    return f


def test_detection_features_are_causal(su):
    x = su["test"][0].stream.spikes
    cut = 1000
    a = D.window_features(x, su["dec"], su["ref"])
    b = D.window_features(_future_changed(x, cut), su["dec"], su["ref"])
    np.testing.assert_allclose(a[: cut // 50], b[: cut // 50])


def test_attribution_features_are_causal(su):
    x = su["test"][0].stream.spikes
    cut = 1000
    p = su["dec"].predict_smoothed(
        __import__("neuroshift.preprocessing.causal", fromlist=["smooth"]).smooth(x, su["dec"].cfg)
    )
    xf = _future_changed(x, cut)
    pf = p.copy()
    pf[cut:] += 5.0
    a = A.attribution_features(x, p, su["dec"], su["ref"], su["ts"])
    b = A.attribution_features(xf, pf, su["dec"], su["ref"], su["ts"])
    np.testing.assert_allclose(a[: cut // 50], b[: cut // 50])


@pytest.mark.parametrize(
    "comps", [C.Components(), C.Components(targeted=True), C.Components(targeted=True, memory=True, gain=True)]
)
def test_correction_loop_is_causal(su, comps):
    x = su["test"][0].stream.spikes
    n = len(x)
    pm = np.full(n, 0.5)
    labels = ["none"] * (n // 50 + 1)
    gain = C.GainTable(np.linspace(0, 1, 3), np.array([1.0, 1.2]))
    cut = 1000
    a = C.run_loop(x, su["dec"], comps, pm, labels, gain, su["ts"].mean_counts, memory_state={}).predictions
    b = C.run_loop(
        _future_changed(x, cut), su["dec"], comps, pm, labels, gain, su["ts"].mean_counts, memory_state={}
    ).predictions
    np.testing.assert_array_equal(a[:cut], b[:cut])


@pytest.mark.parametrize("kind", KNOWN + UNSEEN)
def test_perturbations_are_reproducible_and_start_at_onset(su, kind):
    x = su["test"][0].stream.spikes
    out_sd = np.ones(2)
    p1 = sample(kind, len(x), x.shape[1], out_sd, np.random.default_rng(5))
    p2 = sample(kind, len(x), x.shape[1], out_sd, np.random.default_rng(5))
    assert p1.t0 == p2.t0
    y1 = p1.apply(x, np.random.default_rng(6))
    y2 = p2.apply(x, np.random.default_rng(6))
    np.testing.assert_array_equal(y1, y2)
    if kind not in ("none", "bias"):
        np.testing.assert_array_equal(y1[: p1.t0], x[: p1.t0])


def _bias_setup(su, n_bias_windows):
    x = su["test"][0].stream.spikes
    n = len(x)
    pm = np.zeros(n)  # all rest, so bias can be estimated
    labels = ["none"] * 10 + ["bias"] * n_bias_windows + ["none"] * (n // 50 + 1)
    ib = np.zeros((n, 2))
    ib[500:] = 3.0
    return x, pm, labels, ib


def test_hysteresis_ignores_short_false_attributions(su):
    x, pm, labels, ib = _bias_setup(su, 2)  # 2 windows < persist (5)
    lg = C.run_loop(
        x,
        su["dec"],
        C.Components(targeted=True),
        pm,
        labels,
        None,
        su["ts"].mean_counts,
        injected_bias=ib,
        rest_ref=np.zeros(2),
    )
    assert not any("debias" in a for acts in lg.interventions for a in acts)
    lg1 = C.run_loop(
        x,
        su["dec"],
        C.Components(targeted=True, persist=1),
        pm,
        labels,
        None,
        su["ts"].mean_counts,
        injected_bias=ib,
        rest_ref=np.zeros(2),
    )
    assert any("debias" in a for acts in lg1.interventions for a in acts)


def test_memory_stores_on_release_and_recalls_without_waiting(su):
    x, pm, _, ib = _bias_setup(su, 0)
    K = len(x) // 50 + 1
    # release needs persist + release = 10 quiet windows (documented behaviour), so 12 are given
    labels = ["none"] * 10 + ["bias"] * 8 + ["none"] * 12 + ["bias"] * 3 + ["none"] * K
    mem: dict = {}
    lg = C.run_loop(
        x,
        su["dec"],
        C.Components(targeted=True, memory=True),
        pm,
        labels,
        None,
        su["ts"].mean_counts,
        injected_bias=ib,
        rest_ref=np.zeros(2),
        memory_state=mem,
    )
    assert "bias" in mem
    acts = [a for acts in lg.interventions for a in acts]
    assert "recall:bias" in acts  # second episode is 3 windows long (< persist) but is recalled


def test_attributor_unknown_threshold():
    rng = np.random.default_rng(0)
    X = np.r_[rng.normal(0, 1, (200, 3)), rng.normal(5, 1, (200, 3))]
    y = np.array(["a"] * 200 + ["b"] * 200)
    att = A.Attributor(["a", "b"]).fit(X, y)
    assert set(att.predict(X)) <= {"a", "b", "unknown"}
    assert (att.predict(np.array([[2.5, 2.5, 2.5]])) == "unknown").all()


def test_gain_table_fits_known_scale():
    rng = np.random.default_rng(1)
    pred = rng.normal(size=(5000, 2))
    pm = rng.uniform(size=5000)
    y = pred * np.where(pm > 0.5, 2.0, 1.0)[:, None]
    g = C.GainTable.fit(pred, y, pm, np.ones(5000, bool), n_bins=2)
    np.testing.assert_allclose(g.gains, [1.0, 2.0], atol=1e-6)


def test_components_replace_keeps_flags():
    full = C.Components(targeted=True, memory=True)
    assert replace(full, persist=1).memory is True


def test_release_after_persist_plus_release_quiet_windows(su):
    x, pm, _, ib = _bias_setup(su, 0)
    K = len(x) // 50 + 1
    # Decision is logged on the ninth quiet window; its output effect starts on
    # the tenth. Preserve V1 behaviour and test the previously untested boundary.
    for quiet, released in ((8, False), (9, True), (10, True)):
        labels = ["none"] * 10 + ["bias"] * 8 + ["none"] * quiet + ["bias"] * K
        lg = C.run_loop(
            x,
            su["dec"],
            C.Components(targeted=True),
            pm,
            labels,
            None,
            su["ts"].mean_counts,
            injected_bias=ib,
            rest_ref=np.zeros(2),
        )
        acts = [a for acts in lg.interventions for a in acts]
        assert ("release:bias" in acts) is released
