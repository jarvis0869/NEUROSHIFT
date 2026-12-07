"""Gate 2B Experiment A: information-access, timing and mathematical checks (synthetic data only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

import benchmarks.neurobench.v2.gate2b_data as gd
from benchmarks.neurobench.v2 import gate2b_eval as ev
from neuroshift.data.synthetic import SyntheticSpec, make_session, make_tuning
from neuroshift.v2.predictability import context, gain_bank, neural_trace, utility_terms


class _NoBudget:
    def check(self) -> None:
        return None


@pytest.fixture(scope="module")
def fitted(tmp_path_factory: pytest.TempPathFactory):
    spec = SyntheticSpec(n_dims=7, n_bins=6000)
    rng = np.random.default_rng(0)
    tuning = make_tuning(spec, rng)
    ss = [make_session(spec, tuning, 1, "S0"), make_session(spec, tuning, 2, "S1")]
    out = Path(tmp_path_factory.mktemp("fits"))
    fits = gd.SourceFits(ss, out, _NoBudget())
    b = fits.pipeline([np.ones(6000, bool)] * 2, "final")
    meta = {"files": [{"session": s, "part": p, "n_bins": 3000} for s in ("S0", "S1", "S2") for p in (1, 2)]}
    test = make_session(spec, tuning, 3, "S2")
    return dict(b=b, meta=meta, s=test, var=np.ones(7))


def test_firewall_rejects_before_any_file_access(monkeypatch):
    def boom(*_a, **_k):
        raise AssertionError("filesystem reached")

    monkeypatch.setattr(gd, "load_allowed", boom)
    meta = {"files": [{"session": s} for s in ("S0", "S1", "S2", "S3")]}
    for ids, stage in ((["S4"], "source"), (["S2"], "source"), (["S0"], "A"), (["S5"], "A"), (["S6"], "A")):
        with pytest.raises(PermissionError):
            gd.read(ids, meta, [], stage)
    with pytest.raises(AssertionError, match="filesystem reached"):
        gd.read(["S0", "S1"], meta, [], "source")


def test_rho0_is_exact_u_and_unit_gain_is_u(fitted):
    t = neural_trace(fitted["s"].stream.spikes, fitted["b"])
    bank = gain_bank(t)
    assert np.array_equal(bank[:, 0], t["u"])
    t2 = dict(t, gain=np.ones_like(t["gain"]))
    b2 = gain_bank(t2)
    np.testing.assert_allclose(b2[:, 1:5], np.repeat(t["u"][:, None], 4, 1), atol=0)


def test_u_trace_equals_v1_running_norm(fitted):
    from neuroshift.decoders.linear import LinearDecoder
    from neuroshift.policy.phase2 import RunningNorm, replay_policy
    from neuroshift.preprocessing.causal import NormParams
    from neuroshift.v2.predictability import FC

    b = fitted["b"]
    d = LinearDecoder(FC, NormParams(b["mean"], b["std"]), b["w"], b["bias"])
    ref = replay_policy(fitted["s"].stream, d, RunningNorm()).predictions
    np.testing.assert_allclose(neural_trace(fitted["s"].stream.spikes, b)["u"], ref, atol=1e-9)


def test_utility_quadratic_identity_including_zero_correction():
    rng = np.random.default_rng(1)
    y, u = rng.normal(size=(500, 7)), rng.normal(size=(500, 7))
    var = rng.uniform(0.5, 2, 7)
    for g in (rng.uniform(0, 2, 500), np.ones(500)):
        d = (g - 1)[:, None] * u
        bank = np.concatenate(
            [
                u[:, None],
                u[:, None] + np.array([0.25, 0.5, 0.75, 1])[None, :, None] * d[:, None],
                u[:, None],
                u[:, None],
            ],
            1,
        )
        util, a, b = utility_terms(y, bank, var)
        for j, rho in enumerate((0.25, 0.5, 0.75, 1.0)):
            np.testing.assert_allclose(util[:, 1 + j], 2 * rho * a - rho**2 * b, atol=1e-12)
        assert np.all(b >= 0)
        if np.all(g == 1):
            assert np.all(util[:, 1:5] == 0) and np.all(a == 0) and np.all(b == 0)


def test_context_is_causal_and_label_free(fitted):
    s, b, meta = fitted["s"], fitted["b"], fitted["meta"]
    edges = gd.boundaries(meta, "S2")
    raw = context(s.stream.spikes, b, edges)["raw"]
    t = 4000
    spikes = s.stream.spikes.copy()
    spikes[t + 1 :] = np.random.default_rng(5).poisson(3, spikes[t + 1 :].shape)
    raw2 = context(spikes, b, edges)["raw"]
    np.testing.assert_allclose(raw2[: t + 1], raw[: t + 1], atol=1e-10)
    assert not np.allclose(raw2[t + 60], raw[t + 60])


def test_future_windows_are_predicted_from_preceding_window_end(fitted):
    s, b, meta = fitted["s"], fitted["b"], fitted["meta"]
    edges = gd.boundaries(meta, "S2")
    tr = context(s.stream.spikes, b, edges)
    hist = np.full((s.stream.n_bins, 24), np.nan)
    w = gd.windows(s, tr, edges, fitted["var"], 50, True, hist)
    assert np.all(w["cut"] == w["start"] - 1)
    np.testing.assert_allclose(w["raw"][:, :80], tr["raw"][w["cut"]], equal_nan=True)
    cur = gd.windows(s, tr, edges, fitted["var"], 50, False, hist)
    assert np.all(cur["cut"] == cur["end"] - 1)
    # Windows never straddle a recording part, and scoring starts after 60 s and 35 s after a break.
    assert np.all((w["start"] < 3000) == (w["end"] <= 3000))
    assert not np.any(w["score"] & (w["start"] < 3000 + 1750))


def test_feedback_history_uses_only_arrived_payloads(fitted):
    s, b, meta = fitted["s"], fitted["b"], fitted["meta"]
    edges = gd.boundaries(meta, "S2")
    tr = context(s.stream.spikes, b, edges)
    h, events = gd.anchors(s, tr, edges, fitted["var"], 0)
    first = next(e for e in events if e["eligible"] and e["arrived"])
    t_arr = first["available_bin"]
    assert first["query_end"] + 250 == t_arr
    assert np.all(np.isnan(h[edges[0] : t_arr])) and np.all(np.isfinite(h[t_arr]))
    # Changing a label inside a later query window cannot change history before that query arrives.
    later = [e for e in events if e["eligible"] and e["arrived"]][3]
    s2 = make_session(SyntheticSpec(n_dims=7, n_bins=6000), (np.zeros((7, 48)), np.zeros(48)), 3, "S2")
    s2.labels.kinematics[:] = s.labels.kinematics
    s2.labels.kinematics[later["query_end"] - 49 : later["query_end"] + 1] += 5.0
    h2, _ = gd.anchors(s2, tr, edges, fitted["var"], 0)
    np.testing.assert_array_equal(h2[: later["available_bin"]], h[: later["available_bin"]])
    assert not np.array_equal(h2[later["available_bin"]], h[later["available_bin"]])
    h3, _ = gd.anchors(s, tr, edges, fitted["var"], 0)
    np.testing.assert_array_equal(h3, h)  # seeded determinism


def test_uniform_anchor_is_unbiased_and_last_bin_is_not():
    rng = np.random.default_rng(3)
    y, p0 = rng.normal(size=(50, 7)), rng.normal(size=(50, 7))
    p1 = p0 + rng.normal(size=(50, 7)) * np.linspace(0, 2, 50)[:, None]
    per_bin = np.mean((y - p0) ** 2, 1) - np.mean((y - p1) ** 2, 1)
    window = np.mean(np.mean((y - p0) ** 2, 1)) - np.mean(np.mean((y - p1) ** 2, 1))
    assert np.isclose(per_bin.mean(), window)  # expectation under uniform valid-bin sampling
    assert not np.isclose(per_bin[-1], window)  # last-bin anchor counterexample


def test_nested_folds_embargo_validation_blocks():
    mask = np.ones(9000, bool)
    for tr, va in gd.folds([mask]):
        idx = np.flatnonzero(va[0])
        lo, hi = idx[0], idx[-1]
        assert not tr[0][max(0, lo - 1750) : hi + 1751].any()
        assert tr[0].sum() > 0


def test_policy_abstains_and_breaks_ties_toward_smaller_rho():
    pred = np.array([[0.5, 0.5, 0.1, 0.1], [0.01, 0.01, 0.01, 0.01], [0.5, 0.6, 0.7, 0.8]])
    harm = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0.5]])
    rad = np.array([0.1, 0.1, 0.1, 0.1])
    assert ev.policy(pred, rad, harm).tolist() == [0, -1, 2]


def test_auroc_matches_sklearn_with_ties_and_blocks_stay_in_parts():
    rng = np.random.default_rng(4)
    s = rng.integers(0, 5, 200).astype(float)
    y = rng.random(200) < 0.4
    assert np.isclose(ev.auroc(s, y), roc_auc_score(y, s))
    start = np.r_[np.arange(0, 5000, 50), np.arange(6000, 9000, 50)]
    part = np.r_[np.zeros(100, int), np.ones(60, int)]
    pend = np.where(part == 0, 5000, 9000)
    for blk in ev.block_sets(start, part, pend, 1500):
        assert len(np.unique(part[blk])) == 1
