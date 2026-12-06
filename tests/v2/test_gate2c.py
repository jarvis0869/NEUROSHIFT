"""Gate 2C: exactness, causality, pre-update verification, memory gating and firewall checks (synthetic data)."""

from __future__ import annotations

import numpy as np
import pytest

import benchmarks.neurobench.v2.gate2c as g
from neuroshift.data.synthetic import SyntheticSpec, make_session, make_tuning
from neuroshift.decoders.linear import LinearDecoder
from neuroshift.policy.phase2 import RunningNorm, replay_policy
from neuroshift.preprocessing.causal import NormParams, smooth
from neuroshift.v2 import bcm
from neuroshift.v2.predictability import FC


def _observer(rng, c=30, k=4):
    lam = rng.normal(size=(c, k))
    psi = rng.uniform(0.2, 1.0, c)
    return bcm.Observer(lam, psi, rng.normal(size=c), tau=5.0)


def test_loo_closed_form_matches_brute_force():
    rng = np.random.default_rng(0)
    obs = _observer(rng)
    z = rng.normal(size=30)
    w = rng.uniform(0.3, 1.0, 30)
    pred, var = bcm.loo_predict(z, obs, w)
    for i in (0, 7, 29):
        keep = np.arange(30) != i
        a = (w / obs.psi)[keep]
        lam = obs.lam[keep]
        sig = np.linalg.inv(np.eye(4) + lam.T @ (a[:, None] * lam))
        f = sig @ (lam.T @ (a * (z[keep] - obs.mu[keep])))
        assert np.isclose(pred[i], obs.mu[i] + obs.lam[i] @ f)
        assert np.isclose(var[i], obs.psi[i] + obs.lam[i] @ sig @ obs.lam[i])


def test_conjugate_updates_equal_batch_posterior_rls():
    rng = np.random.default_rng(1)
    st = bcm.prior_state(np.array([1.2]), np.array([0.04]))
    xs, zs = rng.uniform(0.5, 2, 20), rng.normal(size=20)
    for x, z in zip(xs, zs, strict=True):
        bcm.update(st, 0, x, z, 0.5, 0.0)
    prec = 1 / 0.04 + xs.sum() / 0.5
    mean = (1.2 / 0.04 + zs.sum() / 0.5) / prec
    assert np.isclose(st.m[0], mean) and np.isclose(st.v[0], 1 / prec)


def _b_inputs(n=6000, seed=2):
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(n, 7))
    cell = rng.integers(0, 5, n)
    y = 1.3 * u + 0.3 * rng.normal(size=(n, 7))
    return u, cell, y, np.ones(n, bool), np.ones(7)


def test_verification_uses_pre_update_means_and_predictions_are_causal():
    u, cell, y, valid, minv = _b_inputs()
    cfg = bcm.BConfig()
    edges = np.array([0, len(u)])
    r = bcm.session_B(
        u,
        cell,
        edges,
        y,
        valid,
        minv,
        np.ones(5),
        np.full(5, 0.09),
        np.full(5, 0.09),
        cfg,
        "periodic",
        np.random.default_rng(0),
    )
    traj = dict(r["trajectory"])
    for k, a in enumerate(r["anchors"]):
        assert np.isclose(a["m_before"], traj[k][a["cell"]])  # mean before this anchor's own update
    # Changing a payload cannot change any prediction before that payload arrives.
    a = r["anchors"][5]
    y2 = y.copy()
    y2[a["anchor"]] += 10.0
    r2 = bcm.session_B(
        u,
        cell,
        edges,
        y2,
        valid,
        minv,
        np.ones(5),
        np.full(5, 0.09),
        np.full(5, 0.09),
        cfg,
        "periodic",
        np.random.default_rng(0),
    )
    np.testing.assert_array_equal(r2["pred"][: a["t"] + 1], r["pred"][: a["t"] + 1])
    assert not np.array_equal(r2["pred"][a["t"] + 1 :], r["pred"][a["t"] + 1 :])


def test_uncertainty_rule_queries_less_once_certain():
    u, cell, y, valid, minv = _b_inputs()
    cfg = bcm.BConfig()
    edges = np.array([0, len(u)])
    args = (u, cell, edges, y, valid, minv, np.ones(5))
    wide = bcm.session_B(*args, np.full(5, 0.09), np.full(5, 0.09), cfg, "uncertainty", np.random.default_rng(0))
    tight = bcm.session_B(*args, np.full(5, 1e-4), np.full(5, 0.09), cfg, "uncertainty", np.random.default_rng(0))
    per = bcm.session_B(*args, np.full(5, 0.09), np.full(5, 0.09), cfg, "periodic", np.random.default_rng(0))
    assert len(tight["queries"]) == 0 < len(wide["queries"]) < len(per["queries"])


def test_memory_abstains_suspends_and_controls():
    cfg = bcm.BConfig()
    e1 = bcm.Evidence(np.full(5, 10.0), np.full(5, 13.0), np.array([True, False, False, False, False]), np.zeros(3))
    rng = np.random.default_rng(0)
    p, n, s, rec = bcm.pooled_memory([e1], np.full(3, 100.0), 1.0, cfg, "selective", rng)
    assert rec["abstained"] and not p.any() and not s.any()
    p, n, s, rec = bcm.pooled_memory([e1], np.zeros(3), 1.0, cfg, "selective", rng)
    assert not rec["abstained"] and s[0] and np.isclose(p[0], 2.5)
    p, n, s, rec = bcm.pooled_memory([e1], np.full(3, 100.0), 1.0, cfg, "carry_all", rng)
    assert not rec["abstained"] and not s.any()  # carry-all ignores similarity and harm records
    st = bcm.prior_state(np.ones(5), np.full(5, 0.01))
    bcm.apply_memory(st, np.ones(5), np.full(5, 0.01), np.zeros(5), np.zeros(5), np.array([True, 0, 0, 0, 0], bool))
    assert st.deployed_gain()[0] == 1.0


def test_u_reimplementation_exact_and_observer_causal():
    spec = SyntheticSpec(n_dims=7, n_bins=3000)
    tun = make_tuning(spec, np.random.default_rng(0))
    s = make_session(spec, tun, 1, "S0")
    sm = smooth(s.stream.spikes, FC)
    rng = np.random.default_rng(3)
    c = sm.shape[1]
    norm = NormParams(sm.mean(0), np.maximum(sm.std(0), 1e-3))
    w, b = rng.normal(size=(4 * c, 7)) * 0.01, rng.normal(size=7)
    dec = LinearDecoder(FC, norm, w, b)
    ref = replay_policy(s.stream, dec, RunningNorm()).predictions
    out = bcm.run_stream(sm, w, b, norm.mean, norm.std, None, bcm.NConfig())["pred"]
    np.testing.assert_allclose(out, ref, atol=1e-9)
    obs = bcm.Observer(rng.normal(size=(c, 3)) * 0.3, np.full(c, 0.8), np.zeros(c), tau=4.0)
    a = bcm.run_stream(sm, w, b, norm.mean, norm.std, obs, bcm.NConfig())["pred"]
    sm2 = sm.copy()
    sm2[2000:] += 5.0
    a2 = bcm.run_stream(sm2, w, b, norm.mean, norm.std, obs, bcm.NConfig())["pred"]
    np.testing.assert_array_equal(a[:2000], a2[:2000])


def test_firewall_rejects_before_access(monkeypatch):
    monkeypatch.setattr(g, "load_allowed", lambda *a, **k: (_ for _ in ()).throw(AssertionError("opened")))
    for ids, stage in ((["S6"], "dev"), (["S2"], "source"), (["S0"], "dev"), (["S12"], "source")):
        with pytest.raises(PermissionError):
            g.read(ids, stage, [])


def test_episodes_close_independently_amendment1():
    """A persistent fault on one channel set must not keep a transient episode on another set open."""
    rng = np.random.default_rng(4)
    c, n = 40, 4000
    lat = rng.normal(size=(n, 3))
    lam = rng.normal(size=(c, 3)) * 0.8
    z = lat @ lam.T + rng.normal(size=(n, c)) * 0.5
    obs = bcm.Observer(
        lam, np.full(c, 0.25), np.zeros(c), tau=6.0, scale=np.ones(c), tau_mean=6.0, m1_sd=np.full(c, 0.1)
    )
    z[1000:, :3] += 4.0  # persistent offset on channels 0-2
    z[2000:2300, 10:13] += rng.normal(0, 6, (300, 3))  # transient noise on channels 10-12
    w, b = np.zeros((4 * c, 7)), np.zeros(7)
    r = bcm.run_stream(z, w, b, np.zeros(c), np.ones(c), obs, bcm.NConfig())
    eps = [e for e in r["events"] if set(e["channels"]) & {10, 11, 12}]
    assert eps and eps[0]["end"] < n  # closed although channels 0-2 stay flagged
    assert eps[0]["verified"] is not None


def test_amendment2_harm_memory_is_reversible_and_decays():
    cfg = bcm.BConfig()
    st = bcm.prior_state(np.ones(5), np.full(5, 0.01))
    st.reversible = True
    st.prior_stats = np.zeros((5, 3))
    st.prior_stats[2] = [10, -5.0, 10 * 0.5**2 + 2.5]  # remembered: harmful in cell 2
    bcm.verify(st, 2, -0.5, cfg)
    assert st.status[2] == -1 and st.deployed_gain()[2] == 1.0
    for _ in range(60):  # reliable new evidence that the correction now helps
        bcm.verify(st, 2, 0.6, cfg)
    assert st.status[2] == 1 and not st.ev.harmful[2]  # eligible again
    store = [bcm.Evidence(np.ones(5), np.ones(5), np.zeros(5, bool), np.zeros(3), np.ones((5, 3))) for _ in range(3)]
    _, _, stats, rec = bcm.pooled_memory_a2(store, np.zeros(3), 1.0, cfg, "selective", np.random.default_rng(0), 2.0)
    assert rec["weights"][0] < rec["weights"][1] < rec["weights"][2]  # older sessions decay
    _, _, _, rec2 = bcm.pooled_memory_a2(store, np.full(3, 50.0), 1.0, cfg, "selective", np.random.default_rng(0), 2.0)
    assert rec2["abstained"]


def test_amendment2_block_feedback_aggregates_bins():
    u, cell, y, valid, minv = _b_inputs()
    cell[:] = 0
    edges = np.array([0, len(u)])
    r1 = bcm.session_B(
        u,
        cell,
        edges,
        y,
        valid,
        minv,
        np.ones(5),
        np.full(5, 0.09),
        np.full(5, 0.09),
        bcm.BConfig(),
        "periodic",
        np.random.default_rng(0),
        block=1,
    )
    r25 = bcm.session_B(
        u,
        cell,
        edges,
        y,
        valid,
        minv,
        np.ones(5),
        np.full(5, 0.09),
        np.full(5, 0.09),
        bcm.BConfig(),
        "periodic",
        np.random.default_rng(0),
        block=25,
    )
    assert all(a["bins"] == 25 for a in r25["anchors"]) and all(a["bins"] == 1 for a in r1["anchors"])
    assert r25["state"].v[0] < r1["state"].v[0]  # more information per query
    assert abs(r25["state"].m[0] - 1.3) < abs(r1["state"].m[0] - 1.3) + 0.02
