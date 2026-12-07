"""Unchanged H5 features and policy, refitted only on chronological permitted design data."""

from __future__ import annotations

from typing import Any

import numpy as np

from benchmarks.neurobench.phase2.compare import utility_dataset
from benchmarks.neurobench.v2.gate2_models import FC, probability_fit, read_probability, save_probability
from neuroshift.data.types import Session
from neuroshift.decoders.linear import LinearDecoder, fit_ensemble, fit_linear, train_mask
from neuroshift.policy.phase2 import Reference, UtilityGated, replay_policy
from neuroshift.preprocessing.causal import NormParams, smooth
from neuroshift.v2.correction import Probability


class Adapter:
    def __init__(self, p: Probability):
        self.p = p

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        p = self.p.predict(x)
        return np.c_[1 - p, p]


def fit_h5(sessions: list[Session]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    xs, us, rows = [], [], []
    for k in (2, 3):
        source = sessions[:k]
        dec = fit_linear(source, FC, 300000)
        members = fit_ensemble(source, FC, 300000)
        ref = Reference.build([smooth(s.stream.spikes, FC) for s in source], dec)
        var = np.concatenate([s.labels.kinematics[train_mask(s)] for s in source]).var(0)
        x, u = utility_dataset(sessions[k], dec, members, ref, var)
        xs.append(x)
        us.append(u)
        rows.append(dict(session=sessions[k].session_id, samples=len(u), beneficial=int((u > 0).sum())))
    model = probability_fit(np.concatenate(xs), np.concatenate(us) > 0)
    dec = fit_linear(sessions, FC, 300000)
    members = fit_ensemble(sessions, FC, 300000)
    ref = Reference.build([smooth(s.stream.spikes, FC) for s in sessions], dec)
    pack: dict[str, Any] = dict(
        w=dec.w,
        bias=dec.b,
        mean=dec.norm.mean,
        std=dec.norm.std,
        member_w=np.array([m.w for m in members]),
        member_b=np.array([m.b for m in members]),
        pcs=ref.pcs,
        pc_var=ref.pc_var,
        corr=ref.corr,
        out_mean=ref.out_mean,
        out_var=ref.out_var,
        target_var=np.concatenate([s.labels.kinematics[train_mask(s)] for s in sessions]).var(0),
    )
    save_probability(pack, "model", model)
    return pack, rows


def replay_h5(s: Session, b: dict[str, Any]) -> np.ndarray:
    norm = NormParams(b["mean"], b["std"])
    dec = LinearDecoder(FC, norm, b["w"], b["bias"])
    members = [LinearDecoder(FC, norm, w, bias) for w, bias in zip(b["member_w"], b["member_b"], strict=True)]
    ref = Reference(norm, b["pcs"], b["pc_var"], b["corr"], b["out_mean"], b["out_var"])
    policy = UtilityGated(dec, members, ref, b["target_var"], Adapter(read_probability(b, "model")))
    return replay_policy(s.stream, dec, policy).predictions
