"""Gate 2B source-only fitting and evaluator-owned window/feedback construction."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.distance import pdist
from sklearn.linear_model import LogisticRegression

from benchmarks.neurobench.v2.gate1 import load_allowed
from neuroshift.correction import GainTable
from neuroshift.data.types import Session
from neuroshift.decoders.linear import LinearDecoder, ridge_solve
from neuroshift.preprocessing.causal import NormParams, features_from_smoothed, smooth
from neuroshift.v2.headroom import ridge
from neuroshift.v2.predictability import FC, context, gain_bank, neural_trace, spans, utility_terms


def boundaries(meta: dict[str, Any], sid: str) -> np.ndarray:
    parts = sorted((r for r in meta["files"] if r["session"] == sid), key=lambda r: r["part"])
    return np.r_[0, np.cumsum([r["n_bins"] for r in parts])].astype(int)


STAGE_SESSIONS = {"source": ("S0", "S1"), "A": ("S2", "S3")}


def read(ids: list[str], meta: dict[str, Any], log: list[dict[str, Any]], stage: str) -> list[Session]:
    """Reject before any filesystem access: Gate 2B never opens S4/S5/held-out, and each stage its own sessions."""
    allowed = STAGE_SESSIONS[stage]
    if not set(ids) <= set(allowed) or not set(ids) <= {r["session"] for r in meta["files"]}:
        raise PermissionError(f"Gate 2B session firewall: {ids} not permitted in stage {stage}")
    return load_allowed(ids, meta, log)


def exclude(mask: np.ndarray, a: int, b: int, purge: int = 1750) -> np.ndarray:
    out = mask.copy()
    out[max(0, a - purge) : min(len(out), b + purge)] = False
    return out


def folds(masks: list[np.ndarray]) -> list[tuple[list[np.ndarray], list[np.ndarray]]]:
    """Three chronological remaining-observation folds, maintaining original coordinates."""
    result = []
    for k in range(3):
        trains, validations = [], []
        for mask in masks:
            chunks = np.array_split(np.flatnonzero(mask), 3)
            va = np.zeros(len(mask), bool)
            va[chunks[k]] = True
            tr = exclude(mask, int(chunks[k][0]), int(chunks[k][-1]) + 1) if len(chunks[k]) else mask.copy()
            trains.append(tr)
            validations.append(va)
        result.append((trains, validations))
    return result


class SourceFits:
    def __init__(self, sessions: list[Session], out: Path, budget: Any):
        if any(s.session_id not in ("S0", "S1") for s in sessions):
            raise PermissionError("source fits only S0/S1")
        self.sessions, self.out, self.budget = sessions, out, budget
        self.sm = [smooth(s.stream.spikes, FC) for s in sessions]
        self.cache: dict[str, dict[str, np.ndarray]] = {}
        self.ledger: list[dict[str, Any]] = []

    def key(self, masks: list[np.ndarray]) -> str:
        return hashlib.sha256(b"".join(m.tobytes() for m in masks)).hexdigest()[:16]

    def decoder(self, masks: list[np.ndarray]) -> dict[str, np.ndarray]:
        key = self.key(masks)
        if key in self.cache:
            return self.cache[key]
        self.budget.check()
        selected = [q[m] for q, m in zip(self.sm, masks, strict=True)]
        if sum(len(q) for q in selected) < 50:
            raise ValueError("source fold has insufficient decoder observations")
        norm = NormParams.fit(np.concatenate(selected))
        xs, ys = [], []
        for s, sm, mask in zip(self.sessions, self.sm, masks, strict=True):
            m = mask & s.labels.eval_mask & ~np.all(np.abs(s.labels.kinematics) < 1e-3, axis=1)
            x = features_from_smoothed(sm, norm, FC)
            # Every fitted lagged observation is inside the allowed interval.
            for a, e in spans(mask):
                m[a : min(a + FC.history_bins, e)] = False
            xs.append(x[m])
            ys.append(s.labels.kinematics[m])
        x, y = np.concatenate(xs), np.concatenate(ys)
        if len(x) < 20:
            raise ValueError("source fold lacks movement fitting observations")
        w, bias = ridge_solve(x, y, 300000)
        b: dict[str, np.ndarray] = dict(w=w, bias=bias, mean=norm.mean, std=norm.std)
        np.savez_compressed(self.out / f"decoder_{key}.npz", **b)
        self.ledger.append(dict(kind="decoder", key=key, masks=[spans(m) for m in masks], labels=len(y)))
        self.cache[key] = b
        return b

    def pipeline(self, masks: list[np.ndarray], name: str) -> dict[str, Any]:
        b: dict[str, Any] = dict(self.decoder(masks))
        d = LinearDecoder(FC, NormParams(b["mean"], b["std"]), b["w"], b["bias"])
        xs, ys, zz = [], [], []
        for s, sm, mask in zip(self.sessions, self.sm, masks, strict=True):
            x = features_from_smoothed(sm, d.norm, FC)
            m = mask & s.labels.eval_mask
            for a, e in spans(mask):
                m[a : min(a + 24, e)] = False
            xs.append(x[m])
            ys.append(s.labels.kinematics[m])
            zz.append((sm[mask] - b["mean"]) / b["std"])
        x, y, z = np.concatenate(xs), np.concatenate(ys), np.concatenate(zz)
        _, vectors = np.linalg.eigh(z.T @ z)
        pcs = vectors[:, -10:][:, ::-1]
        # Resolve eigenvector signs deterministically; frame is fixed at replay.
        pcs *= np.sign(pcs[np.argmax(np.abs(pcs), axis=0), np.arange(10)])[None]
        b.update(pcs=pcs, ym=y.mean(0), ys=np.maximum(y.std(0), 1e-8))
        move = ~np.all(np.abs(y) < 1e-3, axis=1)
        if len(np.unique(move)) < 2:
            prob = float((move.sum() + 1) / (len(move) + 2))
            b.update(movement_w=np.zeros(x.shape[1]), movement_b=np.log(prob / (1 - prob)))
        else:
            clf = LogisticRegression(C=0.01, max_iter=1000, random_state=0).fit(x, move)
            b.update(movement_w=clf.coef_[0], movement_b=clf.intercept_[0])
        prev, now = [], []
        for sm, mask in zip(self.sm, masks, strict=True):
            pc = ((sm - b["mean"]) / b["std"]) @ pcs
            ix = np.flatnonzero(mask[1:] & mask[:-1]) + 1
            prev.append(pc[ix - 1])
            now.append(pc[ix])
        b["ar_w"], b["ar_b"] = ridge(np.concatenate(prev), np.concatenate(now), 0.1)
        ew, eb = [], []
        # Block bootstrap on retained source data; no resampled time discontinuity enters lags.
        counts = [int((m & s.labels.eval_mask).sum()) for m, s in zip(masks, self.sessions, strict=True)]
        for seed in (0, 1, 2):
            rng = np.random.default_rng(seed)
            blocks = [np.arange(a, min(a + 1500, len(x))) for a in range(0, len(x), 1500)]
            chosen = np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])[: len(x)]
            w, bb = ridge_solve(x[chosen], y[chosen], 300000)
            ew.append(w)
            eb.append(bb)
        b.update(ensemble_w=np.array(ew), ensemble_b=np.array(eb))
        # Gain uses honest within-retained-source blocked decoder predictions.
        predictions = [np.full_like(s.labels.kinematics, np.nan) for s in self.sessions]
        for tr, va in folds(masks):
            di = dict(self.decoder(tr))  # copy: never mutate the cached decoder
            di.update(
                pcs=pcs,
                movement_w=b["movement_w"],
                movement_b=b["movement_b"],
                gain_edges=np.linspace(0, 1, 6),
                gains=np.ones(5),
            )
            for k, s in enumerate(self.sessions):
                q = neural_trace(s.stream.spikes, di, masks[k])["u"]
                predictions[k][va[k]] = q[va[k]]
        yy, pp, probs, valid = [], [], [], []
        from scipy.special import expit

        for s, sm, mask, pred in zip(self.sessions, self.sm, masks, predictions, strict=True):
            static = features_from_smoothed(sm, d.norm, FC)
            yy.append(s.labels.kinematics)
            pp.append(pred)
            probs.append(expit(static @ b["movement_w"] + b["movement_b"]))
            valid.append(mask & s.labels.eval_mask & np.isfinite(pred).all(1))
        gain = GainTable.fit(np.concatenate(pp), np.concatenate(yy), np.concatenate(probs), np.concatenate(valid))
        b.update(gain_edges=gain.edges, gains=gain.gains)
        np.savez_compressed(self.out / f"pipeline_{name}.npz", **b)
        self.ledger.append(
            dict(
                kind="pipeline",
                name=name,
                key=self.key(masks),
                masks=[spans(m) for m in masks],
                label_vectors=counts,
                gain_oof_vectors=int(np.concatenate(valid).sum()),
            )
        )
        self.budget.check()
        return b


def anchors(
    s: Session,
    trace: dict[str, np.ndarray],
    edges: np.ndarray,
    variance: np.ndarray,
    seed: int,
    allowed: np.ndarray | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Simulated uniform anchors, five-second query/delay; history sees arrived payloads only."""
    rng = np.random.default_rng(seed)
    bank = gain_bank(trace)
    hist = np.full((s.stream.n_bins, 24), np.nan)
    events: list[dict[str, Any]] = []
    queue: dict[int, list[tuple[int, np.ndarray]]] = {}
    observed: list[tuple[int, np.ndarray]] = []
    for a, end in zip(edges[:-1], edges[1:], strict=True):
        observed.clear()
        queue.clear()
        for t in range(int(a), int(end)):
            for _issue, utility in queue.get(t, []):
                observed.append((t, utility))
            if observed:
                values = np.array([v for _, v in observed])
                age = (t - observed[-1][0]) * 0.02
                hist[t] = np.stack(
                    [
                        values[-1],
                        values[-3:].mean(0),
                        values[-10:].mean(0),
                        np.full(4, age),
                        np.full(4, len(values)),
                        np.sign(values[-1]),
                    ],
                    1,
                ).ravel()
            if (t - int(a) + 1) % 250:
                continue
            start = t - 49
            ok = s.labels.eval_mask[start : t + 1].copy()
            if allowed is not None:
                ok &= allowed[start : t + 1]
            idx = np.flatnonzero(ok) + start
            arrived = t + 250
            rec: dict[str, Any] = dict(
                query_end=t,
                available_bin=arrived,
                eligible=len(idx) >= 25,
                arrived=arrived < end,
                kind="simulated_uniform_anchor",
            )
            if len(idx) >= 25:
                i = int(rng.choice(idx))
                payload = s.labels.kinematics[i]
                loss = np.mean((payload - bank[i, :5]) ** 2 / variance, 1)
                utility = loss[0] - loss[1:]
                rec.update(anchor_bin=i, payload=payload.tolist(), utility=utility.tolist())
                if arrived < end:
                    queue.setdefault(arrived, []).append((t, utility))
            events.append(rec)
    return hist, events


def windows(
    s: Session,
    trace: dict[str, np.ndarray],
    edges: np.ndarray,
    variance: np.ndarray,
    width: int,
    future: bool,
    history: np.ndarray,
    allowed: np.ndarray | None = None,
    extra: tuple[np.ndarray, ...] = (),
) -> dict[str, np.ndarray]:
    bank = gain_bank(trace)
    utilities, aa, bb = utility_terms(s.labels.kinematics, bank, variance)
    records: dict[str, list[Any]] = {
        k: []
        for k in (
            "raw",
            "utility",
            "a",
            "b",
            "start",
            "end",
            "cut",
            "part",
            "valid",
            "score",
            "loss",
            "energy",
            "count",
            *[f"hist{j + 1}" for j in range(len(extra))],
        )
    }
    active = np.ones(len(bank), bool) if allowed is None else allowed
    for part, (p, q) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        for start in range(int(p), int(q) - width + 1, width):
            end = start + width
            cut = start - 1 if future else end - 1
            # Predictor belongs to the preceding same-duration window, never a partial other file.
            if cut < p or (future and start - p < width):
                continue
            ok = s.labels.eval_mask[start:end]
            valid = int(ok.sum()) >= width / 2 and bool(active[start:end].all()) and bool(active[cut])
            recent_start = max(int(p), cut - 1499)
            continuous = bool(active[recent_start : cut + 1].all())
            score = valid and continuous and start >= 3000 and start - p >= (1750 if part else 0)
            # Retained training segments also need causal warm-up after excluded intervals.
            if allowed is not None:
                score = score and bool(active[max(int(p), start - 1750) : start].all())
            selected = np.flatnonzero(ok) + start
            vals = utilities[selected, 1:].mean(0) if valid else np.full(6, np.nan)
            loss = (
                np.mean((s.labels.kinematics[selected, None] - bank[selected]) ** 2 / variance, (0, 2))
                if valid
                else np.full(7, np.nan)
            )
            values = dict(
                raw=np.r_[trace["raw"][cut], history[cut]],
                utility=vals,
                a=float(aa[selected].mean()) if valid else np.nan,
                b=float(bb[selected].mean()) if valid else np.nan,
                start=start,
                end=end,
                cut=cut,
                part=part,
                valid=valid,
                score=score,
                loss=loss,
                energy=float(np.mean(s.labels.kinematics[selected] ** 2 / variance)) if valid else np.nan,
                count=len(selected),
                **{f"hist{j + 1}": h[cut] for j, h in enumerate(extra)},
            )
            for k, v in values.items():
                records[k].append(v)
    return {k: np.asarray(v) for k, v in records.items()}


def transfer_scale(x: np.ndarray) -> float:
    z = np.nan_to_num(x[: min(len(x), 500)])
    distances = pdist(z)
    return max(float(np.median(distances)), 1e-8) if len(distances) else 1.0


def build_dataset(
    s: Session,
    b: dict[str, Any],
    meta: dict[str, Any],
    variance: np.ndarray,
    allowed: np.ndarray | None = None,
    frame: dict[str, Any] | None = None,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> dict[str, Any]:
    """Seed 0 anchor history is the primary A1 tier; seeds 1/2 are robustness histories (keys hist1, hist2)."""
    edges = boundaries(meta, s.session_id)
    trace = context(s.stream.spikes, b, edges, allowed, frame)
    hist = [anchors(s, trace, edges, variance, seed, allowed) for seed in seeds]
    data = {
        f"{width}_{direction}": windows(
            s, trace, edges, variance, width, direction == "future", hist[0][0], allowed, tuple(h for h, _ in hist[1:])
        )
        for width in (10, 50, 250)
        for direction in ("current", "future")
    }
    return dict(trace=trace, data=data, events={seed: ev for seed, (_, ev) in zip(seeds, hist, strict=True)})
