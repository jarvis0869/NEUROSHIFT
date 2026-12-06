"""Finite, source-selected Gate 2B regression, classification and calibration fits."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from neuroshift.v2.headroom import ridge
from neuroshift.v2.predictability import GROUPS, design_matrix, predict_utility

VARIANTS: dict[str, list[int]] = {
    "full": list(range(80)),
    "movement": [69, 70],
    "time": [79],
    "history": list(range(80, 104)),
    "nuisance": [69, 70],
    "nuisance_direction": [69, 70, *range(48, 64)],
    "nuisance_dynamics": [69, 70, *range(16, 48)],
    "nuisance_ensemble": [69, 70, *range(71, 79)],
}
for _group, (_a, _b) in GROUPS.items():
    VARIANTS["without_" + _group] = [j for j in range(80) if not _a <= j < _b]


def source_partition(data: dict[str, np.ndarray], sid: str, cfg: dict[str, Any]) -> np.ndarray:
    return np.array([int(start) // 1500 in cfg["source_design_blocks"][sid] for start in data["start"]])


def combine(data: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {key: np.concatenate([d[key] for d in data]) for key in data[0]}


def imputation(x: np.ndarray) -> np.ndarray:
    return np.array([np.median(q[np.isfinite(q)]) if np.isfinite(q).any() else 0 for q in x.T])


def preprocessing(x: np.ndarray, family: str) -> dict[str, Any]:
    med = imputation(x)
    filled = np.where(np.isfinite(x), x, med)
    lo, hi = np.quantile(filled, [0.005, 0.995], axis=0)
    clipped = np.clip(filled, lo, hi)
    m: dict[str, Any] = dict(
        impute=med, lower=lo, upper=hi, mean=clipped.mean(0), scale=np.maximum(clipped.std(0), 1e-8), family=family
    )
    z = np.c_[(clipped - m["mean"]) / m["scale"], (~np.isfinite(x)).astype(float)]
    m["knots"] = np.quantile(z, [0.25, 0.5, 0.75], axis=0)
    return m


def fit_model(data: dict[str, np.ndarray], indices: list[int], family: str, lam: float) -> dict[str, Any]:
    ok = data["score"] & np.isfinite(data["utility"]).all(1)
    if ok.sum() < 20:
        raise ValueError("fewer than20 source utility fitting windows after purge")
    x = data["raw"][ok][:, indices]
    m = preprocessing(x, family)
    z = design_matrix(x, m)
    y = data["utility"][ok]
    if family == "factorised":
        y = np.c_[data["a"][ok], data["b"][ok], y[:, 4:]]
    m["w"], m["bias"] = ridge(z, y, lam)
    m.update(indices=indices, penalty=lam, fit_windows=int(ok.sum()))
    return m


def fit_logistic(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if len(y) < 1 or len(np.unique(y)) < 2:
        p = float((y.sum() + 1) / (len(y) + 2))
        return (
            np.zeros(x.shape[1]),
            np.array(np.log(p / (1 - p))),
            dict(n=len(y), positive=int(y.sum()), degenerate=True),
        )
    clf = LogisticRegression(C=1, max_iter=1000, random_state=0).fit(x, y)
    return clf.coef_[0], clf.intercept_[0], dict(n=len(y), positive=int(y.sum()), degenerate=False)


def calibrate(m: dict[str, Any], train: dict[str, np.ndarray], calibration: dict[str, np.ndarray]) -> None:
    ii = m["indices"]
    tr = train["score"] & np.isfinite(train["utility"]).all(1)
    ca = calibration["score"] & np.isfinite(calibration["utility"]).all(1)
    z = design_matrix(train["raw"][tr][:, ii], m)
    q = design_matrix(calibration["raw"][ca][:, ii], m)
    for name, neutral in (("beneficial", True), ("harm", False)):
        ws, bs, cws, cbs, counts = [], [], [], [], []
        for j in range(6):
            v = train["utility"][tr, j]
            subset = np.abs(v) > 0.02 if neutral else np.ones(len(v), bool)
            y = v > 0.02 if neutral else v < -0.02
            w, b, count = fit_logistic(z[subset], y[subset])
            cv = calibration["utility"][ca, j]
            cs = np.abs(cv) > 0.02 if neutral else np.ones(len(cv), bool)
            cy = cv > 0.02 if neutral else cv < -0.02
            # Logistic recalibration on held source blocks only, without changing ranking direction.
            cw, cb, calcount = fit_logistic((q @ w + b)[cs, None], cy[cs])
            ws.append(w)
            bs.append(b)
            cws.append(float(cw[0]))
            cbs.append(float(cb))
            counts.append(dict(fit=count, calibration=calcount))
        m[name + "_w"] = np.array(ws).T
        m[name + "_bias"] = np.array(bs)
        m[name + "_cal_w"] = np.array(cws)
        m[name + "_cal_b"] = np.array(cbs)
        m[name + "_counts"] = counts
    pred = predict_utility(calibration["raw"][ca][:, ii], m)
    residual = calibration["utility"][ca] - pred
    if not len(residual):
        m.update(interval_radius=np.full(6, np.inf), interval_calibration_windows=0)
    else:
        # Block inflation: maximum of pooled90% absolute residual and median block90% quantile.
        block = calibration["start"][ca] // 1500
        per = [np.quantile(np.abs(residual[block == k]), 0.9, axis=0) for k in np.unique(block)]
        m.update(
            interval_radius=np.maximum(np.quantile(np.abs(residual), 0.9, axis=0), np.median(per, axis=0)),
            interval_calibration_windows=len(residual),
        )


def score_model(data: dict[str, np.ndarray], model: dict[str, Any]) -> np.ndarray:
    return predict_utility(data["raw"][:, model["indices"]], model)


def source_select(
    outer: list[tuple[dict[str, np.ndarray], dict[str, np.ndarray]]],
    train: dict[str, np.ndarray],
    calibration: dict[str, np.ndarray],
    indices: list[int],
    ledger: list[dict[str, Any]],
    name: str,
    families: tuple[str, ...] = ("linear", "factorised", "additive"),
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    choices = []
    for family in families:
        for lam in (0.1, 1.0, 10.0):
            error, counts = 0.0, 0
            record: dict[str, Any] = dict(name=name, family=family, penalty=lam, folds=[])
            for tr, va in outer:
                try:
                    m = fit_model(tr, indices, family, lam)
                    ok = va["score"] & np.isfinite(va["utility"]).all(1)
                    p = score_model(va, m)
                    err = float(np.sum((p[ok, 2] - va["utility"][ok, 2]) ** 2))
                    error += err
                    counts += int(ok.sum())
                    record["folds"].append(dict(status="ok", n=int(ok.sum()), squared_error=err))
                except ValueError as exc:
                    record["folds"].append(dict(status="unevaluable", reason=str(exc)))
            valid = counts > 0 and all(r["status"] == "ok" for r in record["folds"])
            record.update(status="ok" if valid else "unevaluable", n=counts, mse=error / counts if valid else None)
            ledger.append(record)
            if valid:
                choices.append((error / counts, families.index(family), -lam, family, lam))
    if not choices:
        raise ValueError(f"no evaluable source utility selection: {name}")
    best = min(choices)
    fits = {}
    for family in families:
        eligible = [c for c in choices if c[3] == family]
        if not eligible:
            continue
        chosen = min(eligible)
        m = fit_model(train, indices, family, chosen[4])
        calibrate(m, train, calibration)
        fits[family] = m
    return fits[best[3]], fits


def prior_settings(train: dict[str, np.ndarray], model: dict[str, Any]) -> dict[str, Any]:
    """Freeze downstream effective-prior selection using source prequential anchor simulations."""
    ok = train["score"] & np.isfinite(train["a"])
    z = design_matrix(train["raw"][ok][:, model["indices"]], model)
    aa = train["a"][ok]
    w, b = ridge(z, aa[:, None], model["penalty"])
    phi = np.c_[z, np.ones(len(z))]
    theta = np.r_[w[:, 0], b]
    noise = max(float(np.mean((phi @ theta - aa) ** 2)), 0.01)
    trials = []
    # A source window anchor proxy supplies one projected target; no target label is read here.
    for strength in (1, 10, 100):
        precision = np.eye(phi.shape[1]) * strength
        eta = precision @ theta
        mse = []
        for k in range(len(phi)):
            mean = np.linalg.solve(precision, eta)
            mse.append(float((phi[k] @ mean - aa[k]) ** 2))
            if k >= 5 and (k + 1) % 5 == 0:
                q = phi[k - 5]
                value = aa[k - 5]
                precision += np.outer(q, q) / noise
                eta += q * value / noise
        trials.append(dict(strength=strength, mse=float(np.mean(mse))))
    selected = min(trials, key=lambda x: (x["mse"], -x["strength"]))
    return dict(
        effective_prior=selected["strength"],
        trials=trials,
        theta=theta,
        noise_variance=noise,
        treatment="MAP",
        bayes_mean_matches_map=True,
        safety_feasible=False,
        source_selection_limit="window-average projected-anchor proxy; not human feedback",
    )


def event_probability(z: np.ndarray, w: np.ndarray, bias: np.ndarray) -> np.ndarray:
    return expit(z @ w + bias)
