"""Independent normal-equation, raw-future-metric and feedback-payload reconstruction."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

BUDGETS = [0, 1, 2, 5, 10, 20]
ARMS = [f"{f}{k:02}" for f in ["F", "A"] for k in BUDGETS] + ["L10", "L20", "Q20", "U00"]


def matrix(vector: np.ndarray, width: int) -> np.ndarray:
    a = np.zeros((*vector.shape[:-1], width, width))
    i, j = np.triu_indices(width)
    a[..., i, j] = vector
    a[..., j, i] = vector
    return a


def score(sse: np.ndarray, sy: np.ndarray, yy: np.ndarray, n: int) -> float | None:
    if n < 2 or np.any(yy - sy**2 / n <= 1e-10):
        return None
    return float(np.mean(1 - sse / (yy - sy**2 / n)))


def independent(path: Path, rows: dict, frozen: dict, diagnostic: dict) -> dict:
    with np.load(path, allow_pickle=False) as f:
        a = {k: f[k] for k in f.files}
    identity = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    initial = dict(
        full=frozen["full_source"],
        affine=frozen["theta_source"],
        legacy=identity,
        quadratic=np.concatenate([identity, frozen["bq"]]),
    )
    maxcoef, maxmetric, checks = 0.0, 0.0, 0
    for family, prior in initial.items():
        source = "affine" if family == "legacy" else family
        width = len(prior)
        penalty = np.ones(width)
        if family == "full":
            penalty[:] = 10
        if family == "quadratic":
            penalty[3:] = 10
        precision = np.diag(penalty)
        eta = penalty[:, None] * prior
        grams = matrix(a[source + "_query_xx"], width)
        for k, snapshot in enumerate(a[family + "_snapshots"]):
            if k:
                n = int(a[source + "_query_count"][k - 1])
                if n:
                    precision += grams[k - 1] / (n * float(frozen["noise"]))
                    eta += a[source + "_query_xy"][k - 1] / (n * float(frozen["noise"]))
            expected = np.linalg.solve(precision, eta)
            difference = float(np.max(np.abs(expected - snapshot)))
            maxcoef = max(maxcoef, difference)
            if difference > 1e-8:
                raise AssertionError("independent update mismatch")
            checks += 1
    for arm in ARMS:
        if arm == "U00":
            family, cap = "full", 0
        else:
            family = {"F": "full", "A": "affine", "L": "legacy", "Q": "quadratic"}[arm[0]]
            cap = int(arm[1:])
        name = "affine" if family == "legacy" else family
        width = len(initial[family])
        grams = matrix(a[name + "_interval_xx"], width)
        ss = np.zeros(2)
        for i, gram in enumerate(grams):
            c = np.zeros((193, 2)) if arm == "U00" else a[family + "_snapshots"][min(i, cap)]
            ss += (
                np.diag(c.T @ gram @ c)
                - 2 * np.sum(c * a[name + "_interval_xy"][i], axis=0)
                + a[name + "_interval_residual_yy"][i]
            )
        sy = a[name + "_interval_sum_y"].sum(0)
        yy = a[name + "_interval_yy"].sum(0)
        n = int(a[name + "_interval_count"].sum())
        recovered = score(ss, sy, yy, n)
        observed = rows[arm]["prequential_r2"]
        if recovered is None or observed is None:
            assert recovered is observed
        else:
            difference = abs(recovered - observed)
            maxmetric = max(maxmetric, difference)
            if difference > 1e-8:
                raise AssertionError("whole-session sufficient-statistic metric mismatch")
        checks += 1
        c = (
            np.zeros((193, 2))
            if arm == "U00"
            else a[family + "_snapshots"][min(cap, len(a[family + "_snapshots"]) - 1)]
        )
        gram = matrix(a[name + "_future_xx"], width)
        fsse = (
            np.diag(c.T @ gram @ c) - 2 * np.sum(c * a[name + "_future_xy"], axis=0) + a[name + "_future_residual_yy"]
        )
        recovered = score(fsse, a[name + "_future_sum_y"], a[name + "_future_yy"], int(a[name + "_future_count"]))
        observed = rows[arm]["future_r2"]
        if recovered is None or observed is None:
            assert recovered is observed
        else:
            difference = abs(recovered - observed)
            maxmetric = max(maxmetric, difference)
            if difference > 1e-8:
                raise AssertionError("future sufficient-statistic metric mismatch")
        checks += 1
    truth = a["future_y"]
    v = a["future_v"]
    counts = a["target_trial_counts"][100:]
    phi = np.c_[v, np.ones(len(v))]
    raw_quad = np.c_[v[:, 0] ** 2 - v[:, 1] ** 2, 2 * v[:, 0] * v[:, 1]]
    z = np.clip((raw_quad - frozen["quad_mean"]) @ frozen["quad_matrix"], -8, 8)
    qphi = np.c_[phi, z]
    for arm in ARMS:
        cap = 0 if arm == "U00" else int(arm[1:])
        if arm.startswith("F"):
            pred = a["future_prediction"][:, BUDGETS.index(cap)]
        elif arm == "U00":
            pred = v
        else:
            family = {"A": "affine", "L": "legacy", "Q": "quadratic"}[arm[0]]
            coef = a[family + "_snapshots"][min(cap, len(a[family + "_snapshots"]) - 1)]
            pred = (qphi if family == "quadratic" else phi) @ coef
        recovered = score(np.sum((pred - truth) ** 2, axis=0), truth.sum(0), np.sum(truth**2, axis=0), len(truth))
        observed = rows[arm]["future_r2"]
        if recovered is None or observed is None:
            assert recovered is observed
        else:
            difference = abs(recovered - observed)
            maxmetric = max(maxmetric, difference)
            if difference > 1e-8:
                raise AssertionError("complete-future R2 mismatch")
        offset = 0
        angles = []
        for n in counts:
            n = int(n)
            if n:
                pp, yy = pred[offset : offset + n], truth[offset : offset + n]
                cosine = np.sum(pp * yy, axis=1) / np.maximum(np.sqrt(np.sum(pp**2, axis=1)), 1e-12)
                angles.append(float(np.mean(np.degrees(np.arccos(np.clip(cosine, -1, 1))))))
            offset += n
        assert offset == len(truth)
        expected_angle = float(np.mean(angles)) if angles else None
        if expected_angle is None:
            assert rows[arm]["future_angle"] is None
        else:
            np.testing.assert_allclose(expected_angle, rows[arm]["future_angle"], rtol=0, atol=1e-8)
        checks += 2
    for i, event in enumerate(diagnostic["feedback"], 1):
        starts = a[f"query{i:02}_starts"]
        targets = a[f"query{i:02}_targets"]
        cursor = a[f"query{i:02}_cursor"]
        target = targets[np.searchsorted(starts, np.arange(len(cursor)), side="right") - 1]
        delta = target - cursor
        length = np.linalg.norm(delta, axis=1)
        valid = np.isfinite(delta).all(1) & (length > 1e-8)
        direction = np.zeros_like(delta)
        direction[valid] = delta[valid] / length[valid, None]
        assert event["derived_direction_sha256"] == hashlib.sha256(direction.tobytes() + valid.tobytes()).hexdigest()
        assert event["index"] == 5 * i - 1
        ta, tb = a["trials"][5 * i - 1]
        assert event["start"] == ta and event["end"] == tb - 1 and event["available"] >= tb - 1
        assert event["target_scalars"] == 2 * len(starts) and event["target_change_indices"] == len(starts)
        assert event["derived_label_vectors"] == int(valid.sum())
        assert event["materialized_label_array_bytes"] == direction.nbytes + valid.nbytes
        assert event["compressed_target_payload_bytes"] == targets.nbytes + starts.nbytes
        checks += 7
    for arm in ARMS:
        k = rows[arm]["queries"]
        paid = diagnostic["feedback"][:k]
        for key in [
            "target_scalars",
            "target_change_indices",
            "derived_label_vectors",
            "compressed_target_payload_bytes",
            "materialized_label_array_bytes",
            "duration_seconds",
        ]:
            np.testing.assert_allclose(rows[arm][key], sum(e[key] for e in paid), rtol=0, atol=1e-8)
            checks += 1
    return dict(
        checks=checks,
        maximum_coefficient_difference=maxcoef,
        maximum_R2_difference=maxmetric,
        future_angles="all sixteen traces from complete saved predictions or saved v and frozen coefficients",
        whole_R2="independent normal equations and packed score-interval sufficient statistics",
        payload="lossless target changes and observed cursor; exact direction/validity digest reconstructed",
        privileged_refs="archival only, no new fitting or raw replay",
    )


def audit_run(run: Path, frozen: dict) -> dict:
    rows = json.loads((run / "rows.json").read_text())
    records = []
    for date in sorted({r["date"] for r in rows}):
        table = {r["arm"]: r for r in rows if r["date"] == date}
        d = json.loads((run / (date + "_diagnostics.json")).read_text())
        records.append(dict(date=date, **independent(run / (date + ".npz"), table, frozen, d)))
    return dict(
        status="passed",
        total_checks=sum(r["checks"] for r in records),
        dates=records,
        maximum_R2_difference=max((r["maximum_R2_difference"] for r in records), default=0),
        maximum_coefficient_difference=max((r["maximum_coefficient_difference"] for r in records), default=0),
        raw_recordings_opened=0,
        new_source_fits=0,
        secondary_experiments=0,
    )
