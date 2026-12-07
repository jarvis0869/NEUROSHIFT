"""Independent verification of serialized source transforms and ridge priors."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def audit_source(path: Path) -> dict:
    with np.load(path / "models.npz", allow_pickle=False) as loaded:
        f = {k: loaded[k] for k in loaded.files}
    with np.load(path / "source_samples.npz", allow_pickle=False) as loaded:
        samples = {k: loaded[k] for k in loaded.files}
    diagnostics = json.loads((path / "diagnostics.json").read_text())
    covariance = np.asarray(diagnostics["source_covariance"])
    whitening_error = float(np.max(np.abs(f["matrix"].T @ covariance @ f["matrix"] - np.eye(2))))
    # matrix=D^-1 Q U / sqrt(eigenvalue), A=D W0, so A^T D matrix=0.
    null_error = float(np.max(np.abs((f["scale"][:, None] * f["w"]).T @ (f["scale"][:, None] * f["matrix"]))))
    if whitening_error > 1e-8 or null_error > 1e-8:
        raise AssertionError("serialized source projection failed independent algebra")
    coef_error = 0.0
    identity = np.array([[1.0, 0], [0, 1], [0, 0]])
    for key, field, offset in [
        ("neural", "bs", 0),
        ("quadratic", "bq", 0),
        ("source_affine", "theta_source", identity),
        ("full", "full_source", 0),
    ]:
        d = diagnostics[key]
        gram, cross = np.asarray(d["gram"]), np.asarray(d["cross"])
        expected = np.linalg.solve(gram + d["alpha"] * np.eye(len(gram)), cross) + offset
        np.testing.assert_allclose(expected, f[field], rtol=1e-10, atol=1e-10)
        coef_error = max(coef_error, float(np.max(np.abs(expected - f[field]))))
    for i in range(3):
        x = samples[f"s{i}_x"]
        v = x @ f["w"]
        z = np.clip((x - f["mean"]) @ f["matrix"], -8, 8)
        raw_q = np.c_[v[:, 0] ** 2 - v[:, 1] ** 2, 2 * v[:, 0] * v[:, 1]]
        q = np.clip((raw_q - f["quad_mean"]) @ f["quad_matrix"], -8, 8)
        np.testing.assert_allclose(v, samples[f"s{i}_v"], atol=1e-12)
        np.testing.assert_allclose(z, samples[f"s{i}_z"], atol=1e-12)
        np.testing.assert_allclose(q, samples[f"s{i}_qz"], atol=1e-12)
    return dict(
        status="passed",
        projection_whitening_max_error=whitening_error,
        readout_nullspace_max_error=null_error,
        source_prior_max_error=coef_error,
        source_samples_verified=3,
        raw_recordings_opened=0,
        secondary_executed=False,
    )
