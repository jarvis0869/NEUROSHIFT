"""Independent A3 chronology, normal-equation, metric and paid-payload reconstruction."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from benchmarks.neurobench.v3.gate3c_a2_audit import matrix, score
from benchmarks.neurobench.v3.gate3c_a3_eval import LIVE, NEW, RESET


def expected_history(registry: dict, ordinal: int, cap: int, family: str) -> list:
    available = sorted(
        [key for key in registry if key[0] < ordinal and key[1] <= cap],
        key=lambda key: (key[0], key[1], registry[key]["meta"]["trial_id"]),
    )
    if family == "P" or not available:
        return available
    latest = max(key[0] for key in available)
    recent = [key for key in available if key[0] == latest]
    if family == "M":
        return recent
    seed = np.random.SeedSequence([0, ordinal, cap])
    indices = np.random.default_rng(seed).choice(len(available), len(recent), replace=False)
    return [available[int(j)] for j in sorted(indices)]


def audit_run(run: Path, old: Path, cfg: dict, frozen: dict) -> dict:
    all_rows = json.loads((run / "rows.json").read_text())
    tables = {d: {r["arm"]: r for r in all_rows if r["date"] == d} for d in cfg["data"]["assessment_dates"]}
    registry: dict = {}
    checks, maximum_coef, maximum_metric = 0, 0.0, 0.0
    per_date = []
    schema = hashlib.sha256(
        json.dumps(dict(model=cfg["accepted_decoder"], hashes=cfg["accepted_sha256"]), sort_keys=True).encode()
    ).hexdigest()
    prior = frozen["full_source"]
    width, noise = len(prior), float(frozen["noise"])

    def equal(a, b, name: str) -> None:
        nonlocal checks, maximum_metric
        if a is None or b is None:
            assert a is b, name
        else:
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-8, err_msg=name, equal_nan=True)
            aa, bb = np.asarray(a), np.asarray(b)
            if aa.size and np.isfinite(aa).all() and np.isfinite(bb).all():
                maximum_metric = max(maximum_metric, float(np.max(np.abs(aa - bb))))
        checks += 1

    for ordinal, date in enumerate(cfg["data"]["assessment_dates"]):
        table = tables[date]
        if not table:
            continue
        diag = json.loads((run / (date + "_diagnostics.json")).read_text())
        references = json.loads((run / (date + "_evidence.json")).read_text())
        accepted_events = json.loads((old / (date + "_diagnostics.json")).read_text())["feedback"]
        with np.load(run / (date + ".npz"), allow_pickle=False) as archive:
            a = {key: archive[key] for key in archive.files}
        with np.load(old / (date + ".npz"), allow_pickle=False) as archive:
            b = {
                key: archive[key]
                for key in archive.files
                if key.startswith("full_")
                or key.startswith("query")
                or key
                in ["future_y", "future_prediction", "target_trial_counts", "target_trial_sum", "target_trial_square"]
            }
        g = matrix(b["full_query_xx"], width)
        current: list[dict] = []
        assert len(references) == len(accepted_events) == len(g)
        for i, reference in enumerate(references):
            meta = {key: value for key, value in reference.items() if key != "digest"}
            expected = dict(
                session=ordinal,
                date=date,
                dataset_sha256=cfg["allowed_inputs"][ordinal]["sha256"],
                schema=schema,
                **accepted_events[i],
                query=i + 1,
                count=int(b["full_query_count"][i]),
            )
            assert meta == expected
            n = expected["count"]
            gram = g[i] / (n * noise) if n else np.zeros((width, width))
            cross = b["full_query_xy"][i] / (n * noise) if n else np.zeros((width, 2))
            digest = hashlib.sha256(
                json.dumps(meta, sort_keys=True).encode() + gram.tobytes() + cross.tobytes()
            ).hexdigest()
            assert digest == reference["digest"]
            current.append(dict(meta=meta, gram=gram, cross=cross, digest=digest))
            # Reconstruct every paid direction and validity from archived target changes/cursor.
            starts, targets, cursor = (b[f"query{i + 1:02}_{key}"] for key in ["starts", "targets", "cursor"])
            target = targets[np.searchsorted(starts, np.arange(len(cursor)), side="right") - 1]
            delta = target - cursor
            length = np.linalg.norm(delta, axis=1)
            valid = np.isfinite(delta).all(1) & (length > 1e-8)
            direction = np.zeros_like(delta)
            direction[valid] = delta[valid] / length[valid, None]
            assert hashlib.sha256(direction.tobytes() + valid.tobytes()).hexdigest() == meta["derived_direction_sha256"]
            assert meta["target_scalars"] == 2 * len(starts)
            assert meta["derived_label_vectors"] == int(valid.sum())
            checks += 5
        coefficients: dict = {"R": a["reset_snapshots"]}
        for arm in NEW:
            if arm == "Z00":
                continue
            cap, family = int(arm[1:]), arm[0]
            selected = expected_history(registry, ordinal, cap, family)
            actual = diag["histories"][arm]
            expected_refs = [
                dict(date=registry[k]["meta"]["date"], query=k[1], digest=registry[k]["digest"]) for k in selected
            ]
            assert actual == expected_refs, f"noncausal, higher-budget or wrong retrieval: {date}/{arm}"
            precision, eta = 10 * np.eye(width), 10 * prior.copy()
            for key in selected:
                precision += registry[key]["gram"]
                eta += registry[key]["cross"]
            coefficients[arm] = a[arm + "_snapshots"]
            assert len(coefficients[arm]) == min(cap, len(current)) + 1
            for q, observed in enumerate(coefficients[arm]):
                if q:
                    precision += current[q - 1]["gram"]
                    eta += current[q - 1]["cross"]
                expected_coef = np.linalg.solve(precision, eta)
                difference = float(np.max(np.abs(expected_coef - observed)))
                maximum_coef = max(maximum_coef, difference)
                if difference > 1e-8:
                    raise AssertionError(f"independent canonical coefficient mismatch {date}/{arm}/{q}")
                checks += 1
        coefficients["Z00"] = coefficients["P10"][:1]
        precision, eta = 10 * np.eye(width), 10 * prior.copy()
        for q, observed in enumerate(coefficients["R"]):
            if q:
                precision += current[q - 1]["gram"]
                eta += current[q - 1]["cross"]
            difference = float(np.max(np.abs(np.linalg.solve(precision, eta) - observed)))
            maximum_coef = max(maximum_coef, difference)
            if difference > 1e-8:
                raise AssertionError("reset prior duplicated or altered")
            checks += 1
        equal(a["reset_snapshots"], b["full_snapshots"], "all reset snapshots")
        grams = matrix(b["full_interval_xx"], width)
        fgram = matrix(b["full_future_xx"], width)
        for j, arm in enumerate(LIVE):
            if arm in RESET:
                snapshots, cap = coefficients["R"], int(arm[1:])
            elif arm == "U00_reference":
                snapshots, cap = np.zeros((1, width, 2)), 0
            else:
                snapshots, cap = coefficients[arm], 0 if arm == "Z00" else int(arm[1:])
            sse = np.zeros(2)
            for interval, gram in enumerate(grams):
                coef = snapshots[min(interval, cap, len(snapshots) - 1)]
                sse += np.diag(coef.T @ gram @ coef) - 2 * np.sum(coef * b["full_interval_xy"][interval], axis=0)
                sse += b["full_interval_residual_yy"][interval]
            sy, yy = b["full_interval_sum_y"].sum(0), b["full_interval_yy"].sum(0)
            n = int(b["full_interval_count"].sum())
            equal(score(sse, sy, yy, n), table[arm]["prequential_r2"], "whole R2 from independent score moments")
            coef = snapshots[min(cap, len(snapshots) - 1)]
            fsse = np.diag(coef.T @ fgram @ coef) - 2 * np.sum(coef * b["full_future_xy"], axis=0)
            fsse += b["full_future_residual_yy"]
            equal(
                score(fsse, b["full_future_sum_y"], b["full_future_yy"], int(b["full_future_count"])),
                table[arm]["future_r2"],
                "future R2 from independent moments",
            )
            equal(a["target_trial_counts"], b["target_trial_counts"], "fixed scoring counts")
            equal(score(a["trial_sse"][:, j].sum(0), sy, yy, n), table[arm]["prequential_r2"], "saved trial SSE")
            paid = current[: table[arm]["queries"]]
            for key in [
                "target_scalars",
                "target_change_indices",
                "derived_label_vectors",
                "compressed_target_payload_bytes",
                "materialized_label_array_bytes",
                "observed_cursor_bytes",
                "duration_seconds",
            ]:
                equal(sum(r["meta"][key] for r in paid), table[arm][key], "paid prefix cost")
        truth = b["future_y"]
        for j, arm in enumerate(NEW):
            pred = a["future_prediction"][:, j]
            equal(
                score(np.sum((pred - truth) ** 2, axis=0), truth.sum(0), np.sum(truth**2, axis=0), len(truth)),
                table[arm]["future_r2"],
                "complete saved future predictions",
            )
            offset, trial_angles = 0, []
            for count in b["target_trial_counts"][100:]:
                count = int(count)
                if count:
                    pp, yy = pred[offset : offset + count], truth[offset : offset + count]
                    cosine = np.sum(pp * yy, axis=1) / np.maximum(np.linalg.norm(pp, axis=1), 1e-12)
                    trial_angles.append(float(np.mean(np.degrees(np.arccos(np.clip(cosine, -1, 1))))))
                offset += count
            assert offset == len(truth)
            equal(float(np.mean(trial_angles)) if trial_angles else None, table[arm]["future_angle"], "future angle")
        for arm in ["P00", "M00", "J00", "S00", "F20_reference"]:
            source = "R20" if arm == "F20_reference" else "R00"
            for key in ["future_r2", "future_angle", "prequential_r2", "count", "future_count"]:
                equal(table[arm][key], table[source][key], "zero/reference alias")
        # Publish current data only after current-date reconstruction; next views cannot use future labels.
        for i, value in enumerate(current, 1):
            assert (ordinal, i) not in registry
            registry[ordinal, i] = value
        per_date.append(
            dict(date=date, records=len(current), historical_records_available_before=len(registry) - len(current))
        )
    reads = json.loads((run / "read_log.json").read_text())
    assert [r["date"] for r in reads] == cfg["data"]["assessment_dates"]
    assert all(r["role"] == "primary" and r["loaded"] for r in reads)
    return dict(
        status="passed",
        total_checks=checks,
        maximum_coefficient_difference=maximum_coef,
        maximum_metric_difference=maximum_metric,
        dates=per_date,
        registered_data_records=len(registry),
        raw_recordings_opened=0,
        source_fits=0,
        prior_copies_per_solve=1,
        P10_upper_prefix_leakage=0,
        chronology_violations=0,
        metric_scope=(
            "All new future R2/angles from complete saved predictions; whole R2 from old shared moments. "
            "Whole angles are descriptive saved per-trial summaries."
        ),
    )
