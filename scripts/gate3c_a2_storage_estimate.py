"""Compute the A2 retention estimate using existing A1 row metadata only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROWS = ROOT / "results/v3/gate3c_a1/20261207T153623Z_primary/rows.json"


def estimate() -> dict:
    cfg = json.loads((ROOT / "configs/v3/gate3c_amendment2.json").read_text())
    rows = [x for x in json.loads(ROWS.read_text()) if x["arm"] == "P07"]
    future = sum(x["future_count"] for x in rows)
    trials = sum(x["trial_count"] for x in rows)
    p = cfg["model"]["feature_rows"]
    queries = sum(min(cfg["curve"]["primary_budget"], x["trial_count"] // 5) for x in rows)
    intervals = queries + len(rows)
    stat_bytes = p * (p + 1) // 2 * 8 + p * 2 * 8 + 64
    # Six full future predictions plus target and base-v arrays. Store21 snapshots
    # as a conservative bound, although the registered curve needs only six.
    vectors = len(cfg["curve"]["query_budgets"]) + 2
    bound = (
        (queries + intervals + len(rows)) * stat_bytes
        + future * 2 * 8 * vectors
        + trials * cfg["replay_traces"] * 48
        + len(rows) * 21 * p * 2 * 8
        + 20_000_000
    )
    allocation = cfg["budget"]["allocations_bytes"]["retained"]
    return dict(
        status="artifact_metadata_storage_estimate_not_new_run",
        future_valid_bins=future,
        structural_trials=trials,
        paid_gram_slots=queries,
        score_interval_slots=intervals,
        packed_stat_bytes=stat_bytes,
        estimated_uncompressed_retained_bytes=bound,
        retained_allocation_bytes=allocation,
        within_retained_allocation=bound < allocation,
        raw_recordings_opened=0,
        new_scientific_fits=0,
        caveat=(
            "Array-plan estimate; implementation must verify its exact header, ledger "
            "and workspace bounds before raw access."
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = estimate()
    with args.output.open("x") as handle:
        handle.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not result["within_retained_allocation"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
