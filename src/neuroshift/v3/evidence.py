"""Data-only, self-funded chronological evidence for the frozen full-neural decoder."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from neuroshift.v3.budgeted import BUDGETS
from neuroshift.v3.residual import solve_spd


@dataclass(frozen=True)
class Evidence:
    meta: Mapping
    gram: np.ndarray
    cross: np.ndarray
    digest: str

    @property
    def identity(self) -> tuple:
        m = self.meta
        return m["dataset_sha256"], m["date"], m["trial_id"], m["start"], m["end"]

    @classmethod
    def create(cls, meta: dict, xx: np.ndarray, xy: np.ndarray, noise: float) -> Evidence:
        n = int(meta["count"])
        if noise <= 0 or n < 0 or xx.ndim != 2 or xx.shape[0] != xx.shape[1] or xy.shape != (len(xx), 2):
            raise ValueError("invalid data-only evidence schema")
        if not np.isfinite(xx).all() or not np.isfinite(xy).all():
            raise FloatingPointError("nonfinite data-only evidence")
        if n == 0 and (np.any(xx) or np.any(xy)):
            raise ValueError("zero-valid query has nonzero information")
        gram = np.array(xx / (n * noise) if n else np.zeros_like(xx), dtype=float)
        cross = np.array(xy / (n * noise) if n else np.zeros_like(xy), dtype=float)
        gram.setflags(write=False)
        cross.setflags(write=False)
        copied = dict(meta)
        digest = hashlib.sha256(
            json.dumps(copied, sort_keys=True).encode() + gram.tobytes() + cross.tobytes()
        ).hexdigest()
        return cls(MappingProxyType(copied), gram, cross, digest)

    def reference(self) -> dict:
        return dict(**self.meta, digest=self.digest)


def add_unique(store: dict, record: Evidence) -> bool:
    previous = store.get(record.identity)
    if previous is not None:
        if previous.digest != record.digest:
            raise ValueError("same acquisition identity has conflicting evidence")
        return False
    store[record.identity] = record
    return True


class EvidenceBank:
    """Publish only completed dates. Views enforce each trajectory's own paid cap."""

    def __init__(self, inputs: list[dict], schema: str, width: int = 193):
        self.inputs, self.schema, self.width = inputs, schema, width
        self.records: dict[tuple, Evidence] = {}
        self.next_session = 0
        self.active: int | None = None

    def begin(self, ordinal: int) -> None:
        if self.active is not None or ordinal != self.next_session or ordinal >= len(self.inputs):
            raise PermissionError("sessions must start exactly once in frozen chronological order")
        self.active = ordinal

    def view(self, ordinal: int, cap: int, family: str) -> tuple[Evidence, ...]:
        if ordinal != self.active or cap not in BUDGETS or family not in ["R", "P", "M", "J"]:
            raise PermissionError("unavailable session, cap or history rule")
        # Filter metadata before touching matrices. Higher-cap/future records never enter this view.
        eligible = sorted(
            (r for r in self.records.values() if r.meta["session"] < ordinal and r.meta["query"] <= cap),
            key=lambda r: (r.meta["session"], r.meta["query"], r.meta["trial_id"]),
        )
        if family == "R" or not eligible:
            return ()
        if family == "P":
            return tuple(eligible)
        last = max(r.meta["session"] for r in eligible)
        recent = [r for r in eligible if r.meta["session"] == last]
        if family == "M":
            return tuple(recent)
        rng = np.random.default_rng(np.random.SeedSequence([0, ordinal, cap]))
        chosen = rng.choice(len(eligible), size=len(recent), replace=False)
        return tuple(eligible[int(j)] for j in sorted(chosen))

    def finish(self, ordinal: int, records: list[Evidence], complete_through: int) -> None:
        if ordinal != self.active:
            raise PermissionError("date is not active")
        staged: dict[tuple, Evidence] = {}
        for record in records:
            m = record.meta
            if (
                m["session"] != ordinal
                or m["date"] != self.inputs[ordinal]["date"]
                or m["dataset_sha256"] != self.inputs[ordinal]["sha256"]
                or m["schema"] != self.schema
                or record.gram.shape != (self.width, self.width)
                or not m["start"] <= m["end"] <= m["available"] <= complete_through
                or m["query"] not in range(1, 21)
            ):
                raise PermissionError("unavailable, mismatched or incomplete donor")
            add_unique(staged, record)
        if [r.meta["query"] for r in staged.values()] != list(range(1, len(staged) + 1)):
            raise PermissionError("donations must be the actual contiguous paid query prefix")
        # Validate the complete publication before mutating the persistent bank.
        for key, record in staged.items():
            if key in self.records and self.records[key].digest != record.digest:
                raise ValueError("conflicting duplicate acquisition")
        for record in staged.values():
            add_unique(self.records, record)
        self.active = None
        self.next_session += 1


class EvidenceLearner:
    """One canonical prior per solve; all other terms are unique paid data increments."""

    def __init__(self, prior: np.ndarray, history: tuple[Evidence, ...], cap: int, session: int, schema: str):
        if cap not in BUDGETS:
            raise PermissionError("unregistered cap")
        self.cap, self.session, self.schema = cap, session, schema
        self.precision = np.eye(len(prior)) * 10
        self.information = 10 * prior.copy()
        self.history_ids: list[tuple] = []
        self.current_ids: list[tuple] = []
        self.history_trace = 0.0
        self.current_trace = 0.0
        seen: set[tuple] = set()
        for record in history:
            m = record.meta
            if m["session"] >= session or m["query"] > cap or m["schema"] != schema or record.identity in seen:
                raise PermissionError("noncausal, higher-cap, duplicate or incompatible history")
            if record.gram.shape != self.precision.shape:
                raise ValueError("history coordinate dimension mismatch")
            seen.add(record.identity)
            self.history_ids.append(record.identity)
            self.precision += record.gram
            self.information += record.cross
            self.history_trace += float(np.trace(record.gram))
        started = time.perf_counter_ns()
        self.coef, diagnostic = solve_spd(self.precision, self.information)
        self.initial_diagnostic = dict(**diagnostic, initialization_ms=(time.perf_counter_ns() - started) / 1e6)
        self.snapshots = [self.coef.copy()]
        self.events: list[dict] = []
        self.clock = -1

    def predict(self, x: np.ndarray, start: int) -> np.ndarray:
        if start <= self.clock:
            raise PermissionError("feedback cannot alter earlier predictions")
        return x @ self.coef

    def observe(self, record: Evidence) -> None:
        m = record.meta
        if (
            m["session"] != self.session
            or m["schema"] != self.schema
            or m["query"] != len(self.current_ids) + 1
            or m["query"] > self.cap
            or m["start"] <= self.clock
            or m["end"] > m["available"]
            or record.identity in self.history_ids
            or record.identity in self.current_ids
        ):
            raise PermissionError("unpaid prefix, schema, duplicate or feedback chronology violation")
        started = time.perf_counter_ns()
        if m["count"]:
            self.precision += record.gram
            self.information += record.cross
            self.coef, diagnostic = solve_spd(self.precision, self.information)
        else:
            diagnostic = self.events[-1] if self.events else self.initial_diagnostic
        self.current_trace += float(np.trace(record.gram))
        self.clock = m["available"]
        self.current_ids.append(record.identity)
        self.snapshots.append(self.coef.copy())
        self.events.append(
            dict(
                query=m["query"],
                available=m["available"],
                effective_after=m["available"],
                digest=record.digest,
                condition=diagnostic["condition"],
                condition_warning=diagnostic["condition_warning"],
                relative_residual=diagnostic["relative_residual"],
                jitter=diagnostic["jitter"],
                solve_update_ms=(time.perf_counter_ns() - started) / 1e6,
            )
        )
