"""Explicit adaptation policy.

The gate decides, from label-free evidence only, whether a proposed update is applied. Hard
rules run first and cannot be outvoted by a good score (same design as TracePilot's hard
constraints before ranking). Every decision carries its reasons.

Actions:
  OBSERVE   not enough data seen yet
  CONTINUE  no trigger: keep the current decoder, no update considered
  ACCEPT    apply the candidate (a checkpoint of the current state is kept)
  REJECT    discard the candidate
  ROLLBACK  restore the checkpoint taken before the last accepted update
  FROZEN    adaptation disabled after repeated rollbacks
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from neuroshift.preprocessing.causal import NormParams


@dataclass(frozen=True)
class GateConfig:
    min_observation_bins: int = 500
    max_updates: int = 1000  # per session
    max_mean_shift_sd: float = 1.0  # per channel, in units of the reference std
    std_ratio_bounds: tuple[float, float] = (0.67, 1.5)
    shift_trigger: float = 0.0  # adapt only if shift score exceeds this (dev quantile)
    disagreement_trigger: float = 0.0  # ... or disagreement exceeds this
    accept_margin: float = 0.02  # candidate disagreement must be lower by this fraction
    rollback_margin: float = 0.10  # roll back if disagreement after update is higher by this fraction
    max_rollbacks: int = 3
    # Ablation switches. Defaults are the full system.
    use_trigger: bool = True
    use_acceptance_test: bool = True
    use_bounds: bool = True
    use_rollback: bool = True


@dataclass
class Decision:
    action: str
    reasons: list[str] = field(default_factory=list)


def ungated_config() -> GateConfig:
    """Accept every proposal once observation is sufficient (baseline E)."""
    return GateConfig(use_trigger=False, use_acceptance_test=False, use_bounds=False, use_rollback=False)


class Gate:
    def __init__(self, cfg: GateConfig, reference: NormParams):
        self.cfg = cfg
        self.ref = reference
        self.n_accepted = 0
        self.n_rollbacks = 0
        self.frozen = False

    def project(self, current: NormParams, cand: NormParams) -> tuple[NormParams, int]:
        """Clip a candidate into the trust region around the current state.

        Returns the bounded candidate and the number of clipped values. A bounded update is a
        smaller step in the same direction, not a rejection.
        """
        if not self.cfg.use_bounds:
            return cand, 0
        cap = self.cfg.max_mean_shift_sd * self.ref.std
        mean = np.clip(cand.mean, current.mean - cap, current.mean + cap)
        lo, hi = self.cfg.std_ratio_bounds
        std = np.clip(cand.std, current.std * lo, current.std * hi)
        n_clipped = int(np.sum(mean != cand.mean) + np.sum(std != cand.std))
        return NormParams(mean, std), n_clipped

    def decide(
        self,
        n_observed: int,
        shift: float,
        dis_current: float,
        dis_candidate: float,
    ) -> Decision:
        c = self.cfg
        if self.frozen:
            return Decision("FROZEN", ["adaptation frozen after repeated rollbacks"])
        if n_observed < c.min_observation_bins:
            return Decision("OBSERVE", [f"{n_observed} < {c.min_observation_bins} bins observed"])
        if self.n_accepted >= c.max_updates:
            return Decision("REJECT", ["update budget exhausted"])
        if c.use_trigger and shift <= c.shift_trigger and dis_current <= c.disagreement_trigger:
            return Decision("CONTINUE", [f"shift {shift:.3f} and disagreement {dis_current:.4f} below triggers"])
        if c.use_acceptance_test and dis_candidate > dis_current * (1 - c.accept_margin):
            return Decision(
                "REJECT", [f"candidate disagreement {dis_candidate:.4f} not below {dis_current:.4f} by margin"]
            )
        self.n_accepted += 1
        return Decision("ACCEPT", [f"disagreement {dis_current:.4f} -> {dis_candidate:.4f}"])

    def check_rollback(self, dis_after: float, dis_checkpoint: float) -> Decision | None:
        """After an accepted update: compare it with the checkpoint on the same new window."""
        if not self.cfg.use_rollback:
            return None
        if dis_after > dis_checkpoint * (1 + self.cfg.rollback_margin):
            self.n_rollbacks += 1
            if self.n_rollbacks >= self.cfg.max_rollbacks:
                self.frozen = True
            return Decision("ROLLBACK", [f"disagreement {dis_after:.4f} > checkpoint {dis_checkpoint:.4f}"])
        return None
