"""Causal running-statistics normalisation adapter.

Proposes new per-channel mean and std from recently observed smoothed rates. The decoder
weights are unchanged; only the input normalisation moves. This is the regression analogue of
re-estimating normalisation statistics at test time (as Tent does for batch-norm statistics),
and of tracking neural statistics during use (Jarosiewicz et al. 2015).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from neuroshift.preprocessing.causal import NormParams


@dataclass(frozen=True)
class RunningNormConfig:
    lookback_bins: int = 1500  # 30 s of 20 ms bins
    blend: float = 0.5  # fraction of the move toward the window statistics
    min_std: float = 1e-3


class RunningNormAdapter:
    def __init__(self, cfg: RunningNormConfig):
        self.cfg = cfg
        self._buf: deque[np.ndarray] = deque()
        self._n = 0

    def observe(self, s_window: np.ndarray) -> None:
        self._buf.append(s_window)
        self._n += s_window.shape[0]
        while self._buf and self._n - self._buf[0].shape[0] >= self.cfg.lookback_bins:
            self._n -= self._buf.popleft().shape[0]

    @property
    def n_observed(self) -> int:
        return self._n

    def propose(self, current: NormParams) -> NormParams:
        if not self._buf:
            return current.copy()
        x = np.concatenate(self._buf)
        target = NormParams(x.mean(axis=0), np.maximum(x.std(axis=0), self.cfg.min_std))
        a = self.cfg.blend
        return NormParams(
            (1 - a) * current.mean + a * target.mean,
            np.maximum((1 - a) * current.std + a * target.std, self.cfg.min_std),
        )

    def reset(self) -> None:
        self._buf.clear()
        self._n = 0
