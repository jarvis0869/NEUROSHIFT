"""NeuroShift decoder for FALCON H1 blind evaluation (EvalAI). PREPARED, NOT SUBMITTED.

Implements falcon_challenge.interface.BCIDecoder: a causal ridge decoder (4 lags, stride 8 bins,
240 ms exponential filter) with ungated running normalisation (U), bin by bin. Equivalence with
NeuroShift's offline replay is tested in tests/integration/test_falcon_submission.py.
Submission to EvalAI is an external action and requires the author's explicit approval.
"""

from __future__ import annotations

from collections import deque

import numpy as np

try:  # the evaluator image provides falcon_challenge; tests run without it
    from falcon_challenge.interface import BCIDecoder
except ImportError:  # pragma: no cover - exercised only outside the evaluator image

    class BCIDecoder:  # type: ignore[no-redef]
        def __init__(self, task_config=None, batch_size: int = 1):
            self._task_config = task_config
            self.batch_size = batch_size


def _kernel(tau_ms: float = 240.0, bin_ms: float = 20.0) -> np.ndarray:
    t = np.arange(0, tau_ms, bin_ms)
    k = np.exp(-t / tau_ms)
    return k / k.sum()


class _Stream:
    """State of one batch element: filter buffer, lag buffer, U normalisation."""

    def __init__(self, n_ch: int, mean: np.ndarray, std: np.ndarray, n_lags: int, stride: int, kernel: np.ndarray):
        self.raw = np.zeros((len(kernel), n_ch))
        self.sm = np.zeros(((n_lags - 1) * stride + 1, n_ch))
        self.seen = 0
        self.mean, self.std = mean.copy(), std.copy()
        self.hist: deque[np.ndarray] = deque()
        self.n_hist = 0
        self.win: list[np.ndarray] = []


class NeuroShiftH1Decoder(BCIDecoder):
    def __init__(
        self,
        task_config=None,
        model_path: str = "data/decoder.npz",
        batch_size: int = 1,
        n_lags: int = 4,
        stride: int = 8,
        window: int = 50,
        lookback: int = 1500,
        min_obs: int = 500,
        blend: float = 0.5,
    ):
        super().__init__(task_config, batch_size)
        z = np.load(model_path)
        self.w, self.b, self.mean0, self.std0 = z["w"], z["b"], z["mean"], z["std"]
        self.n_lags, self.stride, self.window, self.lookback, self.min_obs, self.blend = (
            n_lags,
            stride,
            window,
            lookback,
            min_obs,
            blend,
        )
        self.kernel = _kernel()
        self.batch_size = batch_size
        self.reset([""] * batch_size)

    def _new(self) -> _Stream:
        return _Stream(len(self.mean0), self.mean0, self.std0, self.n_lags, self.stride, self.kernel)

    def reset(self, dataset_tags=None):
        n = len(dataset_tags) if dataset_tags else self.batch_size
        self.streams = [self._new() for _ in range(n)]

    def _step(self, st: _Stream, x: np.ndarray) -> np.ndarray:
        st.seen += 1
        st.raw = np.roll(st.raw, 1, axis=0)
        st.raw[0] = x
        s = self.kernel @ st.raw
        st.sm = np.roll(st.sm, 1, axis=0)
        st.sm[0] = s
        zz = (st.sm - st.mean) / st.std
        zz[st.seen :] = 0.0
        y = zz[:: self.stride].reshape(-1) @ self.w + self.b
        # U: at the end of each window, update normalisation from the last `lookback` bins
        st.win.append(s)
        if len(st.win) == self.window:
            blk = np.array(st.win)
            st.win = []
            st.hist.append(blk)
            st.n_hist += len(blk)
            while st.hist and st.n_hist - len(st.hist[0]) >= self.lookback:
                st.n_hist -= len(st.hist.popleft())
            if st.n_hist >= self.min_obs:
                h = np.concatenate(st.hist)
                a = self.blend
                st.mean = (1 - a) * st.mean + a * h.mean(0)
                st.std = np.maximum((1 - a) * st.std + a * h.std(0), 1e-3)
        return y

    def predict(self, neural_observations: np.ndarray) -> np.ndarray:
        obs = np.atleast_2d(neural_observations)
        return np.stack([self._step(st, o) for st, o in zip(self.streams, obs, strict=False)])

    def observe(self, neural_observations: np.ndarray):
        self.predict(neural_observations)

    def on_done(self, dones: np.ndarray):
        return None
