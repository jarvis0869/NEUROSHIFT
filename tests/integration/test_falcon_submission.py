"""The bin-by-bin FALCON submission decoder must equal NeuroShift's offline replay of U."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2] / "submission/falcon"))
from neuroshift_decoder import NeuroShiftH1Decoder  # noqa: E402

from neuroshift.decoders.linear import fit_linear  # noqa: E402
from neuroshift.policy.phase2 import RunningNorm, replay_policy  # noqa: E402
from neuroshift.preprocessing.causal import FeatureConfig  # noqa: E402


def test_streaming_submission_equals_offline_U(tmp_path, syn):
    cfg = FeatureConfig(n_lags=4, lag_stride=8)
    dec = fit_linear(syn["train"], cfg, 5.0)
    np.savez(tmp_path / "d.npz", w=dec.w, b=dec.b, mean=dec.norm.mean, std=dec.norm.std)
    sub = NeuroShiftH1Decoder(None, str(tmp_path / "d.npz"), batch_size=1)
    x = syn["test"][0].stream.spikes[:1500]
    online = np.array([sub.predict(x[t][None, :])[0] for t in range(len(x))])
    offline = replay_policy(syn["test"][0].stream.__class__("s", x), dec, RunningNorm()).predictions
    np.testing.assert_allclose(online, offline, atol=1e-8)
