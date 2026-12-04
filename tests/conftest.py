import numpy as np
import pytest

from neuroshift.data.synthetic import SyntheticSpec, drifting_sessions
from neuroshift.decoders.linear import fit_ensemble, fit_linear, train_mask
from neuroshift.preprocessing.causal import FeatureConfig


@pytest.fixture(scope="session")
def syn():
    spec = SyntheticSpec(n_channels=24, n_bins=2400)
    sessions = drifting_sessions(5, seed=3, spec=spec, drift_per_session=0.3)
    cfg = FeatureConfig(n_lags=3)
    train, test = sessions[:3], sessions[3:]
    dec = fit_linear(train, cfg, alpha=5.0)
    members = fit_ensemble(train, cfg, alpha=5.0)
    out_var = np.concatenate([s.labels.kinematics[train_mask(s)] for s in train]).var(axis=0)
    return {"train": train, "test": test, "dec": dec, "members": members, "out_var": out_var, "cfg": cfg}
