"""Descriptors and a smoke test of the physics-informed learners on a small subset."""
import numpy as np
import pandas as pd
import pytest

from features import make_X, fidelity_flag, phase_descriptors


@pytest.fixture(scope="module")
def data():
    return pd.read_csv("data/data_filtered.csv")


def test_descriptors_finite(data):
    for kind in ("paper", "phys", "phys_nophase"):
        X = make_X(data, kind)
        assert len(X) == len(data) and np.all(np.isfinite(X.values))


def test_fidelity_flag(data):
    f = fidelity_flag(data)
    assert set(np.unique(f)) <= {0.0, 1.0}
    assert np.array_equal(f == 1, data["dtype"].values == "Calculation")
    assert np.all(fidelity_flag(data.drop(columns="dtype")) == 0)        # new alloys: experimental fidelity


def test_bcc_fraction_is_invariant_to_the_gamma_label(data):
    sw = data.copy()
    sw["ph_BCC"], sw["ph_gMo"] = data["ph_gMo"].values, data["ph_BCC"].values
    assert np.allclose(phase_descriptors(data)["f_bcc_total"], phase_descriptors(sw)["f_bcc_total"])


def test_gp_on_physics_prior_smoke(data):
    from models import PhysGPR
    d = data.sample(160, random_state=1).reset_index(drop=True)
    tr, te = d.iloc[:120].reset_index(drop=True), d.iloc[120:].reset_index(drop=True)
    k, sd = PhysGPR("phys_nophase", seed=0, fidelity=True, hetero=True).fit(tr).predict(te, return_std=True)
    assert np.all(k > 0) and np.all(np.isfinite(sd)) and np.all(sd >= 0)
    assert np.sqrt(np.mean((k - te.k.values) ** 2)) < 8.0
