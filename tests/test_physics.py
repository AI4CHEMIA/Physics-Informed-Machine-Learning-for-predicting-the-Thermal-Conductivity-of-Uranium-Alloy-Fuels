"""Physical constraints of the gray-box prior (src/physics.py, Eqs. 1-4 of the manuscript)."""
import numpy as np
import pandas as pd
import pytest

from features import L0, PAIRS
from physics import PhysicsBaseline


@pytest.fixture(scope="module")
def fitted():
    d = pd.read_csv("data/data_filtered.csv").sample(300, random_state=0).reset_index(drop=True)
    return d, PhysicsBaseline(use_phases=False).fit(d, d.k.values)


def test_lorenz_number():
    assert L0 == pytest.approx(2.443e-8, rel=1e-12)


def test_wiedemann_franz_and_phonon_parts_add_up(fitted):
    d, pb = fitted
    p = pb.decompose(d)
    assert np.allclose(p["k"], p["k_e"] + p["k_ph"])
    assert np.allclose(p["k_e"], L0 * d["T"].values / (p["rho"] * 1e-8))


def test_resistivity_positive_and_saturated(fitted):
    d, pb = fitted
    rho = pb.decompose(d)["rho"]
    assert np.all(rho > 0) and np.all(rho < pb.params()["rho_sat"])


def test_redlich_kister_bounds(fitted):
    _, pb = fitted
    par = pb.params()
    W = np.array([par[f"W_{a}{b}"] for a, b in PAIRS])
    s = np.array([par[f"s_{a}{b}"] for a, b in PAIRS])
    assert np.all(W >= 0) and np.all(np.abs(s) <= 1)


def test_prediction_accuracy_is_physical(fitted):
    d, pb = fitted
    k = pb.predict(d)
    assert np.all(np.isfinite(k)) and np.all(k > 0)
    assert np.sqrt(np.mean((k - d.k.values) ** 2)) < 6.0      # the prior alone: ~3-4 W/m/K (Table 3)
