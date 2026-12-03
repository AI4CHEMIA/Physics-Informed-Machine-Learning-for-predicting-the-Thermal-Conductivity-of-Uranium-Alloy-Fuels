"""Difference-based (model-free) noise estimators of src/noise.py on synthetic temperature series."""
import numpy as np
import pandas as pd
import pytest

from features import ELEM, PH
from noise import pseudo_residuals, sigma, fidelity_noise, ROUNDING_SIGMA_INT, CHI2_1_MEDIAN


def series(noise_sd, n_series=12, n_pts=25, seed=0, dtype="Calculation", phase_change_at=None):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_series):
        T = np.sort(rng.uniform(300, 1300, n_pts))
        k = 20 + 0.02 * T + 5e-6 * T ** 2 + rng.normal(0, noise_sd, n_pts)
        for t, kk in zip(T, k):
            row = {e: 0.0 for e in ELEM} | {p: 0.0 for p in PH}
            row.update(ref=f"source {s}", T=t, k=kk, dtype=dtype, U=100.0 - s, Mo=float(s))
            row["ph_aU" if (phase_change_at and t < phase_change_at) else "ph_BCC"] = 1.0
            rows.append(row)
    return pd.DataFrame(rows)


def test_quadratic_signal_is_annihilated():
    d = series(0.0)
    for order in (3, 5):
        r = pseudo_residuals(d, d.k.values, order)
        tol = 1e-8 if order == 5 else 0.1       # cubic Lagrange is exact for a quadratic; linear has a curvature bias
        assert len(r) > 0 and np.max(np.abs(r.r)) < tol


@pytest.mark.parametrize("sd", [0.1, 0.5])
def test_five_point_estimator_recovers_the_noise(sd):
    d = series(sd, n_series=20, n_pts=30)
    r = pseudo_residuals(d, d.k.values, 5)
    assert sigma(r.r) == pytest.approx(sd, rel=0.12)
    assert sigma(r.r, robust=True) == pytest.approx(sd, rel=0.20)


def test_windows_across_a_phase_change_are_skipped():
    clean = pseudo_residuals(series(0.0), series(0.0).k.values, 5)
    d = series(0.0, phase_change_at=800.0)
    r = pseudo_residuals(d, d.k.values, 5)
    assert 0 < len(r) < len(clean)


def test_fidelity_noise_has_the_rounding_floor():
    d = series(0.0)
    d["k"] = np.round(d.k)                     # integer-valued records, as for the calculated series
    noise = fidelity_noise(d)
    assert noise["calc_abs"] >= ROUNDING_SIGMA_INT


def test_constants():
    assert ROUNDING_SIGMA_INT == pytest.approx(1 / np.sqrt(12))
    rng = np.random.default_rng(1)
    assert np.median(rng.normal(size=200000) ** 2) == pytest.approx(CHI2_1_MEDIAN, rel=0.02)
