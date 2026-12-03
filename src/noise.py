"""
Model-free estimators of label noise along temperature series (used by floor.py and by the plug-in
noise variant of the Gaussian process).

A 'series' is one source (reference) reporting one alloy composition; inside a series, k(T) is smooth
except at phase transformations. Difference-based estimators remove the smooth trend with local
interpolation from neighboring temperatures and use the pseudo-residuals as noise samples:
  3-point: Gasser, Sroka & Jennen-Steinmetz (1986), linear interpolation from both neighbors;
  5-point: cubic Lagrange interpolation from two neighbors on each side (removes curvature to 3rd order).
With normalization c = 1/sqrt(1 + sum w^2) the pseudo-residual has variance sigma^2 under local smoothness.
Windows whose phase signature changes are skipped (a transformation is not noise).
"""
import numpy as np
import pandas as pd

ELEM = ["U", "Mo", "Nb", "Zr", "Pu"]
PH = ["ph_BCC", "ph_aU", "ph_beta", "ph_delta", "ph_gMo", "ph_gp", "ph_aZr", "ph_sPu"]
CHI2_1_MEDIAN = 0.454936          # median of a chi-square variable with one degree of freedom
ROUNDING_SIGMA_INT = 1.0 / np.sqrt(12.0)   # sd of the rounding error of integer-valued records


def series_id(df):
    return df["ref"].astype(str).str[:40] + "|" + df[ELEM].round(2).astype(str).agg("-".join, axis=1)


def phase_signature(df):
    return (df[PH] > 0.02).astype(int).astype(str).agg("".join, axis=1)


def fidelity(df):
    return np.where(df["dtype"].values == "Calculation", "calc", "exp")


def pseudo_residuals(df, y, order=5):
    """Normalized pseudo-residuals for every interior point of every series.
    df: frame with ref, ELEM, PH, T, dtype; y: array of the quantity (k or ln k) aligned with df."""
    d = pd.DataFrame({"series": series_id(df).values, "ph": phase_signature(df).values, "fid": fidelity(df),
                      "T": df["T"].values.astype(float), "y": np.asarray(y, float), "idx": np.arange(len(df))})
    h = 1 if order == 3 else 2
    out = []
    for s, g in d.groupby("series", sort=False):
        g = g.sort_values("T")
        g = g.loc[~g["T"].duplicated()]
        T, yy, ph = g["T"].values, g["y"].values, g["ph"].values
        for i in range(h, len(g) - h):
            win = list(range(i - h, i + h + 1))
            if len(set(ph[win])) > 1:
                continue
            nb = [j for j in win if j != i]
            if order == 3:
                a = (T[i + 1] - T[i]) / (T[i + 1] - T[i - 1])
                w = np.array([a, 1.0 - a])
            else:
                w = np.array([np.prod([(T[i] - T[m]) / (T[j] - T[m]) for m in nb if m != j]) for j in nb])
            e = w @ yy[nb] - yy[i]
            out.append((s, g["idx"].values[i], g["fid"].values[i], T[i], e / np.sqrt(1.0 + np.sum(w ** 2))))
    return pd.DataFrame(out, columns=["series", "idx", "fid", "T", "r"])


def sigma(r, robust=False):
    r = np.asarray(r, float)
    if len(r) == 0:
        return np.nan
    return float(np.sqrt(np.median(r ** 2) / CHI2_1_MEDIAN)) if robust else float(np.sqrt(np.mean(r ** 2)))


def fidelity_noise(df, order=5, min_windows=20):
    """Plug-in noise levels estimated from the TRAINING records only:
       experiments: relative noise (sd of ln k); calculations: absolute noise (W/m/K), never below the
       rounding error of integer-valued records. Falls back to the 3-point estimator if too few windows."""
    out = {}
    for key, ycol, fid in (("exp_rel", "lnk", "exp"), ("calc_abs", "k", "calc")):
        y = np.log(df["k"].values) if ycol == "lnk" else df["k"].values
        val = np.nan
        for o in (order, 3):
            r = pseudo_residuals(df, y, o)
            r = r[r.fid == fid]
            if len(r) >= min_windows:
                val = sigma(r.r)
                break
        out[key] = val
    if not np.isfinite(out["exp_rel"]):
        out["exp_rel"] = 0.01
    out["calc_abs"] = max(out["calc_abs"] if np.isfinite(out["calc_abs"]) else 0.5, ROUNDING_SIGMA_INT)
    return out


def plugin_log_variance(df, noise):
    """Per-record noise variance in ln k implied by fidelity_noise()."""
    k = df["k"].values.astype(float)
    calc = df["dtype"].values == "Calculation"
    return np.where(calc, (noise["calc_abs"] / k) ** 2, noise["exp_rel"] ** 2)
