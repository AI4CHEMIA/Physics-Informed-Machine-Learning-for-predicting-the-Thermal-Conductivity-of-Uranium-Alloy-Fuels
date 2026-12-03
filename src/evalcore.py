"""Shared evaluation utilities."""
import time
import numpy as np
from scipy import stats
import pandas as pd
from sklearn.model_selection import train_test_split, KFold, GroupKFold


def metrics(y, p, mask=None):
    y, p = np.asarray(y, float), np.asarray(p, float)
    if mask is not None:
        y, p = y[mask], p[mask]
    e = p - y
    ss_res, ss_tot = np.sum(e ** 2), np.sum((y - y.mean()) ** 2)
    return dict(RMSE=float(np.sqrt(np.mean(e ** 2))), MAE=float(np.mean(np.abs(e))),
                R2=float(1 - ss_res / ss_tot), MAPE=float(100 * np.mean(np.abs(e) / y)),
                MedAE=float(np.median(np.abs(e))), MaxAE=float(np.max(np.abs(e))), n=int(len(y)))


def random_split(df, seed, test_size=0.3):
    idx = np.arange(len(df))
    return train_test_split(idx, test_size=test_size, random_state=seed)


def oof_predict(factory, df, splits, seed=0):
    """Out-of-fold predictions for a list of (train_idx, test_idx)."""
    oof = np.full(len(df), np.nan)
    for tr, te in splits:
        m = factory(seed).fit(df.iloc[tr].reset_index(drop=True))
        oof[te] = m.predict(df.iloc[te].reset_index(drop=True))
    return oof


def grouped_splits(df, n_splits=10, seed=0):
    gkf = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(gkf.split(df, groups=df["group"].values))


def kfold_splits(n, n_splits=10, seed=0):
    return list(KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.arange(n)))


def nb_ttest(a, b, n_tr, n_te):
    """Nadeau & Bengio (2003) corrected resampled t-test, two-sided. a, b: per-split scores of two models."""
    d = np.asarray(a) - np.asarray(b)
    J = len(d)
    v = np.var(d, ddof=1)
    if v == 0:
        return np.nan
    t = d.mean() / np.sqrt((1 / J + n_te / n_tr) * v)
    return float(2 * stats.t.sf(abs(t), J - 1))


SYSTEM_ORDER = ["U–Zr", "U–Mo", "U–Nb", "U–Pu", "U", "U-free"]


def alloy_system(df, tol=0.5):
    """Alloy system of each record, as labeled by the audit (elements above 0.5 at.%): binary U–X, unalloyed U,
    or U-free (Mo, Nb, Zr and their alloys)."""
    sol = ["Mo", "Nb", "Zr", "Pu"]
    if "system" in df.columns:
        lab = df["system"].astype(str).values
    else:
        lab = np.array(["-".join(e for e in ["U"] + sol if r[e] > tol) for _, r in df[["U"] + sol].iterrows()])
    out = []
    for s in lab:
        if not s.startswith("U"):
            out.append("U-free")
        else:
            out.append(s.replace("-", "–"))
    return np.array(out)
