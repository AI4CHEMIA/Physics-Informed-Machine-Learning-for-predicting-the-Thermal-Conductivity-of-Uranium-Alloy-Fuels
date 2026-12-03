"""
Control experiments that isolate the contribution of the physics prior. The final models are not changed.

  GP-noprior     the Gaussian process of the paper (same inputs, Matern-5/2 ARD kernel) with a constant mean,
                 i.e. without the physics prior
  GP-F-noprior   as above, with the data-fidelity flag and the plug-in noise model (the counterpart of GP-FH)
  XGB-raw-F      gradient boosting on the 14 inputs of Lu et al. (2023) plus the data-fidelity flag (no physics)

The no-prior GPs get two optimizer restarts and a wider amplitude range than GP-FH, so that any bias favors the
baseline. Splits are those of the main evaluation: P1, ten random 70/30 splits (seeds 0-9); P2, GroupKFold(10)
over the alloy groups, three repeats (seeds 0-2).

Usage:  python scripts/ablation.py P1|P2      writes results/preds_ablation_{P}.pkl (resumes)
        python scripts/ablation.py table      writes results/table_ablation.csv
"""
import _bootstrap  # noqa: F401  (repo root as cwd, src/ on sys.path)
import os, sys, time, pickle
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

import models
from models import PhysGPR, PhysGBM
from noise import fidelity_noise, plugin_log_variance, fidelity
from evalcore import random_split, grouped_splits

models.N_JOBS = 1
_orig_tree_X = models.tree_X


def _tree_X(df, kind):                       # the raw inputs of Lu et al. (as in run_eval.py)
    if kind == "paper":
        from features import PAPER_FEATURES
        return df[PAPER_FEATURES].astype(float).copy()
    return _orig_tree_X(df, kind)


models.tree_X = _tree_X


class NoPriorGPR(PhysGPR):
    """PhysGPR with a constant mean (training mean of ln k) instead of the physics prior."""
    def fit(self, df):
        y = np.log(df.k.values)
        self.mu0 = float(y.mean())
        X = self._X(df)
        self.sc = StandardScaler().fit(X)
        Xs = self.sc.transform(X)
        alpha = 1e-10
        if self.hetero:
            self.noise_ = fidelity_noise(df)
            alpha = plugin_log_variance(df, self.noise_)
        kern = C(0.1, (1e-5, 10.0)) * Matern(length_scale=np.ones(Xs.shape[1]) * 2.0, length_scale_bounds=(0.05, 200.0),
                                             nu=self.nu) + WhiteKernel(1e-3, (1e-7 if self.hetero else 1e-6, 1e-1))
        self.m = GaussianProcessRegressor(kern, alpha=alpha, normalize_y=False, n_restarts_optimizer=self.restarts,
                                          random_state=self.seed).fit(Xs, y - self.mu0)
        return self

    def predict(self, df, return_std=False):
        mu, sd = self.m.predict(self.sc.transform(self._X(df)), return_std=True)
        k = np.exp(self.mu0 + mu)
        return (k, sd) if return_std else k


MODELS = {
    "GP-noprior": lambda s: NoPriorGPR("phys_nophase", seed=s, restarts=2),
    "GP-F-noprior": lambda s: NoPriorGPR("phys_nophase", seed=s, restarts=2, fidelity=True, hetero=True),
    "XGB-raw-F": lambda s: PhysGBM(target="k", feats="paper", monotone=False, seed=s, fidelity=True),
}


def run(protocol):
    d = pd.read_csv("data/data_filtered.csv")
    path = f"results/preds_ablation_{protocol}.pkl"
    res = pickle.load(open(path, "rb")) if os.path.exists(path) else {}
    jobs = [(s, None) for s in range(10)] if protocol == "P1" else [(r, f) for r in range(3) for f in range(10)]
    for s, f in jobs:
        tr, te = random_split(d, s) if protocol == "P1" else grouped_splits(d, 10, s)[f]
        dtr, dte = d.iloc[tr].reset_index(drop=True), d.iloc[te].reset_index(drop=True)
        for name, make in MODELS.items():
            key = (name, s, f)
            if key in res:
                continue
            t0 = time.time()
            res[key] = dict(idx=np.asarray(te), pred=make(s).fit(dtr).predict(dte))
            with open(path + ".tmp", "wb") as fh:
                pickle.dump(res, fh)
            os.replace(path + ".tmp", path)
            print(f"{protocol} {name:13s} {s} {f}  {time.time() - t0:5.1f} s", flush=True)


def table():
    d = pd.read_csv("data/data_filtered.csv")
    y, fid, isU = d.k.values, fidelity(d), d.U.values >= 50
    rows = []
    P1 = pickle.load(open("results/preds_ablation_P1.pkl", "rb"))
    P2 = pickle.load(open("results/preds_ablation_P2.pkl", "rb"))
    for name in MODELS:
        e1 = [(v["pred"] - y[v["idx"]], v["idx"]) for (n, s, f), v in sorted(P1.items(), key=lambda t: t[0][1]) if n == name]
        r1 = [np.sqrt(np.mean(e ** 2)) for e, _ in e1]
        r1e = [np.sqrt(np.mean(e[fid[i] == "exp"] ** 2)) for e, i in e1]
        m1 = [100 * np.mean(np.abs(e) / y[i]) for e, i in e1]
        r2, r2u, m2 = [], [], []
        for rep in range(3):
            oof = np.full(len(d), np.nan)
            for (n, s, f), v in P2.items():
                if n == name and s == rep:
                    oof[v["idx"]] = v["pred"]
            if np.isnan(oof).any():
                continue
            r2.append(np.sqrt(np.mean((oof - y) ** 2))); r2u.append(np.sqrt(np.mean((oof - y)[isU] ** 2)))
            m2.append(100 * np.mean(np.abs(oof - y) / y))
        rows.append(dict(model=name, P1_RMSE=np.mean(r1), P1_RMSE_sd=np.std(r1, ddof=1), P1_RMSE_exp=np.mean(r1e),
                         P1_MAPE=np.mean(m1), P2_RMSE=np.mean(r2) if r2 else np.nan,
                         P2_U_RMSE=np.mean(r2u) if r2u else np.nan, P2_MAPE=np.mean(m2) if m2 else np.nan,
                         n_P1=len(r1), n_P2=len(r2)))
    t = pd.DataFrame(rows)
    t.to_csv("results/table_ablation.csv", index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    table() if sys.argv[1] == "table" else run(sys.argv[1])
