"""
Final evaluation. Usage: python run_eval.py <protocol>
  P1  : paper protocol on the FILTERED dataset - 10 random 70/30 splits (seeds 0-9) -> test predictions;
        seeds 0-2 also 10-fold CV inside the 70 % training set (analogue of the paper's Fig. 5a)
  P2  : leave-alloy-out GroupKFold(10) on the FILTERED dataset, 3 repeats (shuffle seeds 0-2)
  P3  : paper protocol on RAW data (seeds 0-9): test on RAW labels AND on corrected (filtered) labels
  P4  : the paper's Fig. 8 validation points (point hold-out and whole-alloy hold-out)
Predictions are stored; ensembles/metrics are computed afterwards (analyze.py). Dev seeds (100-102) were
used for all design decisions; evaluation seeds are disjoint.
"""
import _bootstrap  # noqa: F401  (repo root as cwd, src/ on sys.path)
import os, sys, time, pickle
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
import numpy as np
import pandas as pd
import models
models.N_JOBS = 1
from models import PaperModel, PhysGBM, PhysET, PhysGPR, PB
from pinn import PINN
from evalcore import random_split, kfold_splits, grouped_splits

MODELS = {
    "OLS": lambda s: PaperModel("OLS", s), "SVR": lambda s: PaperModel("SVR", s),
    "RFR": lambda s: PaperModel("RFR", s), "MLP": lambda s: PaperModel("MLP", s),
    "XGB-raw": lambda s: PhysGBM(target="k", feats="paper", monotone=False, seed=s),
    "XGB-phys-k": lambda s: PhysGBM(target="k", monotone=False, seed=s),
    "XGB-mono": lambda s: PhysGBM(target="logrho", monotone=True, seed=s),
    "PB": lambda s: PB("phys"), "PB-np": lambda s: PB("phys_nophase"),
    "XGB-D": lambda s: PhysGBM(delta=True, seed=s, max_depth=4),
    "ET-D": lambda s: PhysET(delta=True, seed=s),
    "GPR-D": lambda s: PhysGPR("phys", seed=s),
    "PINN": lambda s: PINN("phys", seed=s),
    "PINN-noPL": lambda s: PINN("phys", seed=s, physics_loss=False, lam_res=0.0),
    "XGB-D-np": lambda s: PhysGBM(delta=True, feats="phys_nophase", seed=s, max_depth=4),
    "GPR-D-np": lambda s: PhysGPR("phys_nophase", seed=s),
    "PINN-np": lambda s: PINN("phys_nophase", seed=s),
}
PHASE_AWARE = ["OLS", "SVR", "RFR", "MLP", "XGB-raw", "XGB-phys-k", "XGB-mono", "PB", "XGB-D", "ET-D", "GPR-D",
               "PINN"]


# 'paper' feature kind for XGB-raw: patch tree_X to support it
_orig_tree_X = models.tree_X
def _tree_X(df, kind):
    if kind == "paper":
        from features import PAPER_FEATURES
        return df[PAPER_FEATURES].astype(float).copy()
    return _orig_tree_X(df, kind)
models.tree_X = _tree_X


def fit_predict(name, seed, dtr, dte_list):
    t = time.time()
    m = MODELS[name](seed).fit(dtr.reset_index(drop=True))
    out = [m.predict(d.reset_index(drop=True)) for d in dte_list]
    return out, time.time() - t


def save(obj, path):
    with open(path + ".tmp", "wb") as f:
        pickle.dump(obj, f)
    os.replace(path + ".tmp", path)


def run_P1():
    d = pd.read_csv("data/data_filtered.csv")
    path = "results/preds_P1.pkl"
    res = pickle.load(open(path, "rb")) if os.path.exists(path) else {}
    for s in range(10):
        tr, te = random_split(d, s)
        dtr, dte = d.iloc[tr].reset_index(drop=True), d.iloc[te].reset_index(drop=True)
        for name in MODELS:
            key = ("test", s, name)
            if key in res: continue
            (p,), dt = fit_predict(name, s, dtr, [dte])
            res[key] = dict(idx=te, pred=p, sec=dt)
            if s < 1:   # 10-fold CV inside the training set (seed 0, as in the paper)
                oof = np.full(len(dtr), np.nan)
                for itr, ite in kfold_splits(len(dtr), 10, s):
                    (pp,), _ = fit_predict(name, s, dtr.iloc[itr], [dtr.iloc[ite]])
                    oof[ite] = pp
                res[("cv", s, name)] = dict(idx=tr, pred=oof)
            save(res, path)
            print(f"P1 seed {s} {name:10s} {dt:6.1f}s", flush=True)


def run_P2():
    d = pd.read_csv("data/data_filtered.csv")
    path = "results/preds_P2.pkl"
    res = pickle.load(open(path, "rb")) if os.path.exists(path) else {}
    for r in range(3):
        splits = grouped_splits(d, 10, r)
        for name in MODELS:
            key = ("grp", r, name)
            if key in res: continue
            t = time.time()
            oof = np.full(len(d), np.nan)
            for tr, te in splits:
                (p,), _ = fit_predict(name, r, d.iloc[tr], [d.iloc[te]])
                oof[te] = p
            res[key] = dict(pred=oof, sec=time.time() - t)
            save(res, path)
            print(f"P2 rep {r} {name:10s} {time.time()-t:6.1f}s", flush=True)


def run_P3():
    raw = pd.read_csv("data/data_raw.csv")
    cur = pd.read_csv("data/data_filtered.csv").set_index("row_id")
    path = "results/preds_P3.pkl"
    res = pickle.load(open(path, "rb")) if os.path.exists(path) else {}
    for s in range(10):
        tr, te = random_split(raw, s)
        dtr, dte = raw.iloc[tr].reset_index(drop=True), raw.iloc[te].reset_index(drop=True)
        keep = dte.row_id.isin(cur.index).values
        dte_true = cur.loc[dte.row_id[keep]].reset_index()      # corrected inputs + labels
        for name in PHASE_AWARE:
            key = ("raw", s, name)
            if key in res: continue
            (p_raw, p_true), dt = fit_predict(name, s, dtr, [dte, dte_true])
            res[key] = dict(idx=te, pred=p_raw, row_true=dte_true.row_id.values, pred_true=p_true, sec=dt)
            save(res, path)
            print(f"P3 seed {s} {name:10s} {dt:6.1f}s", flush=True)


# the paper's Fig. 8 points: (alloy, T, k_exp, k_pred_paper)
FIG8 = [("U-22Mo", dict(Mo=21.6), 1273.0, 37.7, 38.05), ("U-10Pu", dict(Pu=9.78), 973.0, 39.7, 42.3),
        ("U-12Zr", dict(Zr=12.0), 1073.0, 41.0, 40.8), ("U-12Zr", dict(Zr=12.0), 1173.0, 44.0, 43.7),
        ("U-4Zr", dict(Zr=4.0), 1073.0, 44.5, 43.5)]


def fig8_rows(d):
    rows = []
    for name, comp, T, kexp, kpap in FIG8:
        m = np.ones(len(d), bool)
        for e in ["Mo", "Nb", "Zr", "Pu"]:
            m &= np.abs(d[e].values - comp.get(e, 0.0)) <= 0.5
        m &= np.abs(d["T"].values - T) <= 1.0
        rows.append(np.where(m)[0])
    return rows


def run_P4():
    d = pd.read_csv("data/data_filtered.csv")
    path = "results/preds_P4.pkl"
    res = pickle.load(open(path, "rb")) if os.path.exists(path) else {}
    rows = fig8_rows(d)
    test_idx = np.unique(np.concatenate(rows))
    groups = d.group.values[test_idx]
    for mode in ["point", "alloy"]:
        if mode == "point":
            train = np.setdiff1d(np.arange(len(d)), test_idx)
        else:
            train = np.where(~np.isin(d.group.values, groups))[0]
        for name in MODELS:
            key = (mode, name)
            if key in res: continue
            ps = []
            for s in range(3):
                (p,), dt = fit_predict(name, s, d.iloc[train], [d.iloc[test_idx]])
                ps.append(p)
            res[key] = dict(idx=test_idx, pred=np.mean(ps, 0), n_train=len(train))
            save(res, path)
            print(f"P4 {mode} {name:10s} n_train={len(train)}", flush=True)


if __name__ == "__main__":
    {"P1": run_P1, "P2": run_P2, "P3": run_P3, "P4": run_P4}[sys.argv[1]]()
