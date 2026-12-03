"""
Second optimization round, motivated by the model-free noise analysis (floor.py):
  * multi-fidelity inputs (-F): the data-type flag removes the experiment-vs-calculation conflicts, which are
    the only conflicts between records with identical inputs;
  * plug-in heteroscedastic noise for the GP (-H), estimated on the training records only;
  * Matern-3/2 kernel (-FH32);
  * nested stacking (STK): non-negative weights (summing to one) on log-predictions of
    {PB-np, XGB-D-np-F, GPR-D-np-FH, PINN-np-F}, learned from inner cross-validation inside each outer
    training set (random K-fold for P1, GroupKFold over alloys for P2), so that no outer test record is used.
All variants were fixed before evaluation and all are reported.
Usage: python optimize.py P1|P2
"""
import _bootstrap  # noqa: F401  (repo root as cwd, src/ on sys.path)
import os, sys, time, pickle
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import KFold, GroupKFold
import models
models.N_JOBS = 1
from models import PhysGBM, PhysGPR, PB
from pinn import PINN
from evalcore import random_split, grouped_splits

NEW = {
    "PB-np": lambda s: PB("phys_nophase"),
    "XGB-D-np-F": lambda s: PhysGBM(delta=True, feats="phys_nophase", seed=s, max_depth=4, fidelity=True),
    "GPR-D-np-F": lambda s: PhysGPR("phys_nophase", seed=s, fidelity=True),
    "GPR-D-np-H": lambda s: PhysGPR("phys_nophase", seed=s, hetero=True),
    "GPR-D-np-FH": lambda s: PhysGPR("phys_nophase", seed=s, fidelity=True, hetero=True),
    "GPR-D-np-FH32": lambda s: PhysGPR("phys_nophase", seed=s, fidelity=True, hetero=True, nu=1.5),
    "PINN-np-F": lambda s: PINN("phys_nophase", seed=s, fidelity=True),
}
STACK = ["PB-np", "XGB-D-np-F", "GPR-D-np-FH", "PINN-np-F"]
N_INNER = {"P1": 5, "P2": 4}


def stack_weights(L, y):
    """w >= 0, sum w = 1 minimizing the squared error of exp(L @ w) (L: n x m log-predictions)."""
    m = L.shape[1]
    f = lambda w: np.mean((np.exp(L @ w) - y) ** 2)
    g = lambda w: (2 * (np.exp(L @ w) - y) * np.exp(L @ w)) @ L / len(y)
    best = None
    for w0 in [np.full(m, 1.0 / m)] + [np.eye(m)[j] * 0.7 + 0.3 / m for j in range(m)]:
        r = minimize(f, w0, jac=g, method="SLSQP", bounds=[(0, 1)] * m,
                     constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(m)}])
        if best is None or r.fun < best.fun:
            best = r
    w = np.clip(best.x, 0, None)
    return w / w.sum()


def fit_pred(name, seed, dtr, dte):
    m = NEW[name](seed).fit(dtr.reset_index(drop=True))
    return m.predict(dte.reset_index(drop=True))


def one_split(d, tr, te, seed, inner_splitter):
    dtr, dte = d.iloc[tr].reset_index(drop=True), d.iloc[te].reset_index(drop=True)
    out, sec = {}, {}
    for name in NEW:
        t = time.time(); out[name] = fit_pred(name, seed, dtr, dte); sec[name] = time.time() - t
    # inner out-of-fold predictions of the stack members (training records only)
    L = np.zeros((len(dtr), len(STACK)))
    for itr, ite in inner_splitter(dtr):
        for j, name in enumerate(STACK):
            L[ite, j] = np.log(fit_pred(name, seed, dtr.iloc[itr], dtr.iloc[ite]))
    w = stack_weights(L, dtr.k.values)
    out["STK"] = np.exp(np.column_stack([np.log(out[n]) for n in STACK]) @ w)
    out["ENS-npF"] = np.exp(np.mean([np.log(out[n]) for n in ["XGB-D-np-F", "GPR-D-np-FH", "PINN-np-F"]], 0))
    return out, w, sec


def save(obj, path):
    with open(path + ".tmp", "wb") as f:
        pickle.dump(obj, f)
    os.replace(path + ".tmp", path)


def run(protocol):
    d = pd.read_csv("data/data_filtered.csv")
    path = f"results/preds_opt_{protocol}.pkl"
    res = pickle.load(open(path, "rb")) if os.path.exists(path) else {}
    if protocol == "P1":
        jobs = [(s, None) for s in range(10)]
    else:
        jobs = [(r, f) for r in range(3) for f in range(10)]
    for s, f in jobs:
        key = ("split", s, f)
        if key in res:
            continue
        t0 = time.time()
        if protocol == "P1":
            tr, te = random_split(d, s)
            inner = lambda dd: KFold(N_INNER["P1"], shuffle=True, random_state=s).split(dd)
        else:
            tr, te = grouped_splits(d, 10, s)[f]
            inner = lambda dd: GroupKFold(N_INNER["P2"], shuffle=True, random_state=s).split(dd, groups=dd["group"].values)
        out, w, sec = one_split(d, tr, te, s, inner)
        res[key] = dict(idx=te, pred=out, w=w, sec=sec)
        save(res, path)
        print(f"{protocol} {s} {f} {time.time()-t0:6.1f}s  w=" + " ".join(f"{n}:{v:.2f}" for n, v in zip(STACK, w)),
              flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
