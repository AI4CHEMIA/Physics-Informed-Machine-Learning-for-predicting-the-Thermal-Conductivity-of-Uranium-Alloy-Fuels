"""
Learning curves and their asymptotes.
  random : P1 test sets (seeds 0-9) are fixed; the 70 % training sets are sub-sampled (fractions below).
  group  : P2 folds (repeat 0) are fixed; whole alloy groups are removed from the training folds.
For each model the mean test MSE is fitted with  MSE(n) = c + a n^-b  (c >= 0, b > 0); c estimates the error of
that model class with unlimited data of the same kind and is compared with the noise floor (floor.py).
Uncertainty of (c, b) from a bootstrap over seeds/folds.
"""
import _bootstrap  # noqa: F401  (repo root as cwd, src/ on sys.path)
import os, sys, json, pickle, time
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
import models
models.N_JOBS = 1
from models import PhysGBM, PhysGPR, PB
from evalcore import random_split, grouped_splits

LC_MODELS = {
    "PB-np": lambda s: PB("phys_nophase"),
    "XGB-D-np-F": lambda s: PhysGBM(delta=True, feats="phys_nophase", seed=s, max_depth=4, fidelity=True),
    "GPR-D-np": lambda s: PhysGPR("phys_nophase", seed=s),
    "GPR-D-np-FH": lambda s: PhysGPR("phys_nophase", seed=s, fidelity=True, hetero=True),
}
FRACS_RANDOM = [0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0]
FRACS_GROUP = [0.4, 0.55, 0.7, 0.85, 1.0]


def powerlaw(n, c, a, b):
    return c + a * np.power(n, -b)


def fit_asymptote(n, mse):
    n, mse = np.asarray(n, float), np.asarray(mse, float)
    p0 = [max(mse.min() * 0.5, 1e-3), (mse.max() - mse.min()) * n.min() ** 0.5 + 1e-3, 0.5]
    try:
        p, _ = curve_fit(powerlaw, n, mse, p0=p0, bounds=([0, 0, 0.05], [np.inf, np.inf, 3.0]), maxfev=20000)
        return dict(c=float(p[0]), a=float(p[1]), b=float(p[2]))
    except Exception:
        return dict(c=np.nan, a=np.nan, b=np.nan)


def run_random(d, path):
    res = pickle.load(open(path, "rb")) if os.path.exists(path) else {}
    for s in range(10):
        tr, te = random_split(d, s)
        rng = np.random.default_rng(1000 + s)
        perm = rng.permutation(tr)
        for f in FRACS_RANDOM:
            sub = perm[: int(round(f * len(tr)))]
            for name, fac in LC_MODELS.items():
                key = ("random", s, f, name)
                if key in res:
                    continue
                m = fac(s).fit(d.iloc[sub].reset_index(drop=True))
                p = m.predict(d.iloc[te].reset_index(drop=True))
                res[key] = dict(n=len(sub), mse=float(np.mean((p - d.k.values[te]) ** 2)),
                                mae=float(np.mean(np.abs(p - d.k.values[te]))))
        with open(path, "wb") as fh:
            pickle.dump(res, fh)
        print("random seed", s, "done", flush=True)
    return res


def run_group(d, path, res):
    splits = grouped_splits(d, 10, 0)
    for fo, (tr, te) in enumerate(splits):
        groups = np.unique(d.group.values[tr])
        rng = np.random.default_rng(2000 + fo)
        gperm = rng.permutation(groups)
        for f in FRACS_GROUP:
            keep = set(gperm[: int(round(f * len(groups)))])
            sub = tr[np.isin(d.group.values[tr], list(keep))]
            for name, fac in LC_MODELS.items():
                key = ("group", fo, f, name)
                if key in res:
                    continue
                m = fac(0).fit(d.iloc[sub].reset_index(drop=True))
                p = m.predict(d.iloc[te].reset_index(drop=True))
                res[key] = dict(n=len(sub), n_groups=len(keep), mse=float(np.mean((p - d.k.values[te]) ** 2)),
                                se=(p - d.k.values[te]) ** 2, mae=float(np.mean(np.abs(p - d.k.values[te]))))
        with open(path, "wb") as fh:
            pickle.dump(res, fh)
        print("group fold", fo, "done", flush=True)
    return res


def summarize(res, floor):
    out, rows = {}, []
    rng = np.random.default_rng(0)
    for proto, fr in (("random", FRACS_RANDOM), ("group", FRACS_GROUP)):
        for name in LC_MODELS:
            ks = [k for k in res if k[0] == proto and k[3] == name]
            if not ks:
                continue
            units = sorted({k[1] for k in ks})
            tab = pd.DataFrame([dict(unit=k[1], frac=k[2], **{q: res[k][q] for q in ("n", "mse", "mae")}) for k in ks])
            if proto == "group":
                # pool squared errors over all folds (every record is tested once per fraction)
                g = tab.groupby("frac")
                mse = np.array([np.mean(np.concatenate([res[("group", u, f, name)]["se"] for u in units])) for f in fr])
                n = g.n.mean().reindex(fr).values
            else:
                g = tab.groupby("frac").mean(numeric_only=True).reindex(fr)
                mse, n = g.mse.values, g.n.values
            fit = fit_asymptote(n, mse)
            boots = []
            for _ in range(300):
                pick = rng.choice(units, len(units), replace=True)
                if proto == "group":
                    mb = [np.mean(np.concatenate([res[("group", u, f, name)]["se"] for u in pick])) for f in fr]
                else:
                    mb = [np.mean([res[("random", u, f, name)]["mse"] for u in pick]) for f in fr]
                boots.append(fit_asymptote(n, mb)["c"])
            boots = np.array([b for b in boots if np.isfinite(b)])
            out[f"{proto}|{name}"] = dict(fit, c_ci=[float(np.quantile(boots, 0.05)), float(np.quantile(boots, 0.95))],
                                          rmse_inf=float(np.sqrt(fit["c"])), rmse_full=float(np.sqrt(mse[-1])),
                                          n=n.tolist(), mse=mse.tolist())
            for nn, mm, ff in zip(n, mse, fr):
                rows.append(dict(protocol=proto, model=name, frac=ff, n=nn, RMSE=np.sqrt(mm)))
    out["floor"] = floor
    return out, pd.DataFrame(rows)


if __name__ == "__main__":
    d = pd.read_csv("data/data_filtered.csv")
    path = "results/learning_curves.pkl"
    t = time.time()
    res = run_random(d, path)
    res = run_group(d, path, res)
    fs = json.load(open("results/floor_summary.json"))
    floor = {k: v for k, v in fs.get("floor_summary", {}).items() if k.startswith("GPR-D-np|all")}
    summ, tab = summarize(res, floor)
    json.dump(summ, open("results/learning_curves.json", "w"), indent=1)
    tab.to_csv("results/learning_curves.csv", index=False)
    for k, v in summ.items():
        if k != "floor":
            print(f"{k:28s} RMSE(full)={v['rmse_full']:.3f}  RMSE(inf)={v['rmse_inf']:.3f}  "
                  f"c_CI={np.sqrt(np.maximum(v['c_ci'], 0)).round(3)}  b={v['b']:.2f}")
    print(f"{time.time()-t:.0f}s")
