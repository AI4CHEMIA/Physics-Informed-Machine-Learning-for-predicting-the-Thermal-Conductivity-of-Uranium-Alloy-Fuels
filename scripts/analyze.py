"""Metrics, ensembles and statistical tests from stored predictions (results/preds_P*.pkl)."""
import _bootstrap  # noqa: F401  (repo root as cwd, src/ on sys.path)
import json, pickle, os
import numpy as np
import pandas as pd
from scipy import stats
from evalcore import metrics, nb_ttest

from predstore import ENSEMBLES, gmean_pred  # single source of truth for ensemble definitions
PAPER = {  # Lu et al. (2023) Fig. 5 (read from the bar chart, +-0.2)
    "OLS": dict(cv_RMSE=18.2, cv_MAE=10.9, test_RMSE=13.0, test_MAE=9.4),
    "SVR": dict(cv_RMSE=26.4, cv_MAE=13.9, test_RMSE=27.2, test_MAE=16.2),
    "RFR": dict(cv_RMSE=11.7, cv_MAE=5.5, test_RMSE=10.2, test_MAE=5.8),
    "MLP": dict(cv_RMSE=13.1, cv_MAE=5.5, test_RMSE=8.3, test_MAE=4.7)}
ORDER = ["OLS", "SVR", "RFR", "MLP", "XGB-raw", "XGB-phys-k", "XGB-mono", "PB", "XGB-D", "ET-D", "GPR-D", "PINN-noPL",
         "PINN", "ENS", "ENS-g", "PB-np", "XGB-D-np", "GPR-D-np", "PINN-np", "ENS-np"]



def add_ensembles(res, keyfun):
    """res: dict keyed by tuples; keyfun(name) -> list of keys for that model (aligned)."""
    for ens, mem in ENSEMBLES.items():
        for keys in zip(*[keyfun(m) for m in mem]):
            if not all(k in res for k in keys):
                continue
            base = dict(res[keys[0]])
            base["pred"] = gmean_pred([res[k]["pred"] for k in keys])
            if "pred_true" in base:
                base["pred_true"] = gmean_pred([res[k]["pred_true"] for k in keys])
            newkey = keys[0][:-1] + (ens,)
            res[newkey] = base
    return res


def table_P1(d):
    res = pickle.load(open("results/preds_P1.pkl", "rb"))
    seeds = sorted({k[1] for k in res if k[0] == "test"})
    res = add_ensembles(res, lambda m: [("test", s, m) for s in seeds])
    res = add_ensembles(res, lambda m: [("cv", s, m) for s in range(3)])
    rows, per_seed = [], {}
    for m in ORDER:
        te_d = {s: metrics(d.k.values[res[("test", s, m)]["idx"]], res[("test", s, m)]["pred"]) for s in seeds
                if ("test", s, m) in res}
        te = list(te_d.values())
        cv = [metrics(d.k.values[res[("cv", s, m)]["idx"]], res[("cv", s, m)]["pred"]) for s in range(3)
              if ("cv", s, m) in res]
        if not te:
            continue
        per_seed[m] = te_d
        r = dict(model=m, n_seeds=len(te))
        for q in ["RMSE", "MAE", "R2", "MAPE", "MaxAE"]:
            r[f"test_{q}"] = np.mean([t[q] for t in te]); r[f"test_{q}_sd"] = np.std([t[q] for t in te], ddof=1)
        if cv:
            for q in ["RMSE", "MAE", "R2"]:
                r[f"cv_{q}"] = np.mean([t[q] for t in cv])
        r["sec_per_fit"] = np.mean([res[("test", s, m)].get("sec", np.nan) for s in seeds if ("test", s, m) in res])
        rows.append(r)
    tab = pd.DataFrame(rows)
    n = len(d); n_te = int(round(0.3 * n)); n_tr = n - n_te
    # significance vs best paper re-implementation (MLP) and vs RFR
    for ref in ["MLP", "RFR"]:
        for q in ["RMSE", "MAE"]:
            pv = []
            for m in tab.model:
                common = sorted(set(per_seed[m]) & set(per_seed[ref]))
                pv.append(nb_ttest([per_seed[m][s][q] for s in common], [per_seed[ref][s][q] for s in common], n_tr, n_te)
                          if m != ref and len(common) > 2 else np.nan)
            tab[f"p_vs_{ref}_{q}"] = pv
    return tab, res


def table_P2(d):
    res = pickle.load(open("results/preds_P2.pkl", "rb"))
    reps = sorted({k[1] for k in res})
    res = add_ensembles(res, lambda m: [("grp", r, m) for r in reps])
    fuel = (d.U >= 50).values
    rows, sysrows, grp_err = [], [], {}
    for m in ORDER:
        keys = [("grp", r, m) for r in reps if ("grp", r, m) in res]
        if not keys:
            continue
        P = np.stack([res[k]["pred"] for k in keys])
        allm = [metrics(d.k.values, p) for p in P]
        fm = [metrics(d.k.values, p, fuel) for p in P]
        r = dict(model=m, n_rep=len(keys))
        for q in ["RMSE", "MAE", "R2", "MAPE"]:
            r[f"all_{q}"] = np.mean([a[q] for a in allm]); r[f"all_{q}_sd"] = np.std([a[q] for a in allm], ddof=1) if len(allm) > 1 else 0
            r[f"U_{q}"] = np.mean([a[q] for a in fm]); r[f"U_{q}_sd"] = np.std([a[q] for a in fm], ddof=1) if len(fm) > 1 else 0
        rows.append(r)
        ae = np.abs(P - d.k.values[None]).mean(0)
        dd = d.assign(ae=ae, ape=100 * ae / d.k.values)
        s = dd.groupby("system").ae.mean().rename(m)
        sysrows.append(s)
        grp_err[m] = dd.groupby("group").ae.mean()
    tab = pd.DataFrame(rows)
    sys_tab = pd.concat(sysrows, axis=1).T
    # Wilcoxon signed-rank on per-alloy MAE (all groups, and U>=50 groups)
    ugroups = d[d.U >= 50].group.unique()
    for ref in ["MLP", "RFR"]:
        for scope, gsel in [("all", None), ("U", ugroups)]:
            pv = []
            for m in tab.model:
                if m == ref:
                    pv.append(np.nan); continue
                a, b = grp_err[m], grp_err[ref]
                if gsel is not None:
                    a, b = a.loc[gsel], b.loc[gsel]
                pv.append(float(stats.wilcoxon(a.values, b.values).pvalue))
            tab[f"wilcoxon_vs_{ref}_{scope}"] = pv
    return tab, sys_tab, res


def table_P3(d):
    res = pickle.load(open("results/preds_P3.pkl", "rb"))
    raw = pd.read_csv("data/data_raw.csv")
    cur = pd.read_csv("data/data_filtered.csv").set_index("row_id")
    seeds = sorted({k[1] for k in res})
    res = add_ensembles(res, lambda m: [("raw", s, m) for s in seeds])
    rows = []
    for m in ORDER:
        keys = [("raw", s, m) for s in seeds if ("raw", s, m) in res]
        if not keys:
            continue
        mr = [metrics(raw.k.values[res[k]["idx"]], res[k]["pred"]) for k in keys]
        mt = [metrics(cur.loc[res[k]["row_true"], "k"].values, res[k]["pred_true"]) for k in keys]
        r = dict(model=m, n_seeds=len(keys))
        for q in ["RMSE", "MAE", "R2"]:
            r[f"rawlabel_{q}"] = np.mean([a[q] for a in mr]); r[f"rawlabel_{q}_sd"] = np.std([a[q] for a in mr], ddof=1)
            r[f"truelabel_{q}"] = np.mean([a[q] for a in mt]); r[f"truelabel_{q}_sd"] = np.std([a[q] for a in mt], ddof=1)
        rows.append(r)
    return pd.DataFrame(rows)


def table_P4(d):
    from run_eval import FIG8
    res = pickle.load(open("results/preds_P4.pkl", "rb"))
    res = add_ensembles(res, lambda m: [("point", m), ("alloy", m)])
    out = []
    any_key = next(iter(res))
    idx = res[any_key]["idx"]
    sub = d.iloc[idx]
    for (name, comp, T, kexp, kpap) in FIG8:
        m = np.ones(len(sub), bool)
        for e in ["Mo", "Nb", "Zr", "Pu"]:
            m &= np.abs(sub[e].values - comp.get(e, 0.0)) <= 0.5
        m &= np.abs(sub["T"].values - T) <= 1.0
        row = dict(alloy=name, T=T, k_exp=kexp, k_paper=kpap)
        for mode in ["point", "alloy"]:
            for mdl in ORDER:
                if (mode, mdl) in res:
                    row[f"{mode}:{mdl}"] = float(np.mean(res[(mode, mdl)]["pred"][m]))
        out.append(row)
    tab = pd.DataFrame(out)
    summ = {"paper_MAE": float(np.mean(np.abs(tab.k_paper - tab.k_exp)))}
    for c in tab.columns:
        if ":" in c:
            summ[c] = float(np.mean(np.abs(tab[c] - tab.k_exp)))
    return tab, summ


if __name__ == "__main__":
    d = pd.read_csv("data/data_filtered.csv")
    pd.set_option("display.width", 250, "display.max_columns", 60)
    out = {}
    if os.path.exists("results/preds_P1.pkl"):
        t1, _ = table_P1(d); t1.to_csv("results/table_P1.csv", index=False)
        print("\n=== P1: paper protocol, FILTERED, 10 random 70/30 splits ===")
        print(t1[["model", "n_seeds", "test_RMSE", "test_RMSE_sd", "test_MAE", "test_MAE_sd", "test_R2", "test_MAPE",
                  "cv_RMSE", "cv_MAE", "p_vs_MLP_RMSE", "p_vs_RFR_RMSE"]].round(3).to_string(index=False))
    if os.path.exists("results/preds_P2.pkl"):
        t2, s2, _ = table_P2(d); t2.to_csv("results/table_P2.csv", index=False); s2.to_csv("results/table_P2_systems.csv")
        print("\n=== P2: leave-alloy-out GroupKFold(10) x3, FILTERED ===")
        print(t2[["model", "n_rep", "all_RMSE", "all_MAE", "all_R2", "U_RMSE", "U_RMSE_sd", "U_MAE", "U_MAE_sd", "U_R2",
                  "U_MAPE", "wilcoxon_vs_MLP_U", "wilcoxon_vs_RFR_U"]].round(3).to_string(index=False))
        print(s2.round(2).to_string())
    if os.path.exists("results/preds_P3.pkl"):
        t3 = table_P3(d); t3.to_csv("results/table_P3.csv", index=False)
        print("\n=== P3: RAW data (as provided), paper protocol ===")
        print(t3.round(3).to_string(index=False))
    if os.path.exists("results/preds_P4.pkl"):
        t4, s4 = table_P4(d); t4.to_csv("results/table_P4.csv", index=False)
        json.dump(s4, open("results/table_P4_summary.json", "w"), indent=1)
        print("\n=== P4: paper Fig. 8 validation points ===")
        print(t4.round(2).T.to_string())
        print({k: round(v, 2) for k, v in s4.items()})
