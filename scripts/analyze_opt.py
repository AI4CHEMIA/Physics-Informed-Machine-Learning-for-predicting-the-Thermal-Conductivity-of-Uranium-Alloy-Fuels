"""Tables for the second optimization round (optimize.py) merged with the first round (run_eval.py)."""
import _bootstrap  # noqa: F401  (repo root as cwd, src/ on sys.path)
import json, pickle, sys
import numpy as np
import pandas as pd
from scipy import stats
from evalcore import metrics, random_split
from predstore import ENSEMBLES, gmean_pred
from evalcore import nb_ttest

OLD_P1 = ["RFR", "MLP", "XGB-D", "GPR-D", "PINN", "ENS", "PB-np", "XGB-D-np", "GPR-D-np", "PINN-np", "ENS-np"]
NEW = ["XGB-D-np-F", "GPR-D-np-F", "GPR-D-np-H", "GPR-D-np-FH", "GPR-D-np-FH32", "PINN-np-F", "ENS-npF", "STK"]


def old_pred(res, key_prefix, m):
    if m in ENSEMBLES:
        keys = [key_prefix + (mm,) for mm in ENSEMBLES[m]]
        if not all(k in res for k in keys):
            return None
        return gmean_pred([res[k]["pred"] for k in keys])
    k = key_prefix + (m,)
    return res[k]["pred"] if k in res else None


def p1_table(d):
    old = pickle.load(open("results/preds_P1.pkl", "rb"))
    new = pickle.load(open("results/preds_opt_P1.pkl", "rb"))
    fl = pd.read_csv("results/floor_per_point.csv")
    per = {}
    W = []
    for s in range(10):
        tr, te = random_split(d, s)
        y, fid = d.k.values[te], d.dtype.values[te]
        preds = {m: old_pred(old, ("test", s), m) for m in OLD_P1}
        if ("split", s, None) in new:
            preds.update({m: v for m, v in new[("split", s, None)]["pred"].items() if m in NEW})
            W.append(new[("split", s, None)]["w"])
        for m, p in preds.items():
            if p is None:
                continue
            r = metrics(y, p)
            for scope, msk in (("exp", fid == "Experiment"), ("calc", fid == "Calculation")):
                rr = metrics(y, p, msk)
                r[f"{scope}_RMSE"], r[f"{scope}_MAE"], r[f"{scope}_MAPE"] = rr["RMSE"], rr["MAE"], rr["MAPE"]
            per.setdefault(m, {})[s] = r
    rows = []
    n_tr, n_te = int(round(0.7 * len(d))), len(d) - int(round(0.7 * len(d)))
    ref = "GPR-D-np"
    for m in OLD_P1 + NEW:
        if m not in per:
            continue
        S = pd.DataFrame(per[m]).T
        row = dict(model=m, n_seeds=len(S))
        for c in ["RMSE", "MAE", "MAPE", "R2", "MaxAE", "exp_RMSE", "calc_RMSE", "exp_MAPE", "calc_MAPE"]:
            row[c] = S[c].mean(); row[c + "_sd"] = S[c].std(ddof=1)
        common = sorted(set(per[m]) & set(per[ref]))
        if m != ref and len(common) > 2:
            row[f"p_RMSE_vs_{ref}"] = nb_ttest([per[m][s]["RMSE"] for s in common], [per[ref][s]["RMSE"] for s in common], n_tr, n_te)
            row[f"p_MAE_vs_{ref}"] = nb_ttest([per[m][s]["MAE"] for s in common], [per[ref][s]["MAE"] for s in common], n_tr, n_te)
        rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv("results/table_opt_P1.csv", index=False)
    W = np.array(W)
    return T, W


def p2_table(d):
    old = pickle.load(open("results/preds_P2.pkl", "rb"))
    new = pickle.load(open("results/preds_opt_P2.pkl", "rb"))
    reps = sorted({k[1] for k in new if k[0] == "split" and all(("split", k[1], f) in new for f in range(10))})
    isU = d.U.values >= 50
    per, W = {}, []
    for r in reps:
        preds = {m: old_pred(old, ("grp", r), m) for m in ["MLP", "RFR", "XGB-D", "ENS", "PB-np", "XGB-D-np", "GPR-D-np", "PINN-np", "ENS-np"]}
        pn = {m: np.full(len(d), np.nan) for m in NEW}
        for f in range(10):
            v = new[("split", r, f)]
            W.append(v["w"])
            for m in NEW:
                pn[m][v["idx"]] = v["pred"][m]
        preds.update(pn)
        for m, p in preds.items():
            if p is None or np.isnan(p).any():
                continue
            a, u = metrics(d.k.values, p), metrics(d.k.values, p, isU)
            # per-alloy MAE for the Wilcoxon test
            g = pd.DataFrame(dict(g=d.group.values, e=np.abs(p - d.k.values))).groupby("g").e.mean()
            per.setdefault(m, {})[r] = dict(all_RMSE=a["RMSE"], all_MAE=a["MAE"], all_MAPE=a["MAPE"], U_RMSE=u["RMSE"],
                                            U_MAE=u["MAE"], U_MAPE=u["MAPE"], alloyMAE=g)
    rows = []
    for m in per:
        S = pd.DataFrame({r: {k: v for k, v in x.items() if k != "alloyMAE"} for r, x in per[m].items()}).T
        row = dict(model=m, n_rep=len(S))
        for c in S.columns:
            row[c] = S[c].mean(); row[c + "_sd"] = S[c].std(ddof=1) if len(S) > 1 else np.nan
        for refm in ["ENS-np", "PB-np"]:
            if m != refm and refm in per:
                a = pd.concat([per[m][r]["alloyMAE"] for r in per[m]], axis=1).mean(1)
                b = pd.concat([per[refm][r]["alloyMAE"] for r in per[refm]], axis=1).mean(1)
                row[f"wilcoxon_vs_{refm}"] = float(stats.wilcoxon(a.values, b.values).pvalue)
        rows.append(row)
    T = pd.DataFrame(rows).sort_values("all_RMSE")
    T.to_csv("results/table_opt_P2.csv", index=False)
    return T, np.array(W), reps


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    d = pd.read_csv("data/data_filtered.csv")
    out = {}
    T1, W1 = p1_table(d)
    print(T1[["model", "RMSE", "RMSE_sd", "MAE", "MAPE", "exp_RMSE", "calc_RMSE", "exp_MAPE", "calc_MAPE",
              "p_RMSE_vs_GPR-D-np", "p_MAE_vs_GPR-D-np"]].round(4).to_string(index=False))
    print("P1 stack weights mean/sd:", W1.mean(0).round(3), W1.std(0).round(3))
    out["P1"] = T1.round(4).to_dict(orient="records"); out["P1_stack_w_mean"] = W1.mean(0).tolist()
    if "P2" in sys.argv:
        T2, W2, reps = p2_table(d)
        print("P2 reps:", reps)
        print(T2[[c for c in T2.columns if not c.endswith("_sd") or c == "all_RMSE_sd"]].round(4).to_string(index=False))
        print("P2 stack weights mean/sd:", W2.mean(0).round(3), W2.std(0).round(3))
        out["P2"] = T2.round(4).to_dict(orient="records"); out["P2_stack_w_mean"] = W2.mean(0).tolist()
        out["P2_reps"] = reps
    json.dump(out, open("results/opt_summary.json", "w"), indent=1, default=float)
