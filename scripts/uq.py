"""Conformal calibration of ensemble uncertainty.
sigma = std of member log-predictions; normalized non-conformity s = |ln y - ln yhat| / max(sigma, s0).
 - P1: calibrate q on the 10-fold CV OOF of the training set (seeds 0-2), evaluate coverage on the 30 % test set.
 - P2: cross-conformal leave-one-alloy-out (calibrate on all other alloys' OOF residuals), evaluate per alloy.
"""
import _bootstrap  # noqa: F401  (repo root as cwd, src/ on sys.path)
import json, pickle
import numpy as np
import pandas as pd
from predstore import ENSEMBLES

S0 = 0.01
ALPHAS = [0.8, 0.9, 0.95]


def ens_stats(res, keys):
    L = np.log(np.stack([res[k]["pred"] for k in keys]))
    return L.mean(0), L.std(0)


if __name__ == "__main__":
    d = pd.read_csv("data/data_filtered.csv")
    out = {}
    P1 = pickle.load(open("results/preds_P1.pkl", "rb"))
    P2 = pickle.load(open("results/preds_P2.pkl", "rb"))
    for ens, mem in ENSEMBLES.items():
        cov = {a: [] for a in ALPHAS}; width = {a: [] for a in ALPHAS}
        for s in range(3):
            if not all(("cv", s, m) in P1 for m in mem):
                continue
            mu_cv, sd_cv = ens_stats(P1, [("cv", s, m) for m in mem])
            y_cv = np.log(d.k.values[P1[("cv", s, mem[0])]["idx"]])
            sc = np.abs(y_cv - mu_cv) / np.maximum(sd_cv, S0)
            mu_te, sd_te = ens_stats(P1, [("test", s, m) for m in mem])
            y_te = np.log(d.k.values[P1[("test", s, mem[0])]["idx"]])
            for a in ALPHAS:
                q = np.quantile(sc, a * (1 + 1 / len(sc)))
                half = q * np.maximum(sd_te, S0)
                cov[a].append(np.mean(np.abs(y_te - mu_te) <= half))
                width[a].append(np.mean(2 * np.sinh(half) * 100))        # ~ relative width in %
        out[f"{ens}_P1"] = {str(a): dict(coverage=float(np.mean(cov[a])), mean_rel_width_pct=float(np.mean(width[a])))
                            for a in ALPHAS if cov[a]}
        # P2 cross-conformal (leave one alloy group out for calibration)
        res = []
        for r in range(3):
            keys = [("grp", r, m) for m in mem]
            if not all(k in P2 for k in keys):
                continue
            mu, sd = ens_stats(P2, keys)
            y = np.log(d.k.values)
            sc = np.abs(y - mu) / np.maximum(sd, S0)
            for a in ALPHAS:
                inside = np.zeros(len(d), bool); half_all = np.zeros(len(d))
                for g in np.unique(d.group):
                    m = d.group.values == g
                    q = np.quantile(sc[~m], min(a * (1 + 1 / (~m).sum()), 1))
                    half = q * np.maximum(sd[m], S0)
                    inside[m] = np.abs(y[m] - mu[m]) <= half; half_all[m] = half
                fu = (d.U >= 50).values
                res.append(dict(rep=r, alpha=a, coverage_all=inside.mean(), coverage_U=inside[fu].mean(),
                                rel_width_U_pct=float(np.mean(2 * np.sinh(half_all[fu]) * 100))))
        if res:
            R = pd.DataFrame(res).groupby("alpha").mean()
            out[f"{ens}_P2"] = {str(a): R.loc[a].drop("rep").to_dict() for a in R.index}
            # global calibration constant for design (all alloys, U>=50) from repeat 0
            mu, sd = ens_stats(P2, [("grp", 0, m) for m in mem])
            fu = (d.U >= 50).values
            sc = np.abs(np.log(d.k.values) - mu) / np.maximum(sd, S0)
            out[f"{ens}_q_design"] = {str(a): float(np.quantile(sc[fu], a)) for a in ALPHAS}
    json.dump(out, open("results/uq_summary.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
