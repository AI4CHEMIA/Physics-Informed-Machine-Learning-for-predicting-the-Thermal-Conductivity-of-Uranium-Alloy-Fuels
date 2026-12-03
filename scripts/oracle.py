"""
Source-aware interpolation oracle for the paper protocol (P1).

For every test record the oracle is told which series (publication + alloy) it belongs to and predicts it by
linear interpolation in T of ln k between the nearest TRAINING records of that same series (nearest-end value
when the test temperature lies outside the training range of the series). It needs no model and no physics,
but it uses information that no model has (the source identity). Its error is the practical error of 'reading
the answer off the neighboring measurements of the same experiment' and is a useful reference for what a
70/30 random split can reward. Records whose series has no training record are reported separately.
"""
import _bootstrap  # noqa: F401  (repo root as cwd, src/ on sys.path)
import json, pickle
import numpy as np
import pandas as pd
from evalcore import random_split
from noise import series_id
from predstore import ENSEMBLES, gmean_pred


def oracle_predict(d, tr, te):
    sid = series_id(d).values
    lnk, T = np.log(d.k.values), d["T"].values
    tr_by = pd.Series(tr).groupby(sid[tr]).apply(list).to_dict()
    pred = np.full(len(te), np.nan)
    kind = np.empty(len(te), object)
    for j, i in enumerate(te):
        rows = tr_by.get(sid[i])
        if not rows:
            kind[j] = "no-series"; continue
        rows = np.array(rows)
        o = np.argsort(T[rows]); rows = rows[o]
        Tt, yt = T[rows], lnk[rows]
        if Tt.min() <= T[i] <= Tt.max():
            pred[j] = np.exp(np.interp(T[i], Tt, yt)); kind[j] = "interior"
        else:
            pred[j] = np.exp(yt[0] if T[i] < Tt.min() else yt[-1]); kind[j] = "end"
    return pred, kind


if __name__ == "__main__":
    d = pd.read_csv("data/data_filtered.csv")
    P1 = pickle.load(open("results/preds_P1.pkl", "rb"))
    try:
        OPT = pickle.load(open("results/preds_opt_P1.pkl", "rb"))
    except FileNotFoundError:
        OPT = {}
    rows = []
    for s in range(10):
        tr, te = random_split(d, s)
        po, kind = oracle_predict(d, tr, te)
        y = d.k.values[te]
        preds = {"ORACLE": po}
        for m in ["GPR-D-np", "PINN-np", "XGB-D-np"]:
            preds[m] = P1[("test", s, m)]["pred"]
        preds["ENS-np"] = gmean_pred([P1[("test", s, m)]["pred"] for m in ENSEMBLES["ENS-np"]])
        if ("split", s, None) in OPT:
            for m, v in OPT[("split", s, None)]["pred"].items():
                preds[m] = v
        for scope in ["covered", "interior", "end", "no-series"]:
            msk = (kind != "no-series") if scope == "covered" else (kind == scope)
            if msk.sum() == 0:
                continue
            for m, p in preds.items():
                if m == "ORACLE" and scope == "no-series":
                    continue
                e = p[msk] - y[msk]
                rows.append(dict(seed=s, scope=scope, model=m, n=int(msk.sum()), RMSE=np.sqrt(np.mean(e ** 2)),
                                 MAE=np.mean(np.abs(e)), MAPE=100 * np.mean(np.abs(e) / y[msk])))
    R = pd.DataFrame(rows)
    S = R.groupby(["scope", "model"]).mean(numeric_only=True).drop(columns="seed").round(3)
    S.to_csv("results/oracle_P1.csv")
    print(S.to_string())
    json.dump({f"{a}|{b}": v for (a, b), v in S.to_dict(orient="index").items()},
              open("results/oracle_P1.json", "w"), indent=1)
