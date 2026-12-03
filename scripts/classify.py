"""BCC-phase existence classification (the first stage of Lu et al. 2023).
Paper: RFC / SVM on (T, U, Mo, Nb, Zr, Pu) -> 97.86 % / 97.14 % (10-fold CV), 97.93 % test.
Ours: physics descriptors (no phase inputs - they would leak the label) + monotone-in-T gradient boosting
(bcc is the high-temperature structure: at fixed composition P(bcc) must not decrease on heating)."""
import _bootstrap  # noqa: F401  (repo root as cwd, src/ on sys.path)
import os, json
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, balanced_accuracy_score, matthews_corrcoef, f1_score, roc_auc_score
from features import make_X, ELEM
from evalcore import random_split, kfold_splits, grouped_splits

BASE = ["T"] + ELEM
DROP = ["invT", "lnT", "kWF_ROM", "rho_ROM_T"]
MONO = ["T", "T_ThetaD", "T_Tm"]


def Xphys(df):
    X = make_X(df, "phys_nophase")
    return X.drop(columns=DROP)


class Clf:
    def __init__(self, name, seed=0):
        self.name, self.seed = name, seed

    def fit(self, df, y):
        if self.name == "RFC(paper)":
            self.m = RandomForestClassifier(n_estimators=100, random_state=self.seed, n_jobs=1).fit(df[BASE].values, y)
        elif self.name == "SVM(paper)":
            self.m = make_pipeline(StandardScaler(), SVC(probability=True, random_state=self.seed)).fit(df[BASE].values, y)
        else:
            X = Xphys(df)
            self.cols = list(X.columns)
            mono = tuple(1 if c in MONO else 0 for c in self.cols)
            self.xgbm = xgb.XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8,
                                          colsample_bytree=0.8, monotone_constraints=mono if "mono" in self.name else None,
                                          random_state=self.seed, n_jobs=1).fit(X.values, y)
            if self.name == "ENS-clf":
                self.et = ExtraTreesClassifier(n_estimators=400, random_state=self.seed, n_jobs=1).fit(X.values, y)
                self.svm = make_pipeline(StandardScaler(), SVC(C=10, probability=True, random_state=self.seed)).fit(X.values, y)
        return self

    def proba(self, df):
        if self.name in ("RFC(paper)", "SVM(paper)"):
            return self.m.predict_proba(df[BASE].values)[:, 1]
        X = Xphys(df)[self.cols].values
        p = self.xgbm.predict_proba(X)[:, 1]
        if self.name == "ENS-clf":
            p = (p + self.et.predict_proba(X)[:, 1] + self.svm.predict_proba(X)[:, 1]) / 3
        return p


def cm(y, p):
    yh = (p >= 0.5).astype(int)
    return dict(acc=accuracy_score(y, yh), bacc=balanced_accuracy_score(y, yh), mcc=matthews_corrcoef(y, yh),
                f1=f1_score(y, yh), auc=roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan, n_err=int((yh != y).sum()))


NAMES = ["RFC(paper)", "SVM(paper)", "XGB-phys", "XGB-phys-mono", "ENS-clf"]

if __name__ == "__main__":
    out = {}
    for dname in ["raw", "curated"]:
        d = pd.read_csv(f"data/data_{dname}.csv")
        y = (d.ph_BCC > 0).astype(int).values
        rows = []
        for name in NAMES:
            te_m, cv_m = [], []
            for s in range(10):
                tr, te = random_split(d, s)
                dtr = d.iloc[tr].reset_index(drop=True)
                p = Clf(name, s).fit(dtr, y[tr]).proba(d.iloc[te].reset_index(drop=True))
                te_m.append(cm(y[te], p))
                oof = np.zeros(len(tr))
                for a, b in kfold_splits(len(tr), 10, s):
                    oof[b] = Clf(name, s).fit(dtr.iloc[a], y[tr][a]).proba(dtr.iloc[b])
                cv_m.append(cm(y[tr], oof))
            g = []
            for r in range(3):
                oof = np.zeros(len(d))
                for a, b in grouped_splits(d, 10, r):
                    oof[b] = Clf(name, r).fit(d.iloc[a].reset_index(drop=True), y[a]).proba(d.iloc[b].reset_index(drop=True))
                g.append(cm(y, oof))
            row = dict(data=dname, model=name)
            for q in ["acc", "bacc", "mcc", "auc", "n_err"]:
                row[f"cv_{q}"] = np.mean([m[q] for m in cv_m])
                row[f"test_{q}"] = np.mean([m[q] for m in te_m]); row[f"test_{q}_sd"] = np.std([m[q] for m in te_m], ddof=1)
                row[f"grp_{q}"] = np.mean([m[q] for m in g])
            rows.append(row)
            print(pd.DataFrame([row])[["data", "model", "cv_acc", "test_acc", "test_acc_sd", "test_mcc", "test_auc",
                                       "grp_acc", "grp_mcc", "grp_auc"]].round(4).to_string(index=False, header=False), flush=True)
        out[dname] = rows
    pd.DataFrame(out["raw"] + out["curated"]).to_csv("results/table_classification.csv", index=False)
