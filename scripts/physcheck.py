"""Physics-consistency audit of trained models on a design grid where NO data exist (U-rich ternaries, gamma field).
 Regression (all models trained on the whole filtered dataset; gamma field -> BCC = 1 for phase-aware models):
  - mono_viol_%   : % of (alloy, T-step) pairs where rho_eff = L0 T / k decreases on heating (>0.5 %)
  - add_dev_%     : median |rho(U-a-b) - rho(U-a) - rho(U-b) + rho(U)| / rho(U-a-b)  (Matthiessen additivity)
  - rough_%       : median |second difference| of k along 1 at.% composition steps, % of k (smoothness)
 Classification: % of compositions whose predicted bcc existence is re-entrant (1 -> 0 on heating).
"""
import _bootstrap  # noqa: F401  (repo root as cwd, src/ on sys.path)
import os, json
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
import numpy as np
import pandas as pd
import models
models.N_JOBS = 2
import run_eval as R
from explain import frame_from_design, SOL
from features import L0
from classify import Clf

PAIRS = [("Mo", "Zr"), ("Nb", "Zr"), ("Mo", "Nb"), ("Pu", "Zr")]
TS = np.arange(1000, 1401, 25.0)


def audit(predict_any):
    """predict_any(Z) -> k for design rows Z = [T, Mo, Nb, Zr, Pu] (U balance, single-phase gamma field)."""
    comps = [{a: xa, b: xb} for a, b in PAIRS for xa in [2, 5, 8, 12] for xb in [2, 5, 8, 12]]
    viol, tot = 0, 0
    for c in comps:
        Z = np.array([[T] + [c.get(e, 0) for e in SOL] for T in TS], float)
        rho = L0 * TS / predict_any(Z)
        dr = np.diff(rho) / rho[:-1]
        viol += int((dr < -0.005).sum()); tot += len(dr)
    dev = []
    for a, b in PAIRS:
        for xa in [2, 4, 6, 8, 10]:
            for xb in [2, 4, 6, 8, 10]:
                Z = np.array([[1200] + [xa if e == a else xb if e == b else 0 for e in SOL],
                              [1200] + [xa if e == a else 0 for e in SOL],
                              [1200] + [xb if e == b else 0 for e in SOL],
                              [1200, 0, 0, 0, 0]], float)
                rho = L0 * 1200 / predict_any(Z)
                dev.append(abs(rho[0] - rho[1] - rho[2] + rho[3]) / rho[0])
    rough = []
    for e in SOL:
        xs = np.arange(0, 21, 1.0)
        Z = np.column_stack([np.full_like(xs, 1100)] + [xs if q == e else 0 * xs for q in SOL])
        k = predict_any(Z)
        rough.append(np.median(np.abs(np.diff(k, 2)) / k[1:-1]))
    return dict(mono_viol_pct=100 * viol / tot, add_dev_pct=100 * np.median(dev), rough_pct=100 * np.median(rough))


def run_second_round(d):
    """Second-round (optimize.py) models, trained on the whole filtered dataset; STK weights from 5-fold inner CV."""
    import optimize as O
    from sklearn.model_selection import KFold
    names = ["PB-np", "XGB-D-np-F", "GPR-D-np-F", "GPR-D-np-FH", "PINN-np-F"]
    fitted = {n: O.NEW[n](0).fit(d) for n in names}
    L = np.zeros((len(d), len(O.STACK)))
    for itr, ite in KFold(5, shuffle=True, random_state=0).split(d):
        for j, n in enumerate(O.STACK):
            L[ite, j] = np.log(O.fit_pred(n, 0, d.iloc[itr], d.iloc[ite]))
    w = O.stack_weights(L, d.k.values)
    def pred(n, Z):
        return fitted[n].predict(frame_from_design(Z))     # no dtype column -> experimental fidelity
    def predict_any(n, Z):
        if n == "STK":
            return np.exp(np.column_stack([np.log(pred(m, Z)) for m in O.STACK]) @ w)
        if n == "ENS-npF":
            return np.exp(np.mean([np.log(pred(m, Z)) for m in ["XGB-D-np-F", "GPR-D-np-FH", "PINN-np-F"]], 0))
        return pred(n, Z)
    rows = []
    for n in names[1:] + ["ENS-npF", "STK"]:
        rows.append(dict(model=n, **audit(lambda Z: predict_any(n, Z))))
        print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    out.to_csv("results/physics_consistency_opt.csv", index=False)
    json.dump(dict(stack_weights_full_data=dict(zip(O.STACK, w.tolist()))), open("results/stack_weights_full.json", "w"), indent=1)


if __name__ == "__main__":
    import sys
    d = pd.read_csv("data/data_filtered.csv")
    if "opt" in sys.argv:
        run_second_round(d)
        sys.exit(0)
    names = ["RFR", "MLP", "XGB-raw", "XGB-phys-k", "XGB-mono", "PB", "XGB-D", "GPR-D", "PINN-noPL", "PINN",
             "PB-np", "XGB-D-np", "GPR-D-np", "PINN-np"]
    fitted = {n: R.MODELS[n](0).fit(d) for n in names}
    def pred(n, Z):
        df = frame_from_design(Z); df["ph_BCC"] = 1.0
        return fitted[n].predict(df)
    ens = {"ENS": ["XGB-D", "GPR-D", "PINN", "XGB-mono"], "ENS-np": ["XGB-D-np", "GPR-D-np", "PINN-np"],
           "ENS-g": ["XGB-D", "PINN", "XGB-mono"]}
    def predict_any(n, Z):
        if n in ens:
            return np.exp(np.mean([np.log(pred(m, Z)) for m in ens[n]], 0))
        return pred(n, Z)
    rng = np.random.default_rng(0)
    rows = []
    for n in names + list(ens):
        rows.append(dict(model=n, **audit(lambda Z: predict_any(n, Z))))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv("results/physics_consistency.csv", index=False)
    # ---- classifiers: re-entrant bcc predictions on a composition x T grid ----
    y = (d.ph_BCC > 0).astype(int).values
    crows = []
    Tg = np.arange(300, 1501, 25.0)
    grid = [dict(zip(SOL, rng.dirichlet(np.ones(4)) * rng.uniform(0, 40))) for _ in range(300)]
    for n in ["RFC(paper)", "SVM(paper)", "XGB-phys", "XGB-phys-mono", "ENS-clf"]:
        m = Clf(n, 0).fit(d, y)
        reent = 0
        for c in grid:
            Z = np.array([[T] + [c[e] for e in SOL] for T in Tg])
            p = m.proba(frame_from_design(Z)) >= 0.5
            if np.any(p[:-1] & ~p[1:]):
                reent += 1
        crows.append(dict(model=n, reentrant_pct=100 * reent / len(grid)))
        print(crows[-1], flush=True)
    pd.DataFrame(crows).to_csv("results/physics_consistency_classifiers.csv", index=False)
