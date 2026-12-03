"""Uniform access to all stored predictions (first round: run_eval.py, second round: optimize.py,
control experiments without the physics prior: ablation.py)."""
import os, pickle
import numpy as np

ENSEMBLES = {"ENS": ["XGB-D", "GPR-D", "PINN", "XGB-mono"], "ENS-np": ["XGB-D-np", "GPR-D-np", "PINN-np"],
             # post-hoc design ensemble: ENS without GPR-D, chosen from the label-free physics-consistency audit
             "ENS-g": ["XGB-D", "PINN", "XGB-mono"]}
FIDELITY_AWARE = {"XGB-D-np-F", "GPR-D-np-F", "GPR-D-np-FH", "GPR-D-np-FH32", "PINN-np-F", "ENS-npF", "STK",
                  "GP-F-noprior", "XGB-raw-F"}


def gmean_pred(preds):
    return np.exp(np.mean(np.log(np.stack(preds, 0)), 0))


def _load(path):
    return pickle.load(open(path, "rb")) if os.path.exists(path) else {}


def p1_predictions(results="results"):
    """{model: {seed: (test_idx, pred)}} for the paper protocol (10 random 70/30 splits)."""
    old, new = _load(f"{results}/preds_P1.pkl"), _load(f"{results}/preds_opt_P1.pkl")
    out = {}
    for (kind, s, m), v in old.items():
        if kind == "test":
            out.setdefault(m, {})[s] = (v["idx"], v["pred"])
    for ens, mem in ENSEMBLES.items():
        for s in range(10):
            if all(("test", s, m) in old for m in mem):
                out.setdefault(ens, {})[s] = (old[("test", s, mem[0])]["idx"],
                                              gmean_pred([old[("test", s, m)]["pred"] for m in mem]))
    for (kind, s, f), v in new.items():
        if kind == "split":
            for m, p in v["pred"].items():
                if m == "PB-np":          # identical to the first-round PB-np (deterministic); keep first round
                    continue
                out.setdefault(m, {})[s] = (v["idx"], p)
    for (m, s, f), v in _load(f"{results}/preds_ablation_P1.pkl").items():
        out.setdefault(m, {})[s] = (v["idx"], v["pred"])
    return out


def p1_cv_predictions(results="results"):
    """{model: (train_idx, oof_pred)} for the 10-fold CV inside the seed-0 training set (paper Fig. 5a)."""
    old = _load(f"{results}/preds_P1.pkl")
    out = {m: (v["idx"], v["pred"]) for (kind, s, m), v in old.items() if kind == "cv" and s == 0}
    for ens, mem in ENSEMBLES.items():
        if all(m in out for m in mem):
            out[ens] = (out[mem[0]][0], gmean_pred([out[m][1] for m in mem]))
    return out


def p2_predictions(n, results="results"):
    """{model: {rep: oof_pred over all n records}} for leave-alloy-out GroupKFold(10)."""
    old, new = _load(f"{results}/preds_P2.pkl"), _load(f"{results}/preds_opt_P2.pkl")
    out = {}
    for (kind, r, m), v in old.items():
        if kind == "grp":
            out.setdefault(m, {})[r] = v["pred"]
    for ens, mem in ENSEMBLES.items():
        for r in range(3):
            if all(("grp", r, m) in old for m in mem):
                out.setdefault(ens, {})[r] = gmean_pred([old[("grp", r, m)]["pred"] for m in mem])
    reps = sorted({k[1] for k in new if k[0] == "split"})
    for r in reps:
        if not all(("split", r, f) in new for f in range(10)):
            continue
        names = new[("split", r, 0)]["pred"].keys()
        for m in names:
            if m == "PB-np":
                continue
            p = np.full(n, np.nan)
            for f in range(10):
                v = new[("split", r, f)]
                p[v["idx"]] = v["pred"][m]
            out.setdefault(m, {})[r] = p
    abl = _load(f"{results}/preds_ablation_P2.pkl")
    for m in sorted({k[0] for k in abl}):
        for r in range(3):
            if all((m, r, f) in abl for f in range(10)):
                p = np.full(n, np.nan)
                for f in range(10):
                    p[abl[(m, r, f)]["idx"]] = abl[(m, r, f)]["pred"]
                out.setdefault(m, {})[r] = p
    return out


def p2_stack_weights(results="results"):
    new = _load(f"{results}/preds_opt_P2.pkl")
    return np.array([v["w"] for k, v in sorted(new.items()) if k[0] == "split"])


def p1_stack_weights(results="results"):
    new = _load(f"{results}/preds_opt_P1.pkl")
    return np.array([v["w"] for k, v in sorted(new.items(), key=lambda kv: kv[0][1]) if k[0] == "split"])
