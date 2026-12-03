"""
Explainable AI for the final models (trained on the whole filtered dataset).
 1. Exact Shapley values of the deployable ensemble ENS-np over the design variables (T, Mo, Nb, Zr, Pu; U = balance)
 2. TreeSHAP (+ interaction values) on a descriptor-level XGBoost(log k) model, grouped by physical family
 3. First-order ALE curves (robust to correlated inputs) for T and each solute (substituting U)
 4. Intrinsic gray-box interpretation: bootstrapped Nordheim coefficients W_ij and phase resistivities of the
    parametric physics model; electron/phonon decomposition from the PINN
 5. Symbolic distillation of ENS-np into a closed-form design equation for U-rich gamma alloys
 6. Confounding check of the paper's Pearson analysis (BCC fraction vs k, controlling for T)
Outputs: results/xai_*.csv|json, results/xai_objects.pkl
"""
import _bootstrap  # noqa: F401  (repo root as cwd, src/ on sys.path)
import os, json, pickle, time
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from scipy import stats
from sklearn.linear_model import LassoCV, LinearRegression
import models
models.N_JOBS = 2
from models import PhysGBM, PhysGPR, MeanEnsemble, tree_X
from physics import PhysicsBaseline
from pinn import PINN
from features import ELEM, PH, make_X, L0

SOL = ["Mo", "Nb", "Zr", "Pu"]
FAMILY = {  # physical families for grouped attributions
    "Temperature": ["T", "T_ThetaD", "T_Tm", "rho_ROM_T"],
    "Composition": [f"x_{e}" for e in ELEM],
    "Disorder (Nordheim/Klemens/size)": ["Nordheim", "S_conf", "Gamma_M", "delta_r"] + [c for c in [] ],
    "Pair products x_i x_j": None,  # filled below
    "Elemental descriptors (VEC, chi, f-electrons, ...)": None,
    "Phase constitution (CALPHAD)": PH + ["f_bcc_total", "f_ordered", "n_phases", "S_phase"],
}


def frame_from_design(Z, phases=None):
    """Z: (n,5) = [T, Mo, Nb, Zr, Pu] (at.%); U = balance (renormalized if solutes exceed 100)."""
    Z = np.asarray(Z, float)
    sol = np.clip(Z[:, 1:], 0, None)
    tot = sol.sum(1)
    scale = np.where(tot > 100, 100 / np.maximum(tot, 1e-9), 1.0)
    sol = sol * scale[:, None]
    df = pd.DataFrame(sol, columns=SOL)
    df.insert(0, "U", 100 - sol.sum(1))
    df.insert(0, "T", Z[:, 0])
    df = df[["T"] + ELEM]
    for p in PH:
        df[p] = 0.0
    if phases is not None:
        for p in PH:
            df[p] = phases[p]
    return df


def ale_1d(f, X, j, bins=20):
    """First-order ALE for column j of design matrix X (numpy), model f(X)->log k."""
    x = X[:, j]
    edges = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return None
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    eff = np.zeros(len(edges) - 1); cnt = np.zeros(len(edges) - 1)
    for b in range(len(edges) - 1):
        m = idx == b
        if not m.any():
            continue
        lo, hi = X[m].copy(), X[m].copy()
        lo[:, j], hi[:, j] = edges[b], edges[b + 1]
        eff[b] = np.mean(f(hi) - f(lo)); cnt[b] = m.sum()
    ale = np.concatenate([[0], np.cumsum(eff)])
    centers = ale - np.sum(((ale[1:] + ale[:-1]) / 2) * cnt) / cnt.sum()
    return pd.DataFrame(dict(x=edges, ale_logk=centers))


if __name__ == "__main__":
    t0 = time.time()
    d = pd.read_csv("data/data_filtered.csv")
    out = {}

    # ---------------- final models on the whole filtered dataset ----------------
    ens_np = MeanEnsemble([PhysGBM(delta=True, feats="phys_nophase", seed=0, max_depth=4),
                           PhysGPR("phys_nophase", seed=0), PINN("phys_nophase", seed=0)]).fit(d)
    ens = MeanEnsemble([PhysGBM(delta=True, seed=0, max_depth=4), PhysGPR("phys", seed=0), PINN("phys", seed=0),
                        PhysGBM(target="logrho", monotone=True, seed=0)]).fit(d)
    pickle.dump(dict(ens_np=ens_np, ens=ens), open("results/final_models.pkl", "wb"))
    print("final models fitted", round(time.time() - t0), "s", flush=True)

    # ---------------- 6. confounding check of the Pearson analysis ----------------
    def partial_r(a, b, ctrl):
        A = np.column_stack([np.ones(len(a))] + ctrl)
        ra = a - A @ np.linalg.lstsq(A, a, rcond=None)[0]
        rb = b - A @ np.linalg.lstsq(A, b, rcond=None)[0]
        return stats.pearsonr(ra, rb)
    conf = {}
    for dn in ["raw", "curated"]:
        dd = pd.read_csv(f"data/data_{dn}.csv")
        r0 = stats.pearsonr(dd.ph_BCC, dd.k)
        r1 = partial_r(dd.ph_BCC.values, dd.k.values, [dd["T"].values])
        r2 = partial_r(dd.ph_BCC.values, dd.k.values, [dd["T"].values] + [dd[e].values for e in SOL])
        conf[dn] = dict(pearson_BCC_k=r0[0], partial_given_T=r1[0], p_given_T=r1[1],
                        partial_given_T_comp=r2[0], p_given_T_comp=r2[1], pearson_T_BCC=stats.pearsonr(dd["T"], dd.ph_BCC)[0],
                        pearson_T_k=stats.pearsonr(dd["T"], dd.k)[0])
    out["confounding"] = conf
    print("confounding", json.dumps(conf, indent=1), flush=True)

    # ---------------- 1. exact Shapley values of ENS-np over design variables ----------------
    U_rows = d[d.U >= 50].reset_index(drop=True)
    Zall = np.column_stack([U_rows["T"].values] + [U_rows[e].values for e in SOL])
    fz = lambda Z: np.log(ens_np.predict(frame_from_design(Z)))
    rng = np.random.default_rng(0)
    bg = shap.kmeans(Zall, 40).data
    expl = shap.explainers.Exact(fz, shap.maskers.Independent(bg, max_samples=40))
    sel = rng.choice(len(Zall), size=min(320, len(Zall)), replace=False)
    sv = expl(Zall[sel])
    shap_np = pd.DataFrame(sv.values, columns=["T"] + SOL)
    shap_np["base"] = sv.base_values
    for c, v in zip(["T"] + SOL, Zall[sel].T):
        shap_np[f"val_{c}"] = v
    shap_np["system"] = U_rows.system.values[sel]
    shap_np.to_csv("results/xai_shap_ensnp.csv", index=False)
    print("exact SHAP (ENS-np) done", round(time.time() - t0), "s; mean|SHAP| (log k):",
          shap_np[["T"] + SOL].abs().mean().round(4).to_dict(), flush=True)

    # ---------------- 2. TreeSHAP on descriptor-level XGBoost(log k), all data ----------------
    X = tree_X(d, "phys")
    xg = xgb.XGBRegressor(n_estimators=800, learning_rate=0.03, max_depth=5, subsample=0.8, colsample_bytree=0.8,
                          min_child_weight=2, random_state=0, n_jobs=2).fit(X.values, np.log(d.k.values))
    te = shap.TreeExplainer(xg)
    tsv = te.shap_values(X.values)
    tint = te.shap_interaction_values(X.values)
    cols = list(X.columns)
    pair_cols = [c for c in cols if c.startswith("xx_")]
    elem_cols = [c for c in cols if c.startswith("mean_") or c.startswith("dev_")]
    fam = dict(FAMILY)
    fam["Pair products x_i x_j"] = pair_cols
    fam["Elemental descriptors (VEC, chi, f-electrons, ...)"] = elem_cols
    imp = pd.Series(np.abs(tsv).mean(0), index=cols).sort_values(ascending=False)
    fam_imp = {f: float(np.abs(tsv[:, [cols.index(c) for c in cs if c in cols]].sum(1)).mean()) for f, cs in fam.items()}
    inter = np.abs(tint).mean(0); np.fill_diagonal(inter, 0)
    iu = np.triu_indices(len(cols), 1)
    top_int = sorted([(inter[i, j] * 2, cols[i], cols[j]) for i, j in zip(*iu)], reverse=True)[:15]
    pd.DataFrame(tsv, columns=cols).to_csv("results/xai_treeshap_values.csv", index=False)
    X.to_csv("results/xai_treeshap_X.csv", index=False)
    imp.to_csv("results/xai_treeshap_importance.csv")
    out["treeshap_family_importance"] = fam_imp
    out["treeshap_top_interactions"] = [dict(strength=float(s), a=a, b=b) for s, a, b in top_int]
    print("TreeSHAP family importance", {k: round(v, 4) for k, v in fam_imp.items()}, flush=True)
    print("top interactions", [(round(s, 4), a, b) for s, a, b in top_int[:8]], flush=True)

    # ---------------- 3. ALE curves (ENS-np) ----------------
    ale = {}
    for j, c in enumerate(["T"] + SOL):
        sub = Zall if c == "T" else Zall[Zall[:, j] > 0] if (Zall[:, j] > 0).sum() > 30 else Zall
        a = ale_1d(fz, sub, j, bins=15)
        if a is not None:
            ale[c] = a
            a.to_csv(f"results/xai_ale_{c}.csv", index=False)
    print("ALE done", round(time.time() - t0), "s", flush=True)

    # ---------------- 4a. bootstrapped physics-model parameters ----------------
    boots = []
    for b in range(60):
        ib = rng.integers(0, len(d), len(d))
        pb = PhysicsBaseline(use_phases=True).fit(d.iloc[ib].reset_index(drop=True), d.k.values[ib])
        boots.append(pb.params())
    B = pd.DataFrame(boots)
    pb_full = PhysicsBaseline(use_phases=True).fit(d, d.k.values).params()
    par = pd.DataFrame(dict(estimate=pd.Series(pb_full), ci_lo=B.quantile(0.05), ci_hi=B.quantile(0.95)))
    par.to_csv("results/xai_physics_params.csv")
    print(par.loc[[i for i in par.index if i.startswith(("W_", "P_", "rho_sat"))]].round(1).to_string(), flush=True)

    # ---------------- 4b. PINN electron/phonon decomposition along binaries ----------------
    pinn_np = ens_np.members[2]
    rows = []
    for X_ in ["Mo", "Nb", "Zr", "Pu"]:
        for T in [673.0, 1073.0, 1273.0]:
            xs = np.linspace(0, 40 if X_ != "Pu" else 30, 41)
            Z = np.column_stack([np.full_like(xs, T)] + [xs if e == X_ else 0 * xs for e in SOL])
            k, aux = pinn_np.predict(frame_from_design(Z), return_aux=True)
            for i, x in enumerate(xs):
                rows.append(dict(solute=X_, T=T, x=x, k=k[i], k_e=aux["k_e"][i], k_ph=aux["k_ph"][i],
                                 rho_intr=aux["rho_intr"][i], rho_exc=aux["rho_exc"][i], rho=aux["rho"][i],
                                 W0=aux["W0"][i]))
    pd.DataFrame(rows).to_csv("results/xai_pinn_decomposition.csv", index=False)
    out["pinn_element_params"] = {k: {e: float(v) for e, v in dv.items()} for k, dv in pinn_np.element_params().items()}
    out["pinn_noise_exp_calc"] = [float(v) for v in pinn_np.noise_levels()]

    # ---------------- 5. symbolic distillation of ENS-np (U-rich gamma region) ----------------
    n = 4000
    T = rng.uniform(950, 1400, n)
    S = rng.dirichlet(np.ones(5), n)[:, :4] * rng.uniform(0, 30, n)[:, None]   # total solute 0-30 at.%
    S[:, 3] = np.where(rng.random(n) < 0.7, 0, S[:, 3])                        # Pu in 30 % of samples
    Z = np.column_stack([T, S])
    y = np.log(L0 * T / ens_np.predict(frame_from_design(Z)) * 1e8)              # ln rho_eff (uOhm cm)
    xs = S / 100.0; tau = T / 1000.0
    lib = {"1": np.ones(n), "tau": tau, "tau^2": tau ** 2}
    for i, e in enumerate(SOL):
        lib[f"x{e}"] = xs[:, i]; lib[f"x{e}*tau"] = xs[:, i] * tau; lib[f"x{e}^2"] = xs[:, i] ** 2
    for i in range(4):
        for j in range(i + 1, 4):
            lib[f"x{SOL[i]}*x{SOL[j]}"] = xs[:, i] * xs[:, j]
    L = pd.DataFrame(lib)
    las = LassoCV(cv=5, fit_intercept=False, alphas=60, max_iter=50000).fit(L.values, y)
    keep = np.abs(las.coef_) > 1e-4
    ols = LinearRegression(fit_intercept=False).fit(L.values[:, keep], y)   # debiased refit on selected terms
    coef = pd.Series(ols.coef_, index=L.columns[keep])
    r2_fit = 1 - np.var(y - ols.predict(L.values[:, keep])) / np.var(y)
    # accuracy of the distilled equation against real data in its domain
    dom = d[(d.U >= 70) & (d["T"] >= 950) & (d["T"] <= 1400) & (d.ph_BCC + d.ph_gMo > 0.99)]
    xd = dom[SOL].values / 100.0; td = dom["T"].values / 1000.0
    Ld = {"1": np.ones(len(dom)), "tau": td, "tau^2": td ** 2}
    for i, e in enumerate(SOL):
        Ld[f"x{e}"] = xd[:, i]; Ld[f"x{e}*tau"] = xd[:, i] * td; Ld[f"x{e}^2"] = xd[:, i] ** 2
    for i in range(4):
        for j in range(i + 1, 4):
            Ld[f"x{SOL[i]}*x{SOL[j]}"] = xd[:, i] * xd[:, j]
    Ld = pd.DataFrame(Ld)[coef.index]
    k_eq = L0 * dom["T"].values / (np.exp(Ld.values @ coef.values) * 1e-8)
    out["distilled_equation"] = dict(coefficients=coef.to_dict(), r2_vs_ensemble=float(r2_fit),
                                     n_terms=int(keep.sum()), data_domain_n=int(len(dom)),
                                     data_RMSE=float(np.sqrt(np.mean((k_eq - dom.k.values) ** 2))),
                                     data_MAE=float(np.mean(np.abs(k_eq - dom.k.values))))
    print("distilled equation", json.dumps(out["distilled_equation"], indent=1), flush=True)
    json.dump(out, open("results/xai_summary.json", "w"), indent=1, default=float)
    print("done", round(time.time() - t0), "s")
