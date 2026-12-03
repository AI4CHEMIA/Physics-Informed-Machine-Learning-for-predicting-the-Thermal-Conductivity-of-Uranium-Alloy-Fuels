"""Completes explain.py: TreeSHAP family/interaction summary, confounding, the symbolic distillation and the
resistivity budget of the physics prior (re-using the pickled final models and the CSVs already written)."""
import _bootstrap  # noqa: F401  (repo root as cwd, src/ on sys.path)
import json, pickle
import numpy as np, pandas as pd, shap, xgboost as xgb
from scipy import stats
from sklearn.linear_model import LassoCV, LinearRegression
import models
from models import tree_X
from explain import frame_from_design, SOL, FAMILY
from features import ELEM, PH, L0, PAIRS
import os
d = pd.read_csv("data/data_filtered.csv")
out = json.load(open("results/xai_summary.json")) if os.path.exists("results/xai_summary.json") else {}   # keys of explain.py
M = pickle.load(open("results/final_models.pkl", "rb")); ens_np = M["ens_np"]
# confounding
def partial_r(a, b, ctrl):
    A = np.column_stack([np.ones(len(a))] + ctrl)
    ra = a - A @ np.linalg.lstsq(A, a, rcond=None)[0]; rb = b - A @ np.linalg.lstsq(A, b, rcond=None)[0]
    return stats.pearsonr(ra, rb)
conf = {}
for dn in ["raw", "curated"]:
    dd = pd.read_csv(f"data/data_{dn}.csv")
    r0 = stats.pearsonr(dd.ph_BCC, dd.k); r1 = partial_r(dd.ph_BCC.values, dd.k.values, [dd["T"].values])
    r2 = partial_r(dd.ph_BCC.values, dd.k.values, [dd["T"].values] + [dd[e].values for e in SOL])
    conf[dn] = dict(pearson_BCC_k=r0[0], partial_given_T=r1[0], partial_given_T_comp=r2[0], p_given_T_comp=r2[1])
out["confounding"] = conf
# TreeSHAP summary
X = tree_X(d, "phys")
xg = xgb.XGBRegressor(n_estimators=800, learning_rate=0.03, max_depth=5, subsample=0.8, colsample_bytree=0.8,
                      min_child_weight=2, random_state=0, n_jobs=2).fit(X.values, np.log(d.k.values))
te = shap.TreeExplainer(xg); tsv = te.shap_values(X.values); tint = te.shap_interaction_values(X.values)
cols = list(X.columns)
fam = dict(FAMILY)
fam["Pair products x_i x_j"] = [c for c in cols if c.startswith("xx_")]
fam["Elemental descriptors (VEC, chi, f-electrons, ...)"] = [c for c in cols if c.startswith(("mean_", "dev_"))]
out["treeshap_family_importance"] = {f: float(np.abs(tsv[:, [cols.index(c) for c in cs if c in cols]].sum(1)).mean())
                                     for f, cs in fam.items()}
chem = [c for f in ["Composition", "Disorder (Nordheim/Klemens/size)", "Pair products x_i x_j",
                    "Elemental descriptors (VEC, chi, f-electrons, ...)"] for c in fam[f] if c in cols]
out["treeshap_chemistry_combined"] = float(np.abs(tsv[:, [cols.index(c) for c in chem]].sum(1)).mean())
inter = np.abs(tint).mean(0); np.fill_diagonal(inter, 0); iu = np.triu_indices(len(cols), 1)
out["treeshap_top_interactions"] = [dict(strength=float(2 * inter[i, j]), a=cols[i], b=cols[j])
                                    for i, j in sorted(zip(*iu), key=lambda t: -inter[t])[:12]]
out["treeshap_model_insample_R2"] = float(1 - np.var(np.log(d.k.values) - xg.predict(X.values)) / np.var(np.log(d.k.values)))
# PINN parameters
p = ens_np.members[2]
out["pinn_element_params"] = {k: {e: float(v) for e, v in dv.items()} for k, dv in p.element_params().items()}
out["pinn_noise_exp_calc"] = [float(v) for v in p.noise_levels()]
# symbolic distillation of ENS-np, U-rich gamma region
rng = np.random.default_rng(0); n = 4000
T = rng.uniform(950, 1400, n)
S = rng.dirichlet(np.ones(5), n)[:, :4] * rng.uniform(0, 30, n)[:, None]
S[:, 3] = np.where(rng.random(n) < 0.7, 0, S[:, 3])
y = np.log(L0 * T / ens_np.predict(frame_from_design(np.column_stack([T, S]))) * 1e8)
def library(xs, tau):
    lib = {"1": np.ones(len(tau)), "tau": tau, "tau^2": tau ** 2}
    for i, e in enumerate(SOL):
        lib[f"x{e}"] = xs[:, i]; lib[f"x{e}*tau"] = xs[:, i] * tau; lib[f"x{e}^2"] = xs[:, i] ** 2
    for i in range(4):
        for j in range(i + 1, 4):
            lib[f"x{SOL[i]}*x{SOL[j]}"] = xs[:, i] * xs[:, j]
    return pd.DataFrame(lib)
L = library(S / 100, T / 1000)
from sklearn.linear_model import LassoLarsIC
Lz = L.drop(columns="1"); mu_, sd_ = Lz.mean(), Lz.std()
las = LassoLarsIC(criterion="bic").fit(((Lz - mu_) / sd_).values, y)
keep_z = np.abs(las.coef_) > 1e-6
# prune to the strongest terms (parsimony) while keeping R2 >= 0.99 of the full sparse fit
order = np.argsort(-np.abs(las.coef_ * keep_z))
full_r2 = 1 - np.var(y - las.predict(((Lz - mu_) / sd_).values)) / np.var(y)
chosen = []
for j in order[:keep_z.sum()]:
    chosen.append(j)
    cols_ = ["1"] + list(Lz.columns[chosen])
    o = LinearRegression(fit_intercept=False).fit(L[cols_].values, y)
    if 1 - np.var(y - o.predict(L[cols_].values)) / np.var(y) >= 0.99 * full_r2 and len(chosen) >= 4:
        break
keep = L.columns.isin(["1"] + list(Lz.columns[chosen]))
ols = LinearRegression(fit_intercept=False).fit(L.values[:, keep], y)
coef = pd.Series(ols.coef_, index=L.columns[keep])
r2 = 1 - np.var(y - ols.predict(L.values[:, keep])) / np.var(y)
dom = d[(d.U >= 70) & (d["T"] >= 950) & (d["T"] <= 1400) & (d.ph_BCC + d.ph_gMo > 0.99)]
Ld = library(dom[SOL].values / 100, dom["T"].values / 1000)[coef.index]
k_eq = L0 * dom["T"].values / (np.exp(Ld.values @ coef.values) * 1e-8)
k_ens = ens_np.predict(dom.reset_index(drop=True))
out["distilled_equation"] = dict(coefficients=coef.round(5).to_dict(), r2_vs_ensemble=float(r2), n_terms=int(keep.sum()),
    bic_full_terms=int(keep_z.sum()), bic_full_r2=float(full_r2),
    data_domain_n=int(len(dom)), data_RMSE=float(np.sqrt(np.mean((k_eq - dom.k.values) ** 2))),
    data_MAE=float(np.mean(np.abs(k_eq - dom.k.values))), ens_insample_MAE_same_points=float(np.mean(np.abs(k_ens - dom.k.values))))


# ---------------- resistivity budget of the physics prior (Eq. 3, whole filtered dataset, phase-aware) ----------------
from physics import PhysicsBaseline
pbf = PhysicsBaseline(use_phases=True).fit(d, d.k.values)
U_MATRIX = ["ph_BCC", "ph_aU", "ph_beta"]            # phase terms of the U matrix, counted with its intrinsic part


def second_phase_fraction(X, x, T, phase, window=30.0):
    """Fraction of the second phase of a U-X binary at (x at.%, T): straight line (lever rule with terminal
    solubility) through the CALPHAD fractions stored with the filtered two-phase records within +-window K."""
    others = [e for e in SOL if e != X]
    b = d[(d[others].sum(axis=1) < 0.5) & (d[X] > 0) & ((d["T"] - T).abs() <= window) & (d[phase] > 0) & (d.ph_aU > 0)]
    slope, icpt = np.polyfit(b[X].values, b[phase].values, 1)
    return float(np.clip(icpt + slope * x, 0, 1))


def budget_row(label, X, x, T, phases):
    row = {e: 0.0 for e in ELEM} | {p: 0.0 for p in PH} | {"T": T}
    row["U"] = 100.0 - x
    if X:
        row[X] = x
    row.update(phases)
    df1 = pd.DataFrame([row])
    th, sl = pbf.theta, pbf.slices
    xx, tau = df1[ELEM].values[0] / 100.0, T / 1000.0
    intr = xx * (th[sl["a"]] + th[sl["b"]] * tau + th[sl["d"]] * tau ** 2)
    P = dict(zip(PH, th[sl["P"]]))
    iU, iX = ELEM.index("U"), (ELEM.index(X) if X else None)
    nord = 0.0
    if X:
        n = PAIRS.index(("U", X))
        nord = xx[iU] * xx[iX] * th[sl["W"]][n] * (1 + th[sl["V"]][n] * (xx[iU] - xx[iX]))
    return dict(label=label, intr_U=intr[iU] + sum(phases.get(p, 0) * P[p] for p in U_MATRIX),
                intr_X=(intr[iX] if X else 0.0), nordheim=nord,
                phase=sum(v * P[p] for p, v in phases.items() if p not in U_MATRIX), k=float(pbf.predict(df1)[0]))


rows = [budget_row("U, 1073 K (\u03b3)", None, 0.0, 1073.0, {"ph_BCC": 1.0})]
for X in ("Mo", "Nb", "Zr", "Pu"):
    rows.append(budget_row(f"U-10{X}, 1073 K (\u03b3)", X, 10.0, 1073.0, {"ph_BCC": 1.0}))
fd = second_phase_fraction("Zr", 10.0, 673.0, "ph_delta")
rows.append(budget_row("U-10Zr, 673 K (\u03b1+\u03b4)", "Zr", 10.0, 673.0, {"ph_aU": 1 - fd, "ph_delta": fd}))
fg = second_phase_fraction("Mo", 10.0, 673.0, "ph_gp")
rows.append(budget_row("U-10Mo, 673 K (\u03b1+\u03b3')", "Mo", 10.0, 673.0, {"ph_aU": 1 - fg, "ph_gp": fg}))
pd.DataFrame(rows).to_csv("results/xai_resistivity_budget.csv", index=False)
out["resistivity_budget_second_phase_fraction"] = {"U-10Zr 673 K delta": fd, "U-10Mo 673 K gamma'": fg}
json.dump(out, open("results/xai_summary.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k != "treeshap_top_interactions"}, indent=1, default=float))
print(out["treeshap_top_interactions"][:6])
