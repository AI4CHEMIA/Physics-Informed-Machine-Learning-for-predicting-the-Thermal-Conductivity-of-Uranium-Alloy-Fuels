"""Design-space exploration with the deployable (CALPHAD-free) physics-informed ensemble ENS-np.
 - re-evaluation of the paper's high-k candidates (Fig. 9/10) with calibrated 90 % intervals and an
   applicability-domain (AD) flag
 - k(T) and k(x) maps for binaries and U-X-Y ternary sections at fuel-relevant temperatures
"""
import _bootstrap  # noqa: F401  (repo root as cwd, src/ on sys.path)
import json, pickle
import numpy as np
import pandas as pd
from explain import frame_from_design, SOL
from features import ELEM

S0 = 0.01


def ens_predict(ens, df, gamma=False):
    """gamma=True: single-phase gamma (bcc) field assumed for the phase-aware design ensemble ENS-g."""
    if gamma:
        df = df.copy(); df["ph_BCC"] = 1.0
    k, P = ens.predict(df, return_members=True)
    L = np.log(P)
    return np.exp(L.mean(1)), L.std(1), P


def applicability(df_design, d):
    """distance (max-norm, at.%) to the nearest training composition; flags extrapolations."""
    C = d[SOL].values
    out = []
    for _, r in df_design.iterrows():
        dist = np.abs(C - r[SOL].values[None].astype(float)).max(1).min()
        n_sol = int((r[SOL].values.astype(float) > 0.5).sum())
        flag = []
        if n_sol >= 2:
            flag.append("multicomponent (no ternary data)")
        if r["Pu"] > 10.5:
            flag.append("Pu > 9.8 at.% (max in data)")
        if dist > 6:
            flag.append(f"{dist:.0f} at.% from nearest alloy")
        out.append(dict(nearest_dist_at=dist, AD_flag="; ".join(flag) if flag else "inside"))
    return pd.DataFrame(out)


PAPER_CANDIDATES = [  # (label, Mo, Nb, Zr, Pu, T, paper predicted k from Fig. 9)
    ("U-6Nb", 0, 6, 0, 0, 973, 40.3), ("U-6Zr", 0, 0, 6, 0, 1073, 42.8), ("U-4Nb-2Zr", 0, 4, 2, 0, 1073, 43.1),
    ("U-4Nb", 0, 4, 0, 0, 1173, 46.7), ("U-2Nb-2Zr", 0, 2, 2, 0, 1173, 46.6),
    ("U-29Pu", 0, 0, 0, 29, 1273, 51.9), ("U-27Pu-2Zr", 0, 0, 2, 27, 1273, 51.1), ("U-4Zr", 0, 0, 4, 0, 1273, 49.7),
    ("U-2Mo-2Nb", 2, 2, 0, 0, 1273, 49.1), ("U-2Mo-2Zr", 2, 0, 2, 0, 1273, 48.9)]

if __name__ == "__main__":
    d = pd.read_csv("data/data_filtered.csv")
    from models import MeanEnsemble
    M = pickle.load(open("results/final_models.pkl", "rb"))
    ens_np = M["ens_np"]
    ens = MeanEnsemble([M["ens"].members[i] for i in (0, 2, 3)])     # ENS-g = XGB-D, PINN, XGB-mono
    UQ = json.load(open("results/uq_summary.json"))
    q90, q90_np = UQ["ENS-g_q_design"]["0.9"], UQ["ENS-np_q_design"]["0.9"]
    out = {"q90_ENSg": q90, "q90_ENSnp": q90_np}

    # ---- paper candidates ----
    Z = np.array([[T, mo, nb, zr, pu] for (_, mo, nb, zr, pu, T, _) in PAPER_CANDIDATES], float)
    df = frame_from_design(Z)
    k, sd, P = ens_predict(ens, df, gamma=True)
    half = q90 * np.maximum(sd, S0)
    kn, sdn, Pn = ens_predict(ens_np, df)
    halfn = q90_np * np.maximum(sdn, S0)
    kU, _, _ = ens_predict(ens, frame_from_design(np.column_stack([Z[:, 0], np.zeros((len(Z), 4))])), gamma=True)
    tab = pd.DataFrame([dict(alloy=c[0], T=c[5], k_paper=c[6]) for c in PAPER_CANDIDATES])
    tab["k_ENSg"] = k; tab["lo90"] = k * np.exp(-half); tab["hi90"] = k * np.exp(half)
    tab["k_ENSnp"] = kn; tab["lo90_np"] = kn * np.exp(-halfn); tab["hi90_np"] = kn * np.exp(halfn)
    tab["k_pure_gammaU_same_T"] = kU
    tab["gamma_assumption_valid"] = tab["T"] >= 1073
    for j, nm in enumerate(["XGB-D", "PINN", "XGB-mono"]):
        tab[nm] = P[:, j]
    tab = pd.concat([tab, applicability(df, d)], axis=1)
    tab.to_csv("results/design_paper_candidates.csv", index=False)
    print(tab.round(2).to_string(index=False))

    # ---- Fig. 10 analogue: k(T) 900-1500 K for the paper's five alloys + reference ----
    rows = []
    for lab, mo, nb, zr, pu in [("U", 0, 0, 0, 0), ("U-4Nb", 0, 4, 0, 0), ("U-4Zr", 0, 0, 4, 0), ("U-2Mo-2Zr", 2, 0, 2, 0),
                                ("U-29Pu", 0, 0, 0, 29), ("U-27Pu-2Zr", 0, 0, 2, 27), ("U-10Pu", 0, 0, 0, 10),
                                ("U-10Zr", 0, 0, 10, 0), ("U-10Mo", 10, 0, 0, 0)]:
        Ts = np.arange(1075, 1401, 25.0)
        Zc = np.column_stack([Ts, np.full_like(Ts, mo), np.full_like(Ts, nb), np.full_like(Ts, zr), np.full_like(Ts, pu)])
        kk, ss, _ = ens_predict(ens, frame_from_design(Zc), gamma=True)
        for t, a, b in zip(Ts, kk, ss):
            rows.append(dict(alloy=lab, T=t, k=a, lo90=a * np.exp(-q90 * max(b, S0)), hi90=a * np.exp(q90 * max(b, S0))))
    pd.DataFrame(rows).to_csv("results/design_kT_curves.csv", index=False)

    # ---- binary composition scans ----
    rows = []
    for X in SOL:
        xmax = 30 if X != "Pu" else 30
        for T in [673, 873, 1073, 1273]:
            xs = np.linspace(0, xmax, 61)
            Zc = np.column_stack([np.full_like(xs, T)] + [xs if e == X else 0 * xs for e in SOL])
            kk, ss, _ = ens_predict(ens_np, frame_from_design(Zc))
            for x, a, b in zip(xs, kk, ss):
                rows.append(dict(model="ENS-np", solute=X, T=T, x=x, k=a, sd_log=b))
            if T >= 1073:
                kk, ss, _ = ens_predict(ens, frame_from_design(Zc), gamma=True)
                for x, a, b in zip(xs, kk, ss):
                    rows.append(dict(model="ENS-g", solute=X, T=T, x=x, k=a, sd_log=b))
    pd.DataFrame(rows).to_csv("results/design_binary_scans.csv", index=False)

    # ---- ternary sections U-X-Y at 973/1073/1273 K ----
    rows = []
    g = np.linspace(0, 20, 41)
    for (X, Y) in [("Mo", "Zr"), ("Nb", "Zr"), ("Mo", "Nb")]:
        for T in [1073, 1273]:
            xx, yy = np.meshgrid(g, g)
            Zc = np.column_stack([np.full(xx.size, T)] + [xx.ravel() if e == X else yy.ravel() if e == Y else 0 * xx.ravel() for e in SOL])
            kk, ss, _ = ens_predict(ens, frame_from_design(Zc), gamma=True)
            for a, b, kv, sv in zip(xx.ravel(), yy.ravel(), kk, ss):
                rows.append(dict(X=X, Y=Y, T=T, x=a, y=b, k=kv, sd_log=sv))
    tern = pd.DataFrame(rows); tern.to_csv("results/design_ternary_maps.csv", index=False)

    # ---- simple screening: best k at given total solute content (gamma stabilization needs solute) ----
    scr = []
    for T in [1073, 1173, 1273]:
        for tot in [4, 6, 8, 10]:
            best = []
            for a in np.arange(0, tot + 0.01, 1.0):          # Mo
                for b in np.arange(0, tot - a + 0.01, 1.0):  # Nb
                    c = tot - a - b                        # Zr
                    best.append([T, a, b, c, 0.0])
            Zc = np.array(best)
            kk, ss, _ = ens_predict(ens, frame_from_design(Zc), gamma=True)
            i = np.argmax(kk)
            scr.append(dict(T=T, total_solute=tot, best_Mo=Zc[i, 1], best_Nb=Zc[i, 2], best_Zr=Zc[i, 3], k_best=kk[i],
                            k_worst=kk.min(), sd_log=ss[i]))
    pd.DataFrame(scr).to_csv("results/design_screening.csv", index=False)
    print(pd.DataFrame(scr).round(2).to_string(index=False))
    pen = []
    for T in np.arange(1075, 1401, 25.0):
        Z0 = np.array([[T, 0, 0, 0, 0]], float)
        for X in SOL:
            Z5 = np.array([[T] + [5.0 if e == X else 0 for e in SOL]], float)
            for nm, model, gam in [("ENS-g", ens, True), ("ENS-np", ens_np, False)]:
                _, _, P0 = ens_predict(model, frame_from_design(Z0), gamma=gam)
                _, _, P5 = ens_predict(model, frame_from_design(Z5), gamma=gam)
                per = (np.log(P5[0]) - np.log(P0[0])) / 5.0 * 100        # % of k per at.%, each member
                pen.append(dict(model=nm, solute=X, T=T, pct_per_at=per.mean(), lo=per.min(), hi=per.max()))
    pd.DataFrame(pen).to_csv("results/design_solute_penalty.csv", index=False)
    P = pd.DataFrame(pen)
    print(P[P["T"].isin([1100, 1200, 1300, 1400])].pivot_table(index=["model", "solute"], columns="T", values="pct_per_at").round(2))
    json.dump(out, open("results/design_summary.json", "w"), indent=1)
