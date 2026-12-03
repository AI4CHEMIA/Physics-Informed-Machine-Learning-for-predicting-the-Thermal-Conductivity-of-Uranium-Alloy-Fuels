"""Supplementary figures (Figure_S1 ... S10) and the graphical abstract: vector PDF + 600-dpi PNG in figures/.
The main-text figures are drawn by figures_main.py.
Figures are drawn 12-12.6 in wide with 12-pt base text so that, reduced to the 190-mm double-column width of
the journal, text is ~7.5 pt. Palette: categorical slots in fixed order, single-hue blue ramp for magnitude,
blue<->red diverging with a neutral gray midpoint, hairline solid grids."""
import _bootstrap  # noqa: F401  (repo root as cwd, src/ on sys.path)
import json, pickle, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

SURF, INK, INK2, MUTED, GRID, AXIS = "#ffffff", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
C1, C2, C3, C4, C5, C6, C7, C8 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"
OTHER = "#b5b3ab"
SEQ = LinearSegmentedColormap.from_list("seq", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div", ["#184f95", "#3987e5", "#9ec5f4", "#f0efec", "#f3a3a2", "#e34948", "#a32524"])
from plotstyle import use_roboto
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                     "font.size": 12, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 12.5, "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 10.5, "axes.titlecolor": INK,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
                     "axes.axisbelow": True, "legend.frameon": False, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 2})
use_roboto()
FIG = "figures"
os.makedirs(FIG, exist_ok=True)


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(f"{FIG}/{name}.png", dpi=600, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def sys_color(s):
    return {"U-Zr": C1, "U-Mo": C2, "U-Nb": C3}.get(s, OTHER)


def fig_audit():
    raw = pd.read_csv("data/data_raw.csv")
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    # (a) duplicated 'U-10Nb' calculated series: block 1 (U-Nb) vs block 2 (labeled U-Nb, really U-Mo)
    a = ax[0]
    b1 = raw[(raw.row_id.between(550, 560))]; b2 = raw[(raw.row_id.between(684, 694))]
    e = raw[(raw.row_id.between(75, 78))]
    a.plot(b1["T"], b1.k, "-o", color=C1, ms=4, label="calc. 'U-10Nb', rows 550-560 (α-U + bcc)")
    a.plot(b2["T"], b2.k, "-o", color=C2, ms=4, label="calc. 'U-10Nb', rows 684-694 (α-U + γ'=U₂Mo)")
    a.plot(e["T"], e.k, "s", color=INK, ms=5, label="experiment U-11Mo (α-U + γ')")
    a.set_title("(a) Two calculated series labeled U-10Nb"); a.set_xlabel("T (K)"); a.set_ylabel("k (W m$^{-1}$ K$^{-1}$)")
    a.set_ylim(17, 63); a.legend(fontsize=9.2, loc="upper left")
    # (b) 'pure Nb' endpoint of block 2 vs experimental Nb and Mo
    a = ax[1]
    nb_e = raw[(raw.Nb == 100) & (raw.dtype == "Experiment")]; mo_e = raw[(raw.Mo == 100) & (raw.dtype == "Experiment")]
    nb_c1 = raw[raw.row_id.between(670, 683)]; nb_c2 = raw[raw.row_id.between(789, 802)]
    a.plot(mo_e["T"], mo_e.k, "-", color=C2, label="experiment pure Mo")
    a.plot(nb_e["T"], nb_e.k, "-", color=C1, label="experiment pure Nb")
    a.plot(nb_c1["T"], nb_c1.k, "o", color=C1, ms=4, mfc=SURF, mew=1.5, label="calc. 'Nb', rows 670-683")
    a.plot(nb_c2["T"], nb_c2.k, "o", color=C2, ms=4, mfc=SURF, mew=1.5, label="calc. 'Nb', rows 789-802")
    a.set_xlim(200, 2800); a.set_title("(b) End member of the suspect block matches Mo"); a.set_xlabel("T (K)")
    a.legend(fontsize=10.2)
    # (c) typos detected by intra-series physics fits
    a = ax[2]
    s1 = raw[(raw.U == 65) & (raw.Zr == 35)]; s2 = raw[(raw.Nb.round(2) == 98.98)]
    a.plot(s1["T"], s1.k, "-o", color=C1, ms=4, label="U-35Zr (exp.)")
    a.plot(s2["T"], s2.k, "-o", color=C3, ms=4, label="Nb-1Zr (exp.)")
    for _, r in raw[raw.row_id.isin([131, 355])].iterrows():
        a.plot(r["T"], r.k, "o", ms=11, mfc="none", mec=C8, mew=2)
        a.annotate(f"k = {r.k:g}", (r["T"], r.k), xytext=(10, -4), textcoords="offset points", color=INK, fontsize=11.6)
    a.set_yscale("log"); a.set_yticks([10, 20, 40, 80, 160], ["10", "20", "40", "80", "160"]); a.minorticks_off()
    a.set_title("(c) Suspected transcription errors"); a.set_xlabel("T (K)"); a.legend(fontsize=10.2, loc="lower right")
    fig.tight_layout(); save(fig, "Figure_S1_audit")


def fig_shap():
    S = pd.read_csv("results/xai_shap_ensnp.csv")
    feats = ["T", "Zr", "Mo", "Nb", "Pu"]
    order = sorted(feats, key=lambda f: -S[f].abs().mean())
    fig = plt.figure(figsize=(12, 7.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1])
    a = fig.add_subplot(gs[0, 0])
    rng = np.random.default_rng(0)
    for i, f in enumerate(order):
        v = S[f].values * 100     # % change in k (log-k units x100)
        x = S[f"val_{f}"].values
        c = (x - x.min()) / (np.ptp(x) + 1e-9)
        a.scatter(v, i + rng.uniform(-0.28, 0.28, len(v)), c=c, cmap=SEQ, s=9, edgecolor="none")
    a.axvline(0, color=AXIS, lw=1); a.set_yticks(range(len(order)), [f"{f}" + (" (K)" if f == "T" else " (at.%)") for f in order])
    a.invert_yaxis(); a.set_xlabel("SHAP value (% change in k)"); a.set_title("(a) Exact SHAP, ENS-np (color = feature value)")
    a.grid(axis="y", visible=False)
    for j, f in enumerate(["T", "Zr", "Mo", "Nb"]):
        ax = fig.add_subplot(gs[(j + 1) // 3, (j + 1) % 3])
        x = S[f"val_{f}"].values; v = S[f].values * 100
        m = (x > 0) if f != "T" else np.ones(len(x), bool)
        sc = ax.scatter(x[m], v[m], c=S["val_T"].values[m], cmap=SEQ, s=12, edgecolor="none")
        ax.axhline(0, color=AXIS, lw=1)
        ax.set_xlabel(f + (" (K)" if f == "T" else " (at.%)")); ax.set_ylabel("SHAP (% k)")
        ax.set_title(f"({'bcde'[j]}) SHAP dependence: {f} (color = T)")
    ax = fig.add_subplot(gs[1, 2])
    pen = pd.read_csv("results/design_solute_penalty.csv"); pen = pen[pen.model == "ENS-g"]
    for X, c in [("Zr", C1), ("Mo", C2), ("Nb", C3), ("Pu", C7)]:
        p = pen[pen.solute == X]
        ax.plot(p["T"], p.pct_per_at, "--" if X == "Pu" else "-", color=c, label=X + (" (extrap.)" if X == "Pu" else ""))
        if X != "Pu":
            ax.fill_between(p["T"], p.lo, p.hi, color=c, alpha=0.10, lw=0)
    ax.axhline(0, color=AXIS, lw=1); ax.legend(fontsize=10.9, ncol=2, loc="lower right")
    ax.set_xlabel("T (K), single-phase \u03b3 field"); ax.set_ylabel("\u0394k per at.% solute (%)")
    ax.set_title("(f) Dilute-limit change of k per at.% (ENS-\u03b3)")
    fig.tight_layout(); save(fig, "Figure_S6_shap")


_PRETTY = {"T": "$T$", "T_Tm": r"$T/\overline{T_m}$", "T_ThetaD": r"$T/\overline{\Theta_D}$",
           "f_bcc_total": r"$f_\mathrm{bcc}$", "Gamma_M": r"$\Gamma_M$", "S_conf": r"$S_\mathrm{conf}$",
           "delta_r": r"$\delta_r$"}
_PROP = {"Tm": "T_m", "ThetaD": r"\Theta_D", "rho300": r"\rho_{300}", "rWS": r"r_\mathrm{WS}", "chi": r"\chi",
         "VEC": r"\mathrm{VEC}", "E": "E", "M": "M", "nf": "n_f", "k300": "k_{300}", "dens": r"\varrho"}


def pretty_descriptor(name):
    """Mathematical label of a descriptor column (see src/features.py)."""
    if name in _PRETTY:
        return _PRETTY[name]
    if name.startswith("x_"):
        return r"$x_\mathrm{%s}$" % name[2:]
    for pre, fmt in (("mean_", r"$\overline{%s}$"), ("dev_", r"$\delta %s$")):
        if name.startswith(pre) and name[len(pre):] in _PROP:
            return fmt % _PROP[name[len(pre):]]
    return name.replace("_", " ")


def fig_treeshap():
    imp = pd.read_csv("results/xai_treeshap_importance.csv", index_col=0).iloc[:, 0]
    xs = json.load(open("results/xai_summary.json"))
    fi = xs["treeshap_family_importance"]
    fam = pd.Series({"Chemistry: composition + elemental\ndescriptors + disorder terms": xs["treeshap_chemistry_combined"],
                     "Temperature (T, T/T$_m$, T/\u0398$_D$, \u03c1$_{ROM}$(T))": fi["Temperature"],
                     "Phase constitution (CALPHAD)": fi["Phase constitution (CALPHAD)"]}).sort_values()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    a = ax[0]
    top = imp.iloc[:15][::-1]
    a.barh(range(len(top)), top.values * 100, height=0.6, color=C1)
    a.set_yticks(range(len(top)), [pretty_descriptor(n) for n in top.index]); a.set_xlabel("mean |SHAP| (% of k)")
    a.set_title("(a) Top descriptors (TreeSHAP, XGBoost ln k)"); a.grid(axis="y", visible=False)
    a = ax[1]
    a.barh(range(len(fam)), fam.values * 100, height=0.6, color=C1)
    a.set_yticks(range(len(fam)), fam.index); a.set_xlabel("mean |Σ SHAP over family| (% of k)")
    a.set_title("(b) Grouped attribution (collinear descriptors merged)"); a.grid(axis="y", visible=False)
    fig.tight_layout(); save(fig, "Figure_S9_treeshap")


def fig_physics():
    par = pd.read_csv("results/xai_physics_params.csv", index_col=0)
    dec = pd.read_csv("results/xai_pinn_decomposition.csv")
    fig, ax = plt.subplots(1, 3, figsize=(12.6, 4.4))
    a = ax[0]
    W = par.loc[[i for i in par.index if i.startswith("W_") and i[2:] in ("UMo", "UNb", "UZr", "UPu", "MoNb", "NbZr")]]
    lab = [i[2:].replace("U", "U-", 1) if i[2] == "U" else i[2:4] + "-" + i[4:] for i in W.index]
    a.barh(range(len(W)), W.estimate, xerr=[W.estimate - W.ci_lo, W.ci_hi - W.estimate], height=0.55, color=C1,
           error_kw=dict(ecolor=INK2, lw=1, capsize=2))
    a.set_yticks(range(len(W)), lab); a.set_xlabel("W$_{ij}$ (μΩ cm)"); a.grid(axis="y", visible=False)
    a.set_title("(a) Nordheim pair coefficients (90 % bootstrap CI)")
    a = ax[1]
    P = par.loc[[i for i in par.index if i.startswith("P_ph_")]]
    names = {"P_ph_BCC": "γ (bcc)", "P_ph_aU": "α-U", "P_ph_beta": "β-U", "P_ph_delta": "δ-UZr₂",
             "P_ph_gMo": "2nd bcc", "P_ph_gp": "γ'-U₂Mo", "P_ph_aZr": "α-Zr", "P_ph_sPu": "ζ/σ-Pu"}
    a.barh(range(len(P)), P.estimate, xerr=[P.estimate - P.ci_lo, P.ci_hi - P.estimate], height=0.55, color=C2,
           error_kw=dict(ecolor=INK2, lw=1, capsize=2))
    a.axvline(0, color=AXIS, lw=1); a.set_yticks(range(len(P)), [names[i] for i in P.index]); a.grid(axis="y", visible=False)
    a.set_xlabel("phase scattering P$_p$ (μΩ cm)"); a.set_title("(b) Phase-specific resistivity (90 % CI)")
    a = ax[2]
    bud = pd.read_csv("results/xai_resistivity_budget.csv")
    y = np.arange(len(bud)); left = np.zeros(len(bud))
    for col, c, lab in [("intr_U", C1, "intrinsic U (Matthiessen)"), ("intr_X", C3, "intrinsic solute"),
                        ("nordheim", C2, "Nordheim disorder"), ("phase", C7, "intermetallic (\u03b4, \u03b3')")]:
        v = np.clip(bud[col].values, 0, None)
        a.barh(y, v, left=left, height=0.55, color=c, edgecolor=SURF, linewidth=1.5, label=lab); left += v
    for i, r in bud.iterrows():
        a.text(left[i] + 3, i, f"k = {r.k:.1f}", va="center", fontsize=10.9, color=INK)
    a.set_yticks(y, bud.label, fontsize=11.6); a.invert_yaxis(); a.grid(axis="y", visible=False)
    a.set_xlabel("\u03c1 before saturation (\u03bc\u03a9 cm)"); a.set_xlim(0, left.max() * 1.35)
    a.set_title("(c) Resistivity budget, 10 at.% solute")
    a.legend(fontsize=10.2, loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=2)
    fig.tight_layout(); save(fig, "Figure_S7_physics")


def fig_design():
    tern = pd.read_csv("results/design_ternary_maps.csv")
    cur = pd.read_csv("results/design_kT_curves.csv")
    cand = pd.read_csv("results/design_paper_candidates.csv")
    fig = plt.figure(figsize=(12.4, 7.6))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.05])
    vmin, vmax = tern[tern["T"] == 1073].k.min(), tern[tern["T"] == 1073].k.max()
    for j, (X, Y) in enumerate([("Mo", "Zr"), ("Nb", "Zr"), ("Mo", "Nb")]):
        a = fig.add_subplot(gs[0, j])
        s = tern[(tern.X == X) & (tern.Y == Y) & (tern["T"] == 1073)]
        n = int(np.sqrt(len(s)))
        xx = s.x.values.reshape(n, n); yy = s.y.values.reshape(n, n); kk = s.k.values.reshape(n, n)
        cs = a.contourf(xx, yy, kk, levels=np.linspace(vmin, vmax, 13), cmap=SEQ)
        cl = a.contour(xx, yy, kk, levels=np.arange(np.ceil(vmin / 2) * 2, vmax, 2), colors=SURF, linewidths=0.6)
        a.clabel(cl, fontsize=9.4, fmt="%d")
        a.set_xlabel(f"{X} (at.%)"); a.set_ylabel(f"{Y} (at.%)"); a.set_title(f"({'abc'[j]}) U-{X}-{Y}, 1073 K (\u03b3)"); a.grid(False)
    cb = fig.colorbar(cs, cax=fig.add_subplot(gs[0, 3])); cb.set_label("k (W m$^{-1}$ K$^{-1}$)")
    cb.set_ticks(np.arange(np.ceil(vmin / 2) * 2, vmax + 0.01, 2)); cb.ax.minorticks_off()
    a = fig.add_subplot(gs[1, 0:3])
    for lab, c in [("U", INK), ("U-4Zr", C1), ("U-10Zr", C3), ("U-10Mo", C2), ("U-29Pu", C8)]:
        s = cur[cur.alloy == lab]
        a.plot(s["T"], s.k, "-", color=c, label=lab)
        a.fill_between(s["T"], s.lo90, s.hi90, color=c, alpha=0.12, lw=0)
    for _, r in cand[cand.alloy == "U-29Pu"].iterrows():
        a.plot(r["T"], r.k_paper, "D", color=C8, ms=7, mfc=SURF, mew=2, label="U-29Pu, Lu et al. prediction")
    a.set_xlabel("T (K)"); a.set_ylabel("k (W m$^{-1}$ K$^{-1}$)"); a.set_title("(d) k(T) in the \u03b3 field, calibrated 90 % intervals (ENS-\u03b3)")
    a.legend(fontsize=10.9, ncol=2, loc="upper left")
    fig.tight_layout(); save(fig, "Figure_S8_design")


def fig_ale_confound():
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    a = ax[0]
    cf = json.load(open("results/xai_summary.json"))["confounding"]
    labs = ["Pearson r", "partial r | T", "partial r | T, composition"]
    keys = ["pearson_BCC_k", "partial_given_T", "partial_given_T_comp"]
    xx = np.arange(3); w = 0.36
    for j, (dn, c) in enumerate([("raw", C2), ("curated", C1)]):
        v = [cf[dn][k] for k in keys]
        a.bar(xx + (j - 0.5) * w, v, width=w - 0.04, color=c, label={"raw": "original dataset", "curated": "filtered dataset"}[dn])
        for xi, vi in zip(xx + (j - 0.5) * w, v):
            a.text(xi, vi + 0.01, f"{vi:.2f}", ha="center", fontsize=10.9)
    a.set_xticks(xx, labs); a.set_ylabel("correlation of BCC fraction with k"); a.legend(fontsize=11.6)
    a.set_title("(a) Correlation of the BCC fraction with k"); a.grid(axis="x", visible=False)
    a = ax[1]
    raw = pd.read_csv("data/data_raw.csv")
    sc = a.scatter(raw.ph_BCC, raw.k, c=raw["T"], cmap=SEQ, s=10, edgecolor="none")
    cb = fig.colorbar(sc, ax=a); cb.set_label("T (K)")
    a.set_yscale("log"); a.set_yticks([5, 10, 20, 50, 100, 200], ["5", "10", "20", "50", "100", "200"]); a.minorticks_off()
    a.set_xlabel("BCC phase fraction"); a.set_ylabel("k (W m$^{-1}$ K$^{-1}$)")
    xs = json.load(open("results/xai_summary.json"))["confounding"]["curated"]
    a.set_title("(b) Original dataset, colored by temperature")
    fig.tight_layout(); save(fig, "Figure_S10_confounding")


# ===================================================================================================================
# Figures built on the full prediction store (first and second optimization rounds)
# ===================================================================================================================
from evalcore import metrics, random_split                     # noqa: E402
from predstore import p1_predictions, p2_predictions, FIDELITY_AWARE  # noqa: E402

LABEL = {"RFR": "RFR (Lu et al. features)", "MLP": "MLP (Lu et al. features)", "XGB-raw": "XGB, raw features",
         "XGB-phys-k": "XGB + physics descriptors", "XGB-mono": "XGB, ln ρ$_{eff}$ target, monotone T",
         "PB": "physics baseline (PB)", "PB-np": "PB, phase-free", "XGB-D": "Δ-XGB on PB", "ET-D": "Δ-ET on PB",
         "GPR-D": "GP on PB (prior mean)", "PINN": "PINN (physics losses)", "PINN-noPL": "PINN, no physics losses",
         "ENS": "ENS (Δ-XGB, GP, PINN, XGB-mono)", "ENS-g": "ENS-γ", "XGB-D-np": "Δ-XGB, phase-free",
         "GPR-D-np": "GP-np (on PB-np)", "PINN-np": "PINN, phase-free", "ENS-np": "ENS-np (phase-free)",
         "XGB-D-np-F": "Δ-XGB-F (fidelity)", "GPR-D-np-F": "GP-F (fidelity)",
         "GPR-D-np-H": "GP-H (heteroscedastic noise)", "GPR-D-np-FH": "GP-FH (fidelity + heterosc. noise)",
         "GPR-D-np-FH32": "GP-FH, Matérn-3/2", "PINN-np-F": "PINN-F (fidelity)",
         "ENS-npF": "ENS-F (Δ-XGB-F, GP-FH, PINN-F)", "STK": "STK (nested stacking)"}
PAPER_REPORTED = {"RFR": 10.2, "MLP": 8.3}       # Lu et al. (2023), test RMSE read from their Fig. 5 (+-0.2)


def _p1_scores(models):
    d = pd.read_csv("data/data_filtered.csv")
    P = p1_predictions()
    out = {}
    for m in models:
        if m not in P:
            continue
        r = [metrics(d.k.values[i], p) for i, p in P[m].values()]
        out[m] = {q: (np.mean([x[q] for x in r]), np.std([x[q] for x in r], ddof=1)) for q in ("RMSE", "MAE", "MAPE")}
    return out


def _p2_scores(models):
    d = pd.read_csv("data/data_filtered.csv")
    P = p2_predictions(len(d))
    isU = d.U.values >= 50
    out = {}
    for m in models:
        if m not in P:
            continue
        reps = [p for p in P[m].values() if not np.isnan(p).any()]
        if not reps:
            continue
        ra = [metrics(d.k.values, p) for p in reps]; ru = [metrics(d.k.values, p, isU) for p in reps]
        out[m] = {f"{s}_{q}": (np.mean([x[q] for x in rr]), np.std([x[q] for x in rr], ddof=1) if len(rr) > 1 else 0.0)
                  for s, rr in (("all", ra), ("U", ru)) for q in ("RMSE", "MAE", "MAPE")}
    return out


def fig_benchmark():
    p1_models = ["RFR", "MLP", "XGB-raw", "PB", "XGB-D", "GPR-D", "PINN", "ENS", "GPR-D-np", "ENS-np",
                 "PINN-np-F", "XGB-D-np-F", "ENS-npF", "STK", "GPR-D-np-F", "GPR-D-np-FH"]
    S1 = _p1_scores(p1_models)
    fv = pd.read_csv("results/floor_vs_achieved.csv").set_index(["model", "scope"])
    blind = fv.loc[("GPR-D-np", "all")]; fid = fv.loc[("GPR-D-np-FH", "all")]
    fig, ax = plt.subplots(1, 2, figsize=(12.6, 6.2), gridspec_kw=dict(width_ratios=[1.15, 1]))
    a = ax[0]
    ms = [m for m in p1_models if m in S1]
    y = np.arange(len(ms))
    a.axvspan(fid.floor_RMSE_lo, fid.floor_RMSE_hi, color=C3, alpha=0.16, lw=0, label="noise floor, fidelity-aware model")
    a.axvspan(blind.floor_RMSE_lo, blind.floor_RMSE_hi, color=OTHER, alpha=0.35, lw=0, label="noise floor, fidelity-blind model")
    v = [S1[m]["RMSE"][0] for m in ms]; e = [S1[m]["RMSE"][1] for m in ms]
    cols = [C2 if m in FIDELITY_AWARE else C1 for m in ms]
    a.barh(y, v, xerr=e, height=0.62, color=cols, error_kw=dict(ecolor=INK2, lw=1, capsize=2))
    for yi, vi, ei in zip(y, v, e):
        a.text(0.32, yi, f"{vi:.2f}", va="center", ha="left", fontsize=10, color="white", weight="bold")
    for m, val in PAPER_REPORTED.items():
        a.plot(val, ms.index(m), "D", color=INK, ms=7, label="Lu et al. (2023), reported" if m == "RFR" else None)
    a.set_yticks(y, [LABEL[m] for m in ms]); a.invert_yaxis(); a.grid(axis="y", visible=False)
    a.set_xscale("log"); a.set_xticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"]); a.minorticks_off(); a.set_xlim(0.3, 14)
    a.set_xlabel("test RMSE, W m$^{-1}$ K$^{-1}$ (log scale)")
    a.set_title("(a) Known alloys: ten random 70/30 splits")
    h = [matplotlib.patches.Patch(color=C1, label="fidelity-blind learners"),
         matplotlib.patches.Patch(color=C2, label="fidelity-aware learners")]
    hh, ll = a.get_legend_handles_labels()
    a.legend(handles=h + hh, fontsize=9.5, loc="upper center", bbox_to_anchor=(0.35, -0.09), ncol=2)
    b = ax[1]
    p2_models = ["RFR", "MLP", "XGB-D", "GPR-D", "PINN", "ENS", "PB-np", "GPR-D-np", "ENS-np",
                 "XGB-D-np-F", "GPR-D-np-FH", "PINN-np-F", "ENS-npF", "STK"]
    S2 = _p2_scores(p2_models)
    ms2 = [m for m in p2_models if m in S2]
    y2 = np.arange(len(ms2)); w = 0.38
    for j, (key, c, lab) in enumerate([("all", C1, "all 50 alloy groups"), ("U", C3, "U-rich alloys (U ≥ 50 at.%)")]):
        v = [S2[m][f"{key}_RMSE"][0] for m in ms2]; e = [S2[m][f"{key}_RMSE"][1] for m in ms2]
        b.barh(y2 + (j - 0.5) * w, v, xerr=e, height=w - 0.04, color=c, label=lab, error_kw=dict(ecolor=INK2, lw=1, capsize=2))
        for yi, vi, ei in zip(y2 + (j - 0.5) * w, v, e):
            b.text(vi + ei + 0.25, yi, f"{vi:.2f}", va="center", fontsize=8.5, color=INK)
    b.set_yticks(y2, [LABEL[m] for m in ms2]); b.invert_yaxis(); b.grid(axis="y", visible=False)
    b.set_xlabel("RMSE on unseen alloys, W m$^{-1}$ K$^{-1}$"); b.set_xlim(0, max(S2[m]["all_RMSE"][0] + S2[m]["all_RMSE"][1] for m in ms2) * 1.15)
    b.set_title("(b) Unseen alloys: leave-alloy-out, three repeats"); b.legend(fontsize=9.5, loc="upper center", bbox_to_anchor=(0.4, -0.09), ncol=2)
    fig.tight_layout(); save(fig, "Figure_S3_all_learners")


def best_p2_model(cands=("ENS-np", "STK", "ENS-npF", "PB-np", "GPR-D-np-FH", "ENS")):
    S2 = _p2_scores(list(cands))
    return min(S2, key=lambda m: S2[m]["all_RMSE"][0])


def fig_parity():
    d = pd.read_csv("data/data_filtered.csv"); raw = pd.read_csv("data/data_raw.csv")
    P1, P2 = p1_predictions(), p2_predictions(len(d))
    import pickle
    P3 = pickle.load(open("results/preds_P3.pkl", "rb"))
    best2 = best_p2_model()
    fig, ax = plt.subplots(1, 3, figsize=(12.6, 4.6))
    panels = [("(a) MLP, original dataset, split 0", raw, P3[("raw", 0, "MLP")]["idx"], P3[("raw", 0, "MLP")]["pred"]),
              ("(b) GP-FH, filtered dataset, split 0", d, P1["GPR-D-np-FH"][0][0], P1["GPR-D-np-FH"][0][1]),
              (f"(c) {LABEL[best2].split(' (')[0]}, unseen alloys (repeat 0)", d, np.arange(len(d)), P2[best2][0])]
    for a, (title, df, idx, p) in zip(ax, panels):
        y = df.k.values[idx]; sy = df.system.values[idx] if "system" in df else np.array(["Other"] * len(idx))
        for s in ["Other", "U-Nb", "U-Mo", "U-Zr"]:
            m = (sy == s) if s != "Other" else ~np.isin(sy, ["U-Nb", "U-Mo", "U-Zr"])
            a.scatter(y[m], p[m], s=16, color=sys_color(s), edgecolor=SURF, linewidth=0.4, label=s)
        a.plot([3, 160], [3, 160], color=AXIS, lw=1.2)
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(3, 160); a.set_ylim(3, 160)
        t = [5, 10, 20, 50, 100]; a.set_xticks(t, [str(v) for v in t]); a.set_yticks(t, [str(v) for v in t]); a.minorticks_off()
        r = metrics(y, p)
        a.text(0.05, 0.95, f"RMSE {r['RMSE']:.2f}\nMAE {r['MAE']:.2f}\nMAPE {r['MAPE']:.1f} %", transform=a.transAxes,
               va="top", fontsize=10.5, color=INK)
        a.set_title(title); a.set_xlabel("reference k (W m$^{-1}$ K$^{-1}$)"); a.set_ylabel("predicted k (W m$^{-1}$ K$^{-1}$)")
    h, l = ax[2].get_legend_handles_labels(); ax[2].legend(h[::-1], l[::-1], fontsize=9.5, loc="lower right")
    fig.tight_layout(); save(fig, "Figure_S5_parity")


def fig_floor():
    from noise import pseudo_residuals
    d = pd.read_csv("data/data_filtered.csv")
    fs = json.load(open("results/floor_summary.json"))
    cs = pd.read_csv("results/floor_cross_source.csv")
    fv = pd.read_csv("results/floor_vs_achieved.csv").set_index(["model", "scope"])
    lc = pd.read_csv("results/learning_curves.csv")
    fig = plt.figure(figsize=(12.6, 8.4))
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.34)
    # (a) point noise: normalized 5-point pseudo-residuals
    a = fig.add_subplot(gs[0, 0])
    r_rel = pseudo_residuals(d, np.log(d.k.values), 5); r_abs = pseudo_residuals(d, d.k.values, 5)
    ve = 100 * r_rel[r_rel.fid == "exp"].r.values; vc = r_abs[r_abs.fid == "calc"].r.values
    bins = np.linspace(-2.5, 2.5, 41)
    a.hist(np.clip(ve, -2.5, 2.5), bins=bins, color=C1, alpha=0.85, label="measured, % of k")
    a.hist(np.clip(vc, -2.5, 2.5), bins=bins, histtype="step", color=C2, lw=2, label="calculated, W m$^{-1}$ K$^{-1}$")
    pn = fs["point_noise"]
    a.text(0.03, 0.97, f"σ$_{{meas}}$ = {100*pn['5pt_rel_exp']['sigma_robust']:.2f}–{100*pn['5pt_rel_exp']['sigma_mean']:.2f} %\n"
           f"σ$_{{calc}}$ = {pn['5pt_abs_calc']['sigma_mean']:.2f}–{pn['5pt_abs_calc']['sigma_robust']:.2f} W m$^{{-1}}$K$^{{-1}}$\n"
           f"rounding of integers: {fs['rounding_sigma_calc_abs']:.2f}", transform=a.transAxes, va="top", fontsize=9.5, color=INK)
    a.set_yscale("log"); a.set_ylim(0.6, 6000); a.set_xlabel("normalized pseudo-residual"); a.set_ylabel("count")
    a.set_title("(a) Scatter within a series"); a.legend(fontsize=8.8, loc="upper right", bbox_to_anchor=(1.0, 0.79))
    # (b) between-source offsets
    a = fig.add_subplot(gs[0, 1])
    cs = cs.sort_values("offset_pct")
    kind = np.where((cs.fid_a == "exp") & (cs.fid_b == "exp"), "measured vs measured", "calculated vs measured")
    yy = np.arange(len(cs))
    for kname, c in (("measured vs measured", C1), ("calculated vs measured", C2)):
        m = kind == kname
        a.errorbar(cs.offset_pct.values[m], yy[m], xerr=cs.sd_pct.values[m], fmt="o", color=c, ms=5, lw=1, capsize=2, label=kname)
    a.axvline(0, color=AXIS, lw=1)
    def _alloy_label(txt):
        v = [float(t) for t in txt.split(" ")[1].split("/")]
        el = ["U", "Mo", "Nb", "Zr", "Pu"]
        if max(v) >= 99.9:
            return el[int(np.argmax(v))]
        return "U-" + "".join(f"{x:g}{e}" for e, x in zip(el[1:], v[1:]) if x > 0)
    a.set_yticks(yy, [_alloy_label(t) for t in cs.alloy], fontsize=9.5)
    a.set_xlabel("offset between sources (% of k)"); a.grid(axis="y", visible=False)
    a.set_title("(b) Same alloy, different source"); a.legend(fontsize=9, loc="upper left")
    # (c) achieved vs floor, P1, by data fidelity
    a = fig.add_subplot(gs[0, 2])
    ms = ["RFR", "GPR-D-np", "ENS-np", "STK", "GPR-D-np-FH"]
    xx = np.arange(len(ms)); w = 0.38
    for j, (sc, c, lab) in enumerate((("exp", C1, "measured test records"), ("calc", C2, "calculated test records"))):
        v = [fv.loc[(m, sc)].RMSE for m in ms]
        lo = [fv.loc[(m, sc)].floor_RMSE_lo for m in ms]; hi = [fv.loc[(m, sc)].floor_RMSE_hi for m in ms]
        a.bar(xx + (j - 0.5) * w, v, width=w - 0.05, color=c, label=lab)
        for xi, l_, h_ in zip(xx + (j - 0.5) * w, lo, hi):
            a.plot([xi - w / 2 + 0.03, xi + w / 2 - 0.03], [h_, h_], color=INK, lw=1.6)
            a.plot([xi - w / 2 + 0.03, xi + w / 2 - 0.03], [l_, l_], color=INK, lw=1.0, ls=":")
    a.plot([], [], color=INK, lw=1.6, label="noise floor (upper / lower)")
    a.set_xticks(xx, ["RFR", "GP-np", "ENS-np", "STK", "GP-FH"]); a.set_ylabel("test RMSE (W m$^{-1}$ K$^{-1}$)")
    a.set_yscale("log"); a.set_ylim(0.12, 9); a.set_yticks([0.2, 0.5, 1, 2, 5], ["0.2", "0.5", "1", "2", "5"]); a.minorticks_off()
    a.set_title("(c) Known alloys: error vs. floor"); a.legend(fontsize=8.8, loc="upper right"); a.grid(axis="x", visible=False)
    # (d) learning curves, random splits
    a = fig.add_subplot(gs[1, 0:2])
    for m, c in (("PB-np", OTHER), ("XGB-D-np-F", C7), ("GPR-D-np", C1), ("GPR-D-np-FH", C2)):
        s = lc[(lc.protocol == "random") & (lc.model == m)]
        a.plot(s.n, s.RMSE, "-o", color=c, ms=4.5, label=LABEL[m])
    fl = fv.loc[("GPR-D-np-FH", "all")]; fb = fv.loc[("GPR-D-np", "all")]
    a.axhspan(fb.floor_RMSE_lo, fb.floor_RMSE_hi, color=OTHER, alpha=0.3, lw=0, label="floor, fidelity-blind")
    a.axhspan(fl.floor_RMSE_lo, fl.floor_RMSE_hi, color=C3, alpha=0.18, lw=0, label="floor, fidelity-aware")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xticks([50, 100, 200, 400, 556], ["50", "100", "200", "400", "556"])
    a.set_ylim(0.25, 14); a.set_yticks([0.3, 0.5, 1, 2, 4, 8], ["0.3", "0.5", "1", "2", "4", "8"]); a.minorticks_off()
    a.set_xlabel("training records (random sub-samples of the 70 % split)"); a.set_ylabel("test RMSE (W m$^{-1}$ K$^{-1}$)")
    a.set_title("(d) Known alloys: learning curves on fixed test sets (mean of ten splits)"); a.legend(fontsize=9, ncol=2, loc="upper right")
    # (e) learning curve by alloy groups
    a = fig.add_subplot(gs[1, 2])
    for m, c in (("PB-np", OTHER), ("GPR-D-np", C1), ("GPR-D-np-FH", C2)):
        s = lc[(lc.protocol == "group") & (lc.model == m)]
        a.plot(s.frac * 100, s.RMSE, "-o", color=c, ms=4.5, label=LABEL[m].split(" (")[0])
    a.axhspan(fl.floor_RMSE_lo, fl.floor_RMSE_hi, color=C3, alpha=0.18, lw=0)
    a.set_yscale("log"); a.set_ylim(0.25, 30); a.set_yticks([0.5, 1, 2, 4, 8, 16], ["0.5", "1", "2", "4", "8", "16"]); a.minorticks_off()
    a.set_xlabel("alloy groups kept in training (%)"); a.set_ylabel("RMSE on unseen alloys (W m$^{-1}$ K$^{-1}$)")
    a.set_title("(e) Unseen alloys: learning curve"); a.legend(fontsize=9, loc="upper right")
    save(fig, "Figure_S2_noise_floor")


def fig_ablation():
    chain = [("RFR", "Lu et al. RFR (14 raw inputs, target k)"), ("XGB-raw", "+ gradient boosting"),
             ("XGB-phys-k", "+ physics/chemistry descriptors"), ("XGB-mono", "+ ln ρ$_{eff}$ target, monotone in T"),
             ("XGB-D", "+ Δ-learning on the physics prior"), ("GPR-D", "GP with physics-prior mean"),
             ("GPR-D-np", "GP, phase-free inputs"), ("GPR-D-np-F", "+ data-fidelity input"),
             ("GPR-D-np-FH", "+ heteroscedastic noise (GP-FH)"), ("PINN-noPL", "PINN without physics losses"),
             ("PINN", "PINN with physics losses"), ("ENS", "ensemble ENS"), ("ENS-np", "ensemble ENS-np"),
             ("STK", "nested stacking STK")]
    ms = [m for m, _ in chain]
    S1, S2 = _p1_scores(ms), _p2_scores(ms)
    fig, ax = plt.subplots(1, 2, figsize=(12.6, 5.6), sharey=True)
    y = np.arange(len(chain))
    for a, (title, get) in zip(ax, [("(a) Known alloys: test MAE", lambda m: S1.get(m, {}).get("MAE")),
                                    ("(b) Unseen U-rich alloys: MAE", lambda m: S2.get(m, {}).get("U_MAE"))]):
        v = [get(m)[0] if get(m) else np.nan for m in ms]; e = [get(m)[1] if get(m) else 0 for m in ms]
        cols = [C2 if m in FIDELITY_AWARE else C1 for m in ms]
        a.barh(y, v, xerr=e, height=0.6, color=cols, error_kw=dict(ecolor=INK2, lw=1, capsize=2))
        for yi, vi, ei in zip(y, v, e):
            if np.isfinite(vi):
                a.text(vi + ei + 0.03, yi, f"{vi:.2f}", va="center", fontsize=9.5, color=INK)
        a.set_title(title); a.set_xlabel("MAE (W m$^{-1}$ K$^{-1}$)"); a.grid(axis="y", visible=False)
        a.axhline(8.5, color=AXIS, lw=1, ls="--")
    ax[0].set_yticks(y, [l for _, l in chain]); ax[0].invert_yaxis()
    fig.tight_layout(); save(fig, "Figure_S4_ablation")


if __name__ == "__main__":
    import sys
    fns = dict(audit=fig_audit, benchmark=fig_benchmark, parity=fig_parity, floor=fig_floor,
               ablation=fig_ablation, shap=fig_shap, physics=fig_physics, design=fig_design, treeshap=fig_treeshap,
               ale=fig_ale_confound)
    for w in (sys.argv[1:] or list(fns)):
        fns[w](); print("figure", w, "ok", flush=True)
