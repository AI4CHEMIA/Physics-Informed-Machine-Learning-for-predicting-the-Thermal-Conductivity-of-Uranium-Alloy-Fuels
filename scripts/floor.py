"""
Irreducible-error (noise-floor) analysis of the filtered dataset.

No model can beat the noise in its test labels. The floor is estimated WITHOUT any model from
  1. point noise inside each measured series (one source, one alloy), with difference-based variance
     estimators along temperature (noise.py; 3-point GSJ and 5-point cubic-Lagrange pseudo-residuals),
     separately for experiments (relative noise) and calculations (absolute, integer-rounded values);
  2. between-source conflicts: series of the same alloy from different sources overlapping in T. A model that
     cannot tell the sources apart can at best predict their (record-weighted) compromise. Two definitions:
     'identical' inputs (composition within 0.05 at.%) - a strict lower bound - and 'indistinguishable'
     inputs (within 0.6 at.% and the same phase signature) - an upper bound. For a fidelity-aware model the
     experiment-vs-calculation conflicts are learnable and are removed ('_fid');
  3. the numerical resolution of the stored values (rounding error, resolution/sqrt(12)).
Per-record floors are aggregated over the P1 test sets and compared with the errors actually achieved.
Outputs: results/floor_summary.json, floor_per_point.csv, floor_cross_source.csv, floor_vs_achieved.csv,
         floor_top_residuals.csv
"""
import _bootstrap  # noqa: F401  (repo root as cwd, src/ on sys.path)
import json, pickle
import numpy as np
import pandas as pd
from noise import ELEM, series_id, phase_signature, fidelity, pseudo_residuals, sigma
from predstore import p1_predictions, FIDELITY_AWARE

RNG = np.random.default_rng(0)
REPORT_MODELS = ["RFR", "MLP", "XGB-D", "GPR-D", "PINN", "ENS", "XGB-D-np", "GPR-D-np", "PINN-np", "ENS-np",
                 "XGB-D-np-F", "GPR-D-np-F", "GPR-D-np-FH", "PINN-np-F", "ENS-npF", "STK",
                 "XGB-raw", "XGB-raw-F", "GP-noprior", "GP-F-noprior"]          # black-box and no-prior controls


def load():
    d = pd.read_csv("data/data_filtered.csv")
    raw = pd.read_csv("data/raw_dataset_gbk.csv", encoding="gbk", dtype=str)
    kstr = raw.iloc[:, 14].str.strip().values                 # thermal conductivity as written in the source file
    dec = {i + 2: (len(s.split(".")[1]) if "." in s else 0) for i, s in enumerate(kstr)}
    d["resolution"] = [10.0 ** (-dec[r]) for r in d.row_id]
    d["sig_round"] = d["resolution"] / np.sqrt(12.0)
    d["series"] = series_id(d).values
    d["phase_sig"] = phase_signature(d).values
    d["fid"] = fidelity(d)
    return d


def sigma_with_ci(r, n_boot=2000):
    """mean-based and robust sigma with a series-bootstrap 90 % interval."""
    groups = {s: r.r.values[r.series.values == s] for s in r.series.unique()}
    keys = list(groups)
    m, rb = sigma(r.r), sigma(r.r, robust=True)
    bm, brb = [], []
    for _ in range(n_boot):
        v = np.concatenate([groups[k] for k in RNG.choice(keys, len(keys), replace=True)])
        bm.append(sigma(v)); brb.append(sigma(v, robust=True))
    q = lambda a: [float(np.quantile(a, 0.05)), float(np.quantile(a, 0.95))]
    return dict(n=int(len(r)), n_series=len(keys), sigma_mean=m, sigma_robust=rb, ci_mean=q(bm), ci_robust=q(brb))


def cross_source(d, tol_x=0.6, tol_T=30.0):
    """Systematic offsets between overlapping series of the same alloy from different sources."""
    rows = []
    ser = {s: g.sort_values("T") for s, g in d.groupby("series")}
    keys = list(ser)
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            ga, gb = ser[keys[a]], ser[keys[b]]
            if ga.ref.iloc[0] == gb.ref.iloc[0]:
                continue
            if np.abs(ga[ELEM].iloc[0].values - gb[ELEM].iloc[0].values).max() > tol_x:
                continue
            lo, hi = max(ga["T"].min(), gb["T"].min()) - tol_T, min(ga["T"].max(), gb["T"].max()) + tol_T
            pa = ga[(ga["T"] >= lo) & (ga["T"] <= hi)]
            if len(pa) == 0:
                continue
            if len(gb) == 1:
                ok = np.abs(pa["T"].values - gb["T"].iloc[0]) <= tol_T
                pa, lb = pa[ok], np.full(ok.sum(), np.log(gb.k.iloc[0]))
            else:
                lb = np.interp(pa["T"].values, gb["T"].values, np.log(gb.k.values))
            if len(pa) == 0:
                continue
            dl = np.log(pa.k.values) - lb
            rows.append(dict(alloy=ga.system.iloc[0] + " " + "/".join(f"{v:.1f}" for v in ga[ELEM].iloc[0].values),
                             source_a=ga.ref.iloc[0][:60], fid_a=ga.fid.iloc[0], source_b=gb.ref.iloc[0][:60],
                             fid_b=gb.fid.iloc[0], n=len(pa), T_lo=pa["T"].min(), T_hi=pa["T"].max(),
                             offset_pct=100 * float(np.mean(dl)), sd_pct=100 * float(np.std(dl))))
    return pd.DataFrame(rows)


def conflict_term(d, tol_x=0.05, tol_T=30.0, same_phase=False, fidelity_aware=False, window=150.0):
    """|own-series level - record-weighted mean level of all indistinguishable series| at the record's T (ln k).
    Own level: leave-one-out interpolation inside its series when interior, its own value at a series end."""
    ser = {s: g.sort_values("T") for s, g in d.groupby("series")}
    comp = {s: g[ELEM].iloc[0].values.astype(float) for s, g in ser.items()}
    fid = {s: g.fid.iloc[0] for s, g in ser.items()}
    c = np.zeros(len(d))
    for pos, (i, row) in enumerate(d.iterrows()):
        x = row[ELEM].values.astype(float)
        levels, weights, own = [], [], None
        for s, g in ser.items():
            if np.abs(comp[s] - x).max() > tol_x or (fidelity_aware and fid[s] != row.fid):
                continue
            if row["T"] < g["T"].min() - tol_T or row["T"] > g["T"].max() + tol_T:
                continue
            if same_phase and s != row.series:
                j = np.argmin(np.abs(g["T"].values - row["T"]))
                if g.phase_sig.values[j] != row.phase_sig:
                    continue
            w = max(float(np.sum(np.abs(g["T"].values - row["T"]) <= window)), 1.0)
            if s == row.series:
                gg = g[g.index != i]
                interior = len(gg) > 0 and gg["T"].min() < row["T"] < gg["T"].max()
                lvl = np.interp(row["T"], gg["T"].values, np.log(gg.k.values)) if interior else np.log(row.k)
                own = lvl
            else:
                lvl = np.interp(row["T"], g["T"].values, np.log(g.k.values))
            levels.append(lvl); weights.append(w)
        if len(levels) > 1 and own is not None:
            c[pos] = abs(own - np.average(levels, weights=weights))
    return c


def main():
    d = load()
    d["lnk"] = np.log(d.k)
    out = {}
    # ---------------- 1. point noise -------------------------------------------------------------------------
    est = {}
    for order in (3, 5):
        for ycol, unit in (("lnk", "rel"), ("k", "abs")):
            r = pseudo_residuals(d, d[ycol].values, order)
            for f in ("exp", "calc"):
                est[f"{order}pt_{unit}_{f}"] = sigma_with_ci(r[r.fid == f])
    out["point_noise"] = est
    out["rounding_sigma_calc_abs"] = float(d[d.fid == "calc"].sig_round.mean())
    out["rounding_sigma_exp_abs_mean"] = float(d[d.fid == "exp"].sig_round.mean())
    out["n_calc_integer_valued"] = int((d[d.fid == "calc"].resolution == 1).sum())
    out["n_calc"] = int((d.fid == "calc").sum())
    for k, v in est.items():
        print(f"{k:16s} n={v['n']:4d} series={v['n_series']:3d} mean={v['sigma_mean']:.4f} "
              f"[{v['ci_mean'][0]:.4f},{v['ci_mean'][1]:.4f}] robust={v['sigma_robust']:.4f}")
    # ---------------- 2. between-source conflicts ------------------------------------------------------------
    cs = cross_source(d)
    cs.to_csv("results/floor_cross_source.csv", index=False)
    out["cross_source_pairs"] = int(len(cs))
    out["cross_source_abs_offset_median_pct"] = float(np.median(np.abs(cs.offset_pct)))
    out["cross_source_abs_offset_max_pct"] = float(np.max(np.abs(cs.offset_pct)))
    variants = {"ident": dict(tol_x=0.05), "indist": dict(tol_x=0.6, same_phase=True),
                "ident_fid": dict(tol_x=0.05, fidelity_aware=True),
                "indist_fid": dict(tol_x=0.6, same_phase=True, fidelity_aware=True)}
    for name, kw in variants.items():
        d[f"conf_{name}"] = conflict_term(d, **kw)
        out[f"conf_{name}_n_records"] = int((d[f"conf_{name}"] > 0).sum())
        out[f"conf_{name}_rms_pct"] = float(100 * np.sqrt(np.mean(d[f"conf_{name}"] ** 2)))
    # ---------------- 3. per-record floors -------------------------------------------------------------------
    # experiments: relative point noise (+ rounding); calculations: absolute point noise, >= rounding error.
    pts = {}
    for tag, key in (("lo", "sigma_robust"), ("hi", "sigma_mean")):
        s_exp = est["5pt_rel_exp"][key]
        s_calc = min(est["5pt_abs_calc"]["sigma_mean"], est["5pt_abs_calc"]["sigma_robust"]) if tag == "lo" \
            else max(est["5pt_abs_calc"]["sigma_mean"], est["5pt_abs_calc"]["sigma_robust"])
        pts[tag] = np.where(d.fid == "exp", np.sqrt((s_exp * d.k) ** 2 + d.sig_round ** 2),
                            np.maximum(s_calc, d.sig_round))
    for suf in ("", "_fid"):
        d[f"floor_lo{suf}"] = np.sqrt(pts["lo"] ** 2 + (d.k * d[f"conf_ident{suf}"]) ** 2)
        d[f"floor_hi{suf}"] = np.sqrt(pts["hi"] ** 2 + (d.k * d[f"conf_indist{suf}"]) ** 2)
    d["floor_point_lo"], d["floor_point_hi"] = pts["lo"], pts["hi"]
    cols = ["row_id", "fid", "system", "T", "k", "resolution", "floor_point_lo", "floor_point_hi"] + \
           [f"conf_{v}" for v in variants] + ["floor_lo", "floor_hi", "floor_lo_fid", "floor_hi_fid"]
    d[cols].to_csv("results/floor_per_point.csv", index=False)
    # ---------------- 4. achieved vs floor on the P1 test sets --------------------------------------------------
    P = p1_predictions()
    rows = []
    for m in REPORT_MODELS:
        if m not in P:
            continue
        suf = "_fid" if m in FIDELITY_AWARE else ""
        for s, (idx, pred) in P[m].items():
            y, f = d.k.values[idx], d.fid.values[idx]
            flo, fhi = d[f"floor_lo{suf}"].values[idx], d[f"floor_hi{suf}"].values[idx]
            for scope, msk in (("all", np.ones(len(idx), bool)), ("exp", f == "exp"), ("calc", f == "calc")):
                e = pred[msk] - y[msk]
                rows.append(dict(model=m, seed=s, scope=scope, RMSE=np.sqrt(np.mean(e ** 2)), MAE=np.mean(np.abs(e)),
                                 MAPE=100 * np.mean(np.abs(e) / y[msk]),
                                 floor_RMSE_lo=np.sqrt(np.mean(flo[msk] ** 2)), floor_RMSE_hi=np.sqrt(np.mean(fhi[msk] ** 2)),
                                 floor_MAE_lo=np.mean(np.sqrt(2 / np.pi) * flo[msk]),
                                 floor_MAE_hi=np.mean(np.sqrt(2 / np.pi) * fhi[msk]),
                                 floor_MAPE_lo=100 * np.mean(np.sqrt(2 / np.pi) * flo[msk] / y[msk]),
                                 floor_MAPE_hi=100 * np.mean(np.sqrt(2 / np.pi) * fhi[msk] / y[msk])))
    C = pd.DataFrame(rows)
    S = C.groupby(["model", "scope"]).mean(numeric_only=True).drop(columns="seed")
    S["excess_MSE_pct_lo"] = 100 * (1 - (S.floor_RMSE_hi / S.RMSE) ** 2)   # share of achieved MSE above the floor
    S["excess_MSE_pct_hi"] = 100 * (1 - (S.floor_RMSE_lo / S.RMSE) ** 2)
    S["RMSE_over_floor_hi"] = S.RMSE / S.floor_RMSE_hi
    S.to_csv("results/floor_vs_achieved.csv")
    out["floor_vs_achieved"] = {f"{m}|{sc}": v for (m, sc), v in S.round(4).to_dict(orient="index").items()}
    pd.set_option("display.width", 250)
    print(S[["RMSE", "MAE", "MAPE", "floor_RMSE_lo", "floor_RMSE_hi", "floor_MAE_lo", "floor_MAE_hi",
             "floor_MAPE_hi", "RMSE_over_floor_hi", "excess_MSE_pct_lo"]].round(3).to_string())
    # ---------------- 5. where the remaining excess sits (best model) -----------------------------------------
    best = "GPR-D-np-FH" if "GPR-D-np-FH" in P else "GPR-D-np"
    se = {}
    for s, (idx, pred) in P[best].items():
        for i, p in zip(idx, pred):
            se.setdefault(i, []).append((p - d.k.values[i]) ** 2)
    E = pd.Series({i: np.mean(v) for i, v in se.items()})
    D = d.loc[E.index].copy()
    D["mse"] = E.values
    D["excess"] = D.mse - D["floor_hi_fid" if best in FIDELITY_AWARE else "floor_hi"] ** 2
    ex = np.sort(np.clip(D.excess.values, 0, None))[::-1]
    out["best_model"] = best
    out["excess_share_top_5_10_20_50"] = [float(100 * ex[:n].sum() / ex.sum()) for n in (5, 10, 20, 50)]
    tot = D.mse.sum()
    out["mse_share_by_system_fid"] = {f"{a}|{b}": float(100 * v / tot) for (a, b), v in D.groupby(["system", "fid"]).mse.sum().items()}
    D.sort_values("excess", ascending=False)[["row_id", "system", "fid", "T", "U", "Mo", "Nb", "Zr", "Pu", "k", "mse",
                                              "excess", "ref"]].head(25).to_csv("results/floor_top_residuals.csv", index=False)
    print("excess share of top 5/10/20/50 records:", np.round(out["excess_share_top_5_10_20_50"], 1))
    # ---------------- 6. model-based noise estimates ------------------------------------------------------------
    try:
        M = pickle.load(open("results/final_models.pkl", "rb"))
        g = M["ens_np"].members[1].m.kernel_
        out["gp_np_white_noise_sigma_ln"] = float(np.sqrt(g.k2.noise_level))
        sc = M["ens_np"].members[2].noise_levels()
        out["pinn_np_t4_sd_exp_calc_ln"] = [float(v * np.sqrt(2.0)) for v in sc]   # t(4): sd = scale * sqrt(2)
    except Exception as ex_:
        out["model_noise_error"] = str(ex_)
    json.dump(out, open("results/floor_summary.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("point_noise", "floor_vs_achieved",
                                                                  "mse_share_by_system_fid")}, indent=1))


if __name__ == "__main__":
    main()
