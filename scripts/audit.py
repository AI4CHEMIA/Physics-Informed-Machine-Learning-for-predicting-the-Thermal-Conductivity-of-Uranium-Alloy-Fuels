"""
Physics-based consistency filtering (audit) of the U-based metallic-fuel thermal-conductivity dataset
(Lu et al., J. Nucl. Mater. 583 (2023) 154553).

Every modification is evidence-based and written to results/audit_log.csv.
Outputs:
  data_raw.csv      - the dataset exactly as provided (UTF-8, short column names, row_id = file line no.)
  data_filtered.csv  - filtered dataset (+ group ids, system labels)
  results/audit_log.csv, results/audit_summary.json, results/swap_evidence.csv
"""
import _bootstrap  # noqa: F401  (repo root as cwd, src/ on sys.path)
import json
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

RAW = "data/raw_dataset_gbk.csv"
ELEM = ["U", "Mo", "Nb", "Zr", "Pu"]
PH = ["ph_BCC", "ph_aU", "ph_beta", "ph_delta", "ph_gMo", "ph_gp", "ph_aZr", "ph_sPu"]
PH_NAMES = {"ph_BCC": "BCC (gamma)", "ph_aU": "alpha-U", "ph_beta": "beta-U", "ph_delta": "delta (UZr2)",
            "ph_gMo": "gamma-Mo (2nd bcc)", "ph_gp": "gamma' (U2Mo)", "ph_aZr": "alpha-Zr", "ph_sPu": "sigma/zeta-Pu"}
# phases that require a given element to be present (chemistry consistency)
PHASE_REQUIRES = {"ph_delta": ["U", "Zr"], "ph_gp": ["U", "Mo"], "ph_aZr": ["Zr"], "ph_sPu": ["Pu"],
                  "ph_aU": ["U"], "ph_beta": ["U"]}
T_MELT = {"U": 1405.3, "Mo": 2896.0, "Nb": 2750.0, "Zr": 2128.0, "Pu": 912.5}
L0 = 2.443e-8  # Sommerfeld Lorenz number, W Ohm K^-2

log = []


def add_log(row_id, action, field, old, new, reason):
    log.append(dict(row_id=int(row_id), action=action, field=field, old=old, new=new, reason=reason))


def load_raw():
    df = pd.read_csv(RAW, encoding="gbk")
    df.columns = ["T"] + ELEM + PH + ["k", "dtype", "ref"]
    df.insert(0, "row_id", np.arange(2, len(df) + 2))  # = line number in the original csv
    df["ref"] = df["ref"].str.strip()
    return df


def series_key(df):
    comp = df[ELEM].round(2).astype(str).agg("-".join, axis=1)
    return df["ref"].str[:40] + "|" + comp


def contiguous_runs(ids):
    runs, cur = [], [ids[0]]
    for a in ids[1:]:
        if a == cur[-1] + 1:
            cur.append(a)
        else:
            runs.append(cur); cur = [a]
    runs.append(cur)
    return runs


# ---------------------------------------------------------------------------------------------
def fix_phase_sums(df):
    """Phase fractions must sum to 1. For rows that don't, identify the mistyped fraction by
    comparison with linear interpolation from neighbouring temperatures of the same series."""
    s = df[PH].sum(axis=1)
    bad = df.index[(s - 1).abs() > 0.005]
    skey = series_key(df)
    for i in bad:
        sub = df[(skey == skey[i]) & (df.index != i)]
        sub = sub[((sub[PH].sum(axis=1) - 1).abs() <= 0.005)]
        nz = [p for p in PH if df.at[i, p] > 0]
        best, best_dev = None, -1
        for p in nz:
            if len(sub) >= 2:
                exp_val = np.interp(df.at[i, "T"], sub["T"].values, sub[p].values)
            else:
                exp_val = df.at[i, p] / s[i]
            dev = abs(df.at[i, p] - exp_val)
            if dev > best_dev:
                best, best_dev = p, dev
        old = df.at[i, best]
        new = round(1.0 - sum(df.at[i, p] for p in nz if p != best), 6)
        df.at[i, best] = new
        add_log(df.at[i, "row_id"], "fix_phase_fraction", best, old, new,
                f"phase fractions summed to {s[i]:.4f}; {PH_NAMES[best]} deviates most from neighbouring-T "
                f"interpolation (digit/decimal typo) -> set to 1 - sum(others)")
    # tiny round-off: renormalise
    s = df[PH].sum(axis=1)
    small = df.index[((s - 1).abs() > 1e-6) & ((s - 1).abs() <= 0.005)]
    for i in small:
        df.loc[i, PH] = df.loc[i, PH] / s[i]
    if len(small):
        add_log(-1, "renormalise_phases", "all", f"{len(small)} rows", "sum=1", "round-off (|sum-1|<=0.005)")
    return df


def fix_mo_nb_swap(df):
    """Detect calculated U-'Nb' rows whose phase constitution / values prove they are U-Mo."""
    calc = df[(df.dtype == "Calculation") & (df.Mo == 0) & (df.Nb > 0) & (df.Zr == 0) & (df.Pu == 0)]
    exp = df[df.dtype == "Experiment"]
    evidence = []
    swap_ids = []
    for comp, g in calc.groupby(calc[["U", "Nb"]].round(3).apply(tuple, axis=1)):
        for run in contiguous_runs(sorted(g.row_id.tolist())):
            r = df[df.row_id.isin(run)]
            has_gp = bool((r.ph_gp > 0).any())   # gamma' = U2Mo can only exist in U-Mo
            # agreement with experiments under the two hypotheses (|dx|<=1.5 at.%, |dT|<=40 K)
            def agree(elem_col):
                errs = []
                for _, row in r.iterrows():
                    m = exp[(exp[elem_col].sub(row.Nb).abs() <= 1.5) & (exp.U.sub(row.U).abs() <= 1.5)
                            & (exp["T"].sub(row["T"]).abs() <= 40)]
                    if elem_col == "Nb":
                        m = m[(m.Mo == 0)]
                    else:
                        m = m[(m.Nb == 0)]
                    m = m[(m.Zr == 0) & (m.Pu == 0)]
                    if len(m):
                        errs.append(np.log(row.k / m.k.mean()))
                return (np.sqrt(np.mean(np.square(errs))) if errs else np.nan, len(errs))
            rms_nb, n_nb = agree("Nb")
            rms_mo, n_mo = agree("Mo")
            # positive evidence required: U2Mo present, or BOTH hypotheses testable and Mo fits much better
            is_swapped = has_gp or (n_mo > 0 and n_nb > 0 and rms_mo < 0.5 * rms_nb)
            evidence.append(dict(U=comp[0], X=comp[1], rows=f"{run[0]}-{run[-1]}", n=len(run),
                                 contains_gamma_prime_U2Mo=has_gp,
                                 rms_log_dev_vs_exp_if_Nb=rms_nb, n_exp_match_Nb=n_nb,
                                 rms_log_dev_vs_exp_if_Mo=rms_mo, n_exp_match_Mo=n_mo,
                                 verdict="U-Mo (columns swapped)" if is_swapped else "U-Nb (as labelled)"))
            if is_swapped:
                swap_ids += run
    for rid in swap_ids:
        i = df.index[df.row_id == rid][0]
        old = (df.at[i, "Mo"], df.at[i, "Nb"])
        df.at[i, "Mo"], df.at[i, "Nb"] = old[1], old[0]
        add_log(rid, "swap_Mo_Nb", "Mo<->Nb", f"Mo={old[0]},Nb={old[1]}", f"Mo={old[1]},Nb={old[0]}",
                "calculated block labelled U-Nb is U-Mo: contains gamma'(U2Mo) and/or matches U-Mo/Mo experiments")
    return df, pd.DataFrame(evidence)


def chemistry_and_state_checks(df):
    drop = []
    for i, row in df.iterrows():
        present = {e for e in ELEM if row[e] > 0.05}
        for p, req in PHASE_REQUIRES.items():
            if row[p] > 1e-6 and not set(req) <= present:
                drop.append(i)
                add_log(row.row_id, "drop", p, row[p], None,
                        f"{PH_NAMES[p]} phase reported for an alloy without {req} (impossible constitution)")
        if len(present) == 1:
            e = present.pop()
            if row["T"] >= T_MELT[e]:
                drop.append(i)
                add_log(row.row_id, "drop", "T", row["T"], None,
                        f"pure {e} at T={row['T']} K is above its melting point ({T_MELT[e]} K): liquid")
    return df.drop(index=sorted(set(drop)))


def calc_vs_exp_conflicts(df, tol=0.25):
    exp = df[df.dtype == "Experiment"]
    drop = []
    for i, row in df[df.dtype == "Calculation"].iterrows():
        m = exp[(exp[ELEM].sub(row[ELEM]).abs().max(axis=1) <= 0.6) & (exp["T"].sub(row["T"]).abs() <= 30)]
        if len(m):
            ke = np.interp(row["T"], m["T"].values[np.argsort(m["T"].values)], m.k.values[np.argsort(m["T"].values)])
            dev = row.k / ke - 1
            if abs(dev) > tol:
                drop.append(i)
                add_log(row.row_id, "drop", "k", row.k, None,
                        f"calculated value deviates {100*dev:+.0f}% from experiment for the same composition/T "
                        f"(k_exp={ke:.1f}); experiment takes precedence (tol={int(tol*100)}%)")
    return df.drop(index=drop)


def _loo_scan(T, k, active, rel_tol):
    """Return (index, rel, kpred, nb_rel) of the worst point among `active`, or None."""
    worst = None
    idx = np.where(active)[0]
    for j in idx:
        m = active.copy(); m[j] = False
        Tm, km = T[m], k[m]
        def res(p):
            rho = p[0] + p[1] * (Tm / 1000) + p[2] * (Tm / 1000) ** 2
            return np.log(L0 * Tm / np.maximum(rho, 1e-12) * 1e8) - np.log(km)
        rho_guess = np.median(L0 * Tm / km) * 1e8
        p = least_squares(res, [rho_guess, 0.0, 0.0], loss="soft_l1", f_scale=0.05).x
        rho_j = p[0] + p[1] * (T[j] / 1000) + p[2] * (T[j] / 1000) ** 2
        kpred = L0 * T[j] / max(rho_j, 1e-12) * 1e8
        rel = k[j] / kpred - 1
        pos = list(idx).index(j)   # adjacent *active* temperatures (robust to kinks at transitions)
        nb = [idx[x] for x in (pos - 1, pos + 1) if 0 <= x < len(idx)]
        nb_rel = np.median([k[j] / k[x] - 1 for x in nb])
        if abs(rel) > rel_tol and abs(nb_rel) > rel_tol:
            if worst is None or abs(rel) > abs(worst[1]):
                worst = (j, rel, kpred, nb_rel)
    return worst


def intra_series_outliers(df, rel_tol=0.25):
    """Iterative leave-one-out physics fit within each measured series:
    rho_eff(T) = L0*T/k = a + b*T + c*T^2 (Wiedemann-Franz + Matthiessen, smooth in T).
    The single worst point is removed first and the scan repeated (prevents masking)."""
    flagged = []
    skey = series_key(df)
    for key, g in df.groupby(skey):
        if len(g) < 5:
            continue
        g = g.sort_values("T")
        T, k = g["T"].values, g.k.values
        active = np.ones(len(g), bool)
        while active.sum() >= 5:
            w = _loo_scan(T, k, active, rel_tol)
            if w is None:
                break
            j, rel, kpred, nb_rel = w
            flagged.append((g.index[j], rel, kpred, nb_rel))
            active[j] = False
    drop = []
    for i, rel, kpred, nb_rel in flagged:
        drop.append(i)
        add_log(df.at[i, "row_id"], "drop", "k", df.at[i, "k"], None,
                f"intra-series outlier: {100*rel:+.0f}% vs leave-one-out Wiedemann-Franz/Matthiessen fit "
                f"(k_fit={kpred:.1f}); {100*nb_rel:+.0f}% vs adjacent temperatures (likely transcription typo)")
    return df.drop(index=drop)


def composition_groups(df, tol=1.5):
    """Single-linkage clustering of compositions (at.%): same alloy from different sources -> same group."""
    comps = df[ELEM].values
    uniq = np.unique(np.round(comps, 3), axis=0)
    parent = list(range(len(uniq)))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for a in range(len(uniq)):
        for b in range(a + 1, len(uniq)):
            if np.abs(uniq[a] - uniq[b]).max() <= tol:
                parent[find(a)] = find(b)
    lab = {tuple(u): find(a) for a, u in enumerate(uniq)}
    g = np.array([lab[tuple(c)] for c in np.round(comps, 3)])
    _, g = np.unique(g, return_inverse=True)
    return g


def system_label(row):
    els = [e for e in ELEM if row[e] > 0.5]
    return "-".join(els) if els else "?"


if __name__ == "__main__":
    raw = load_raw()
    raw_out = raw.copy()
    raw_out["group"] = composition_groups(raw_out)
    raw_out["system"] = raw_out.apply(system_label, axis=1)
    raw_out.to_csv("data/data_raw.csv", index=False)

    df = raw.copy()
    comp_sum = df[ELEM].sum(axis=1)
    assert (comp_sum - 100).abs().max() < 0.01, "composition sums"
    n0 = len(df)
    df = fix_phase_sums(df)
    df, ev = fix_mo_nb_swap(df)
    ev.to_csv("results/swap_evidence.csv", index=False)
    df = chemistry_and_state_checks(df)
    df = calc_vs_exp_conflicts(df)
    df = intra_series_outliers(df)
    df = df.reset_index(drop=True)
    df["group"] = composition_groups(df)
    df["system"] = df.apply(system_label, axis=1)
    df.to_csv("data/data_filtered.csv", index=False)
    lg = pd.DataFrame(log)
    lg.to_csv("results/audit_log.csv", index=False)
    summ = dict(n_raw=n0, n_curated=len(df), n_dropped=int(lg[lg.action == "drop"].row_id.nunique()),
                n_swapped=int((lg.action == "swap_Mo_Nb").sum()),
                n_phase_fixed=int((lg.action == "fix_phase_fraction").sum()),
                n_groups_raw=int(raw_out.group.nunique()), n_groups_curated=int(df.group.nunique()),
                systems_curated=df.system.value_counts().to_dict(),
                dtype_curated=df.dtype.value_counts().to_dict())
    json.dump(summ, open("results/audit_summary.json", "w"), indent=2)
    pd.set_option("display.width", 250, "display.max_colwidth", 140)
    print(ev.to_string(index=False))
    print(lg[lg.action != "swap_Mo_Nb"].to_string(index=False))
    print(json.dumps(summ, indent=2))
