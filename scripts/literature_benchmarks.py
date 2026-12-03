"""
Benchmarks against published models and errors by alloy system, from the stored predictions only (no refitting).

  results/p2_by_system.csv           leave-alloy-out (P2) error of selected models for each alloy system
  results/literature_benchmarks.json
      kim2014_UZr    the U–Zr correlation of Kim et al., J. Nucl. Mater. 445 (2014) 272, Eqs. (1), (2), (13), (14),
                     evaluated on the measured U–Zr records within its range (255-1173 K), against the P1 and P2
                     predictions of this work for the same records
      zhou2021_bcc   measured bcc (CALPHAD bcc fraction >= 0.99) binary U–Zr, U–Nb and U–Mo records: P2 error of this
                     work, next to the RMSE reported by Zhou et al., Materialia 15 (2021) 100990, for their (similar,
                     not identical) set of measured bcc data
"""
import _bootstrap  # noqa: F401  (repo root as cwd, src/ on sys.path)
import json
import numpy as np
import pandas as pd
from predstore import p1_predictions, p2_predictions
from evalcore import alloy_system, SYSTEM_ORDER

M_U, M_ZR = 238.029, 91.224
MODELS = {"RFR": "RFR", "XGB-raw": "XGB", "GP-F-noprior": "GP, no prior", "PB-np": "PB-np", "GPR-D-np-FH": "GP-FH",
          "ENS-npF": "ENS-F"}
ZHOU_RMSE = {"U–Zr": 1.40, "U–Nb": 2.62, "U–Mo": 1.52}          # Zhou et al. (2021), Section 3.2


def kim2014_uzr(x_zr_at, T):
    """Kim et al. (2014): k of U–Zr (W/m/K) from the Zr weight fraction w and T (K); Eqs. (1), (2), (13), (14)."""
    x = np.asarray(x_zr_at, float) / 100.0
    w = x * M_ZR / (x * M_ZR + (1 - x) * M_U)
    T = np.asarray(T, float)
    kU = 21.73 + 1.591e-2 * T + 5.907e-6 * T ** 2
    kZr = 8.853 + 7.082e-3 * T + 2.533e-6 * T ** 2 + 2.992e3 / T
    kc = -102.0 + 200.1 * w - 109.2 * w ** 2 + 9.435e-3 * T + 3.459e-5 * T ** 2 - 0.02093 * w * T
    s = np.sqrt(1 - w)
    return (1 - s) * kZr + s * ((1 - w) * kU + w * kc)


def err(y, p):
    m = np.isfinite(p)
    e = p[m] - y[m]
    return dict(n=int(m.sum()), RMSE=float(np.sqrt(np.mean(e ** 2))), MAE=float(np.mean(np.abs(e))),
                MAPE=float(100 * np.mean(np.abs(e) / y[m])), bias=float(np.mean(e)))


def p1_mean_per_record(P, n):
    s, c = np.zeros(n), np.zeros(n)
    for _, (i, p) in P.items():
        s[i] += p; c[i] += 1
    return np.where(c > 0, s / np.maximum(c, 1), np.nan)


if __name__ == "__main__":
    d = pd.read_csv("data/data_filtered.csv")
    y, n = d.k.values, len(d)
    sysl = alloy_system(d)
    meas = d.dtype.values != "Calculation"
    P1, P2 = p1_predictions(), p2_predictions(n)

    rows = []
    for m, lab in MODELS.items():
        for r, p in sorted(P2[m].items()):
            for s in SYSTEM_ORDER:
                sel = sysl == s
                if sel.sum():
                    rows.append(dict(model=lab, rep=r, system=s, **err(y[sel], p[sel])))
    tab = pd.DataFrame(rows).groupby(["model", "system"], sort=False)[["n", "RMSE", "MAE", "MAPE", "bias"]].mean().reset_index()
    tab.to_csv("results/p2_by_system.csv", index=False)

    out = {}
    uzr = (sysl == "U–Zr") & meas & (d["T"].values >= 255) & (d["T"].values <= 1173)
    kim = kim2014_uzr(d.Zr.values, d["T"].values)
    out["kim2014_UZr"] = {"records": int(uzr.sum()), "T_range": [float(d["T"][uzr].min()), float(d["T"][uzr].max())],
                          "Kim2014": err(y[uzr], kim[uzr]),
                          "GP-FH_P1": err(y[uzr], p1_mean_per_record(P1["GPR-D-np-FH"], n)[uzr])}
    for m, lab in MODELS.items():
        out["kim2014_UZr"][f"{lab}_P2"] = {k: float(np.mean([err(y[uzr], p[uzr])[k] for p in P2[m].values()]))
                                          for k in ("RMSE", "MAE", "MAPE", "bias")}
    out["zhou2021_bcc"] = {}
    for s in ("U–Zr", "U–Nb", "U–Mo"):
        sel = (sysl == s) & meas & (d.ph_BCC.values >= 0.99)
        entry = {"records": int(sel.sum()), "Zhou2021_reported_RMSE": ZHOU_RMSE[s],
                 "compositions_at_pct": sorted({float(round(v, 1)) for v in d.loc[sel, s.split("–")[1]]})}
        for m, lab in MODELS.items():
            entry[f"{lab}_P2_RMSE"] = float(np.mean([err(y[sel], p[sel])["RMSE"] for p in P2[m].values()]))
        out["zhou2021_bcc"][s] = entry
    json.dump(out, open("results/literature_benchmarks.json", "w"), indent=1)
    pd.set_option("display.width", 160)
    print(tab.pivot(index="system", columns="model", values="RMSE").reindex(SYSTEM_ORDER).round(2))
    print(json.dumps(out, indent=1, ensure_ascii=False))
