"""
Conductivity cost of each solute in the gamma (bcc) field, from the design ensemble ENS-gamma (results of design.py) and
directly from the records.

  model : secant slope of ln k between 0 and 20 at.% solute (and 0-10 at.%), in % of k per at.%, at 873, 1073 and
          1273 K; uncertainty from the spread of the ensemble members (sd of ln k at the two end points).
          The secant is used instead of the dilute-limit slope because the tree members of the ensemble are
          piecewise constant over a few at.%.
  data  : the same secant slope computed from each binary record at 1040-1110 K against unalloyed U at 1073-1100 K.

Writes results/solute_costs.csv and results/solute_costs_data.csv.
"""
import _bootstrap  # noqa: F401  (repo root as cwd, src/ on sys.path)
import numpy as np
import pandas as pd

SOL = ["Zr", "Mo", "Nb", "Pu"]

if __name__ == "__main__":
    scan = pd.read_csv("results/design_binary_scans.csv")
    rows = []
    for (m, X, T), g in scan.groupby(["model", "solute", "T"]):
        g = g.set_index("x")
        for x1 in (10.0, 20.0):
            dln = np.log(g.k[x1]) - np.log(g.k[0.0])
            sd = np.hypot(g.sd_log[x1], g.sd_log[0.0])
            rows.append(dict(model=m, solute=X, T=T, range=f"0-{x1:.0f}", pct_per_at=-100 * dln / x1,
                             sd=100 * sd / x1, k0=g.k[0.0], k_end=g.k[x1]))
    C = pd.DataFrame(rows)
    C.to_csv("results/solute_costs.csv", index=False)
    d = pd.read_csv("data/data_filtered.csv")
    near = d[d["T"].between(1040, 1110)]
    u0 = near[near.U > 99.9].k.mean()
    chk = []
    for X in SOL:
        others = [e for e in SOL if e != X]
        b = near[(near[others].sum(axis=1) < 0.5) & (near[X] > 2) & (near[X] <= 26)]
        for _, r in b.iterrows():
            chk.append(dict(solute=X, x=r[X], T=r["T"], k=r.k, measured=r["dtype"] != "Calculation",
                            pct_per_at=-100 * np.log(r.k / u0) / r[X], k_U=u0))
    pd.DataFrame(chk).to_csv("results/solute_costs_data.csv", index=False)
    pd.set_option("display.width", 160)
    print(C[C.model == "ENS-g"].pivot_table(index="solute", columns=["T", "range"], values="pct_per_at").round(2))
    print(pd.DataFrame(chk).round(2).to_string(index=False))
