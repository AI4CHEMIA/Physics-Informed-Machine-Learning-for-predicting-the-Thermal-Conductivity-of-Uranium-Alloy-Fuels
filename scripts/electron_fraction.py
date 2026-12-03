"""Electronic share of the heat current predicted by the physics prior, k_e / k = 1 - k_ph / k.

Fits the phase-aware physics prior (PB) to all records of the filtered dataset, exactly as explain_finish.py does,
and reports the fraction of the conductivity carried by electrons (Wiedemann-Franz term) for the U-rich records
(x_U >= 50 at.%) and for all records, overall and by temperature range. Writes results/electron_fraction.json.
"""
import _bootstrap  # noqa: F401  (repo root as cwd, src/ on sys.path)
import json
import numpy as np
import pandas as pd
from physics import PhysicsBaseline

d = pd.read_csv("data/data_filtered.csv")
pb = PhysicsBaseline(use_phases=True).fit(d, d.k.values)
dec = pb.decompose(d)
frac = dec["k_e"] / dec["k"]
out = {}
for name, sel in [("all", np.ones(len(d), bool)), ("U_rich", d.U.values >= 50)]:
    f, T = frac[sel], d["T"].values[sel]
    out[name] = dict(n=int(sel.sum()), mean=float(f.mean()), min=float(f.min()), median=float(np.median(f)),
                     T_le_400_mean=float(f[T <= 400].mean()), T_ge_600_mean=float(f[T >= 600].mean()),
                     T_ge_600_min=float(f[T >= 600].min()))
json.dump(out, open("results/electron_fraction.json", "w"), indent=1)
print(json.dumps(out, indent=1))
