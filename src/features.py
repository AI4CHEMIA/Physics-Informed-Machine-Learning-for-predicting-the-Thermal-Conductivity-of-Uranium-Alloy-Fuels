"""
Physics/chemistry-based featurization for thermal conductivity of U-based metallic fuels.

Physical picture (metals): k = k_e + k_ph,  k_e = L0*T/rho  (Wiedemann-Franz),
rho = rho_0(x, phases) + rho_ph(T)  (Matthiessen),  rho_0 ~ sum_{i<j} x_i x_j W_ij  (Nordheim),
phonons scattered by mass fluctuations Gamma_M (Klemens) and strain (size mismatch delta_r).
"""
import numpy as np
import pandas as pd

ELEM = ["U", "Mo", "Nb", "Zr", "Pu"]
PH = ["ph_BCC", "ph_aU", "ph_beta", "ph_delta", "ph_gMo", "ph_gp", "ph_aZr", "ph_sPu"]
L0 = 2.443e-8  # W Ohm K^-2
PAIRS = [(a, b) for i, a in enumerate(ELEM) for b in ELEM[i + 1:]]

# ---- elemental properties --------------------------------------------------------------------
# pymatgen 2024 periodic_table (WebElements/CRC): M, chi(Pauling), Tm, rho_300, k_300, Vm, density, E
# Debye temperatures: Kittel, Introduction to Solid State Physics (U, Mo, Nb, Zr);
#                     Pu: 132 K, LANL neutron-diffraction value (literature range ~110-207 K by phase/method).
# VEC = s+d+f valence electrons; n_f = 5f electrons.
def elemental_table():
    try:
        from pymatgen.core.periodic_table import Element
        rows = {}
        for s in ELEM:
            e = Element(s)
            rows[s] = dict(M=float(e.atomic_mass), chi=float(e.X), Tm=float(e.melting_point),
                           rho300=float(e.electrical_resistivity) * 1e8,  # micro-Ohm cm
                           k300=float(e.thermal_conductivity), Vm=float(e.molar_volume),
                           dens=float(e.density_of_solid) / 1000.0, E=float(e.youngs_modulus))
        tab = pd.DataFrame(rows).T
    except Exception:  # frozen copy of the same values (pymatgen not installed)
        tab = pd.DataFrame({
            "M": [238.02891, 95.94, 92.90638, 91.224, 244.0], "chi": [1.38, 2.16, 1.6, 1.33, 1.28],
            "Tm": [1405.3, 2896.0, 2750.0, 2128.0, 912.5], "rho300": [28.0, 5.34, 15.2, 42.1, 150.0],
            "k300": [27.0, 139.0, 54.0, 23.0, 6.0], "Vm": [12.49, 9.38, 10.83, 14.02, 12.29],
            "dens": [19.05, 10.28, 8.57, 6.511, 19.816], "E": [208.0, 329.0, 105.0, 68.0, 96.0]}, index=ELEM)
    tab["ThetaD"] = pd.Series({"U": 207.0, "Mo": 450.0, "Nb": 275.0, "Zr": 291.0, "Pu": 132.0})
    tab["VEC"] = pd.Series({"U": 6, "Mo": 6, "Nb": 5, "Zr": 4, "Pu": 8}, dtype=float)
    tab["nf"] = pd.Series({"U": 3, "Mo": 0, "Nb": 0, "Zr": 0, "Pu": 6}, dtype=float)
    # Wigner-Seitz radius from molar volume (Angstrom)
    tab["rWS"] = (3 * tab["Vm"] * 1e-6 / (4 * np.pi * 6.02214076e23)) ** (1 / 3) * 1e10
    return tab.loc[ELEM]


ETAB = elemental_table()


def _x(df):
    x = df[ELEM].values.astype(float) / 100.0
    return x / x.sum(axis=1, keepdims=True)


def physics_descriptors(df):
    """Composition (+T) descriptors; no phase information."""
    x = _x(df)
    T = df["T"].values.astype(float)
    out = {}
    for e_i, e in enumerate(ELEM):
        out[f"x_{e}"] = x[:, e_i]
    for p in ["M", "chi", "VEC", "nf", "rWS", "ThetaD", "Tm", "rho300", "k300", "E", "dens"]:
        v = ETAB[p].values
        mean = x @ v
        out[f"mean_{p}"] = mean
        if p in ["chi", "VEC", "rWS", "E"]:
            out[f"dev_{p}"] = np.sqrt(np.maximum(x @ (v ** 2) - mean ** 2, 0))
    M, r = ETAB["M"].values, ETAB["rWS"].values
    out["Gamma_M"] = (x * (1 - M[None] / out["mean_M"][:, None]) ** 2).sum(1)   # Klemens mass fluctuation
    out["delta_r"] = np.sqrt((x * (1 - r[None] / out["mean_rWS"][:, None]) ** 2).sum(1))  # size mismatch
    out["S_conf"] = -(x * np.log(np.clip(x, 1e-12, 1))).sum(1)
    out["Nordheim"] = 1 - (x ** 2).sum(1)                                          # sum_i x_i(1-x_i)
    for a, b in PAIRS:
        ia, ib = ELEM.index(a), ELEM.index(b)
        out[f"xx_{a}{b}"] = x[:, ia] * x[:, ib]
    # Linde-type electronic disorder: VEC variance; 5f-electron density
    # temperature descriptors
    out["T"] = T
    out["invT"] = 1000.0 / T
    out["lnT"] = np.log(T)
    out["T_ThetaD"] = T / out["mean_ThetaD"]
    out["T_Tm"] = T / out["mean_Tm"]                       # homologous temperature
    # zero-parameter physics estimate: rule-of-mixtures resistivity (rho_i ~ T) with Mott-Ioffe-Regel
    # saturation (parallel-resistor, rho_sat = 150 uOhm cm) + Wiedemann-Franz
    rho_id = x @ ETAB["rho300"].values * (T / 300.0)
    rho_par = 1.0 / (1.0 / rho_id + 1.0 / 150.0)
    out["rho_ROM_T"] = rho_par
    out["kWF_ROM"] = L0 * T / (rho_par * 1e-8)
    return pd.DataFrame(out, index=df.index)


def phase_descriptors(df):
    f = df[PH].values.astype(float)
    out = {p: df[p].values.astype(float) for p in PH}
    out["f_bcc_total"] = df["ph_BCC"].values + df["ph_gMo"].values  # both A2 bcc (label-swap invariant)
    out["f_ordered"] = df["ph_delta"].values + df["ph_gp"].values   # ordered intermetallics UZr2, U2Mo
    out["n_phases"] = (f > 1e-6).sum(1).astype(float)
    out["S_phase"] = -(np.where(f > 0, f * np.log(np.clip(f, 1e-12, 1)), 0)).sum(1)
    return pd.DataFrame(out, index=df.index)


PAPER_FEATURES = ["T"] + ELEM + PH


def make_X(df, kind="phys"):
    """kind: 'paper' (14 raw features as in Lu et al.), 'phys' (physics + phases), 'phys_nophase'."""
    if kind == "paper":
        return df[PAPER_FEATURES].astype(float).copy()
    pdsc = physics_descriptors(df)
    if kind == "phys_nophase":
        return pdsc
    return pd.concat([pdsc, phase_descriptors(df)], axis=1)


# ---- physics-based target transforms -----------------------------------------------------------
def to_target(k, T, kind):
    if kind == "k":
        return np.asarray(k, float)
    if kind == "logk":
        return np.log(k)
    if kind == "rho":        # Wiedemann-Franz effective resistivity, micro-Ohm cm
        return L0 * np.asarray(T) / np.asarray(k) * 1e8
    if kind == "logrho":
        return np.log(L0 * np.asarray(T) / np.asarray(k) * 1e8)
    raise ValueError(kind)


def from_target(y, T, kind):
    if kind == "k":
        return np.asarray(y, float)
    if kind == "logk":
        return np.exp(y)
    if kind == "rho":
        return L0 * np.asarray(T) / (np.maximum(np.asarray(y), 1e-3) * 1e-8)
    if kind == "logrho":
        return L0 * np.asarray(T) / (np.exp(y) * 1e-8)
    raise ValueError(kind)


def fidelity_flag(df):
    """0 for experimental records (and for new alloys to be predicted), 1 for calculated records."""
    if "dtype" not in df:
        return np.zeros(len(df))
    return (df["dtype"].values == "Calculation").astype(float)
