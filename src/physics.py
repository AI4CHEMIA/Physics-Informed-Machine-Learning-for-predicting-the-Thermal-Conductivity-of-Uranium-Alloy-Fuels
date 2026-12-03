"""
Parametric physics baseline (gray-box, ~50 interpretable parameters, fitted in-fold):

  rho_intr = sum_i x_i (a_i + b_i tau + d_i tau^2)                            [Matthiessen, intrinsic]
  rho_exc  = sum_{i<j} x_i x_j W_ij [1 + s_ij (x_i - x_j)],  W>=0, |s|<=1       [Nordheim / Redlich-Kister,
                                                                                  non-negative by construction]
           + sum_p phi_p P_p                                                    [phase-specific scattering]
  rho_id   = rho_intr + softplus(rho_exc)                                      [rho_id >= rho_intr > 0]
  rho = (1/rho_id + 1/rho_sat)^-1                                               [Mott-Ioffe-Regel saturation]
  k   = L0 T / rho + sum_i x_i c_i (300/T)                                      [Wiedemann-Franz + phonons]
  (tau = T/1000 K; rho in micro-Ohm cm)

The binary pair parameters W_ij, V_ij extrapolate to multicomponent alloys exactly like CALPHAD's
Muggianu scheme, which is what makes the model useful for ternary/quaternary design.
"""
import numpy as np
from scipy.optimize import least_squares
from features import ELEM, PH, PAIRS, L0, ETAB


class PhysicsBaseline:
    def __init__(self, use_phases=True, prior_scale=0.05, f_scale=0.05):
        self.use_phases = use_phases
        self.prior_scale = prior_scale
        self.f_scale = f_scale
        ne, npair, nph = len(ELEM), len(PAIRS), len(PH)
        self.slices = {}
        off = 0
        for name, n in [("a", ne), ("b", ne), ("d", ne), ("c", ne), ("W", npair), ("V", npair), ("rsat", 1),
                        ("P", nph if use_phases else 0)]:
            self.slices[name] = slice(off, off + n); off += n
        self.n = off
        rho300 = ETAB["rho300"].values
        # weak priors (theta0, sigma) and bounds
        th0, sig, lo, hi = np.zeros(off), np.ones(off), np.zeros(off), np.ones(off)
        def setp(name, v0, s, l, h):
            sl = self.slices[name]; th0[sl] = v0; sig[sl] = s; lo[sl] = l; hi[sl] = h
        setp("a", np.where(np.array(ELEM) == "Pu", 140.0, 2.0), np.where(np.array(ELEM) == "Pu", 50.0, 20.0), 0, 400)
        setp("b", np.where(np.array(ELEM) == "Pu", 0.0, rho300 / 0.3), 60.0, 0, 600)
        setp("d", 0.0, 20.0, 0, 200)
        setp("c", 10.0, 20.0, 0, 200)
        setp("W", 300.0, 400.0, 0, 4000)
        setp("V", 0.0, 0.5, -1, 1)          # s_ij: RK asymmetry as fraction of W_ij
        setp("rsat", 250.0, 150.0, 80, 2000)
        if use_phases:
            setp("P", 0.0, 50.0, -300, 600)
        self.th0, self.sig, self.lo, self.hi = th0, sig, lo, hi
        self.theta = th0.copy()

    # ------------------------------------------------------------------------------------------
    def _parts(self, df):
        x = df[ELEM].values.astype(float) / 100.0
        x = x / x.sum(1, keepdims=True)
        T = df["T"].values.astype(float)
        xx = np.stack([x[:, ELEM.index(a)] * x[:, ELEM.index(b)] for a, b in PAIRS], 1)
        dx = np.stack([x[:, ELEM.index(a)] - x[:, ELEM.index(b)] for a, b in PAIRS], 1)
        phi = df[PH].values.astype(float) if self.use_phases else None
        return x, T, xx, dx, phi

    def _forward(self, th, parts, return_rho=False):
        x, T, xx, dx, phi = parts
        s = self.slices
        tau = T / 1000.0
        rho_intr = (x * (th[s["a"]][None] + th[s["b"]][None] * tau[:, None] + th[s["d"]][None] * tau[:, None] ** 2)).sum(1)
        rho_exc = (xx * th[s["W"]][None] * (1.0 + th[s["V"]][None] * dx)).sum(1)
        if self.use_phases:
            rho_exc = rho_exc + phi @ th[s["P"]]
        rho_id = np.maximum(rho_intr, 0.5) + 5.0 * np.logaddexp(0.0, rho_exc / 5.0)   # smooth softplus
        rho = 1.0 / (1.0 / rho_id + 1.0 / th[s["rsat"]][0])
        k_e = L0 * T / (rho * 1e-8)
        k_ph = (x * th[s["c"]][None]).sum(1) * (300.0 / T)
        if return_rho:
            return k_e + k_ph, rho, k_e, k_ph
        return k_e + k_ph

    def fit(self, df, k):
        parts = self._parts(df)
        logk = np.log(np.asarray(k, float))
        def res(th):
            kp = self._forward(th, parts)
            r_data = np.log(np.maximum(kp, 1e-6)) - logk
            r_prior = self.prior_scale * (th - self.th0) / self.sig
            return np.concatenate([r_data, r_prior])
        x0 = np.clip(self.th0, self.lo + 1e-9, self.hi - 1e-9)
        sol = least_squares(res, x0, bounds=(self.lo, self.hi), loss="soft_l1", f_scale=self.f_scale,
                            max_nfev=4000, x_scale="jac")
        self.theta = sol.x
        self.success = sol.success
        return self

    def predict(self, df):
        return self._forward(self.theta, self._parts(df))

    def decompose(self, df):
        k, rho, k_e, k_ph = self._forward(self.theta, self._parts(df), return_rho=True)
        return dict(k=k, rho=rho, k_e=k_e, k_ph=k_ph)

    def params(self):
        s = self.slices
        out = {}
        for i, e in enumerate(ELEM):
            out[f"a_{e}"] = self.theta[s["a"]][i]; out[f"b_{e}"] = self.theta[s["b"]][i]
            out[f"d_{e}"] = self.theta[s["d"]][i]; out[f"c_{e}"] = self.theta[s["c"]][i]
        for j, (a, b) in enumerate(PAIRS):
            out[f"W_{a}{b}"] = self.theta[s["W"]][j]; out[f"s_{a}{b}"] = self.theta[s["V"]][j]
        out["rho_sat"] = self.theta[s["rsat"]][0]
        if self.use_phases:
            for j, p in enumerate(PH):
                out[f"P_{p}"] = self.theta[s["P"]][j]
        return out
