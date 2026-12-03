"""
Physics-structured neural network (PINN-style gray box) for k(T, x, phases), implemented in JAX.

Backbone (physics, bounded):
    rho_intr = sum_i x_i (a_i + b_i tau + d_i tau^2)          per-element intrinsic (Matthiessen), global params
    rho_exc  = N(x) * [W0(z) + W1(z) tau],  N = sum_i x_i(1-x_i),  W0,W1 = softplus(NN(z)) >= 0   (Nordheim)
    rho      = [ (rho_intr + rho_exc)^-1 + rho_sat^-1 ]^-1    Mott-Ioffe-Regel saturation
    k_ph     = [sum_i x_i c_i] * sigmoid(NN_c(z)) * 300/T     alloy phonon conductivity <= rule of mixtures
    k        = [ L0*T/rho + k_ph ] * exp(delta)                Wiedemann-Franz (+ small bounded residual)
  => L0*T/rho_sat <= k_e <= L0*T/rho_intr : alloying can only add scattering, so predictions for unseen
     alloys stay physically bounded. Pure elements have zero Nordheim excess by construction.
Physics-based loss:
    L = StudentT_NLL(log k; sigma_fidelity)                      robust, heteroscedastic (Exp vs Calc noise)
      + lam_mono * mean relu(-d rho_eff/dT)                     resistivity increases with T at fixed constitution
      + lam_add  * Matthiessen additivity on unlabeled U-rich ternary collocation points
                   rho0(U-a-b) = rho0(U-a) + rho0(U-b) - rho0(U)    (dilute-limit additivity of impurity scattering)
      + lam_res  * mean delta^2                                  minimal data-driven correction (APHYNITY-style)
      + weight decay
A deep ensemble (M members, vmapped) provides epistemic uncertainty.
"""
import os
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2")
import numpy as np
import jax
import jax.numpy as jnp
import optax
from features import make_X, ELEM, PH, L0, fidelity_flag

jax.config.update("jax_enable_x64", False)

COMP_FEATS = ["x_U", "x_Mo", "x_Nb", "x_Zr", "x_Pu", "Nordheim", "Gamma_M", "delta_r", "mean_VEC", "dev_VEC",
              "dev_chi", "mean_rWS", "mean_nf", "mean_ThetaD", "mean_Tm", "S_conf",
              "xx_UMo", "xx_UNb", "xx_UZr", "xx_UPu", "xx_MoNb", "xx_NbZr"]
PHASE_FEATS = PH + ["f_bcc_total", "f_ordered", "n_phases", "S_phase"]


def _glorot(key, shape):
    lim = np.sqrt(6.0 / (shape[0] + shape[1]))
    return jax.random.uniform(key, shape, minval=-lim, maxval=lim)


# per-element intrinsic priors (micro-Ohm cm; tau = T/1000): rho_i ~ rho300_i * T/300, Pu ~ flat ~140
_A0 = np.array([2.0, 0.5, 0.5, 2.0, 140.0]); _B0 = np.array([93.0, 17.8, 50.7, 140.0, 0.0])
_C0 = np.array([5.0, 20.0, 5.0, 5.0, 2.0])
_PRIOR_SIG = dict(a=np.array([20, 20, 20, 20, 50.0]), b=np.array([60, 60, 60, 60, 60.0]), d=np.full(5, 20.0),
                  c=np.full(5, 20.0))
_SC = dict(a=50.0, b=100.0, d=20.0, c=20.0)   # O(1) optimizer scale for element parameters


def _elem(p, q):
    return _SC[q] * jax.nn.softplus(p["e" + q])


def _isp(v):  # inverse softplus
    v = np.maximum(np.asarray(v, float), 1e-3)
    return np.log(np.expm1(v))


def init_params(key, d_in, width=64, n_extra=0):
    ks = jax.random.split(key, 6)
    return {
        "W1": _glorot(ks[0], (d_in, width)), "b1": jnp.zeros(width),
        "W2": _glorot(ks[1], (width, width)), "b2": jnp.zeros(width),
        "Wh": _glorot(ks[2], (width, 3)) * 0.1, "bh": jnp.array([1.0, -1.0, 1.0]),
        "ea": jnp.asarray(_isp(_A0 / _SC["a"]), jnp.float32), "eb": jnp.asarray(_isp(_B0 / _SC["b"]), jnp.float32),
        "ed": jnp.asarray(_isp(np.full(5, 1.0) / _SC["d"]), jnp.float32), "ec": jnp.asarray(_isp(_C0 / _SC["c"]), jnp.float32),
        # residual net takes [h, tau] (+ fidelity flag for the multi-fidelity variant)
        "Wr1": _glorot(ks[3], (width + 1 + n_extra, 16)) * 0.1, "br1": jnp.zeros(16),
        "Wr2": jnp.zeros((16, 1)), "br2": jnp.zeros(1),
        "rsat": jnp.array(1.0),          # rho_sat = 200*softplus(.)/softplus(1)
        "log_sig": jnp.array([-3.0, -3.0]),  # per-fidelity noise in log k: [Experiment, Calculation]
    }


def _heads(p, z):
    """returns hidden h, Nordheim coefficients W0 (uOhm cm), W1 (uOhm cm per 1000 K), phonon factor in [0,1]"""
    h = jax.nn.silu(z @ p["W1"] + p["b1"])
    h = jax.nn.silu(h @ p["W2"] + p["b2"])
    o = h @ p["Wh"] + p["bh"]
    return h, 300.0 * jax.nn.softplus(o[:, 0]), 100.0 * jax.nn.softplus(o[:, 1]), jax.nn.sigmoid(o[:, 2])


def forward(p, z, T, x, with_aux=False, fid=None):
    """z: standardized descriptors; T: K; x: atomic fractions (n,5) in ELEM order."""
    h, W0, W1, fph = _heads(p, z)
    tau = T / 1000.0
    a, b, d, c = (_elem(p, q) for q in ("a", "b", "d", "c"))
    rho_intr = x @ a + (x @ b) * tau + (x @ d) * tau ** 2 + 0.3
    N = 1.0 - jnp.sum(x ** 2, 1)
    rho_exc = N * (W0 + W1 * tau)
    rsat = 200.0 * jax.nn.softplus(p["rsat"]) / jax.nn.softplus(1.0)
    rho = 1.0 / (1.0 / (rho_intr + rho_exc) + 1.0 / rsat)
    k_e = L0 * T / (rho * 1e-8)
    k_ph = (x @ c) * fph * (300.0 / T)
    r_in = jnp.concatenate([h, tau[:, None]] + ([] if fid is None else [fid[:, None]]), 1)
    delta = 0.25 * jnp.tanh((jax.nn.silu(r_in @ p["Wr1"] + p["br1"]) @ p["Wr2"] + p["br2"])[:, 0])
    k = (k_e + k_ph) * jnp.exp(delta)
    if with_aux:
        return k, dict(rho_intr=rho_intr, rho_exc=rho_exc, W0=W0, W1=W1, rho=rho, k_e=k_e * jnp.exp(delta),
                       k_ph=k_ph * jnp.exp(delta), delta=delta, rsat=rsat + 0 * T, N=N)
    return k


def student_t_nll(r, log_sig, nu=4.0):
    s2 = jnp.exp(2 * log_sig)
    return log_sig + 0.5 * (nu + 1) * jnp.log1p(r ** 2 / (nu * s2))


class PINN:
    def __init__(self, feats="phys", n_members=4, width=48, steps=3000, lr=3e-3, wd=1e-4,
                 lam_mono=1.0, lam_add=0.3, lam_res=1.0, n_coll=256, seed=0, physics_loss=True, fidelity=False):
        self.__dict__.update(locals()); del self.__dict__["self"]
        if not physics_loss:
            self.lam_mono = self.lam_add = 0.0

    # -------------------------------------------------------------------------------------------
    def _Z(self, df):
        X = make_X(df, self.feats)
        cols = COMP_FEATS + (PHASE_FEATS if self.feats == "phys" else [])
        return X[cols].values.astype(np.float32)

    def _collocation(self, rng):
        """U-rich ternaries (and their binary/unary references) in the single-phase gamma field."""
        n = self.n_coll
        solutes = ["Mo", "Nb", "Zr", "Pu"]
        a = rng.integers(0, 4, n); b = (a + rng.integers(1, 4, n)) % 4
        xa, xb = rng.uniform(0.01, 0.15, n), rng.uniform(0.01, 0.15, n)
        T = rng.uniform(1050, 1400, n)
        def frame(xa_, xb_):
            import pandas as pd
            rows = np.zeros((n, 5))
            rows[np.arange(n), 1 + a] += xa_
            rows[np.arange(n), 1 + b] += xb_
            rows[:, 0] = 1 - rows[:, 1:].sum(1)
            df = pd.DataFrame(rows * 100, columns=ELEM)
            df["T"] = T
            for p in PH:
                df[p] = 0.0
            df["ph_BCC"] = 1.0
            return df
        frames = [frame(xa, xb), frame(xa, 0 * xb), frame(0 * xa, xb)]
        return [((self._Z(f) - self.mu) / self.sd, self._x(f), f["T"].values.astype(np.float32)) for f in frames]

    @staticmethod
    def _x(df):
        x = df[ELEM].values.astype(np.float32) / 100.0
        return x / x.sum(1, keepdims=True)

    def fit(self, df):
        Z = self._Z(df)
        self.mu, self.sd = Z.mean(0), Z.std(0) + 1e-6
        Zs = jnp.asarray((Z - self.mu) / self.sd)
        T = jnp.asarray(df["T"].values.astype(np.float32))
        X = jnp.asarray(self._x(df))
        y = jnp.asarray(np.log(df.k.values).astype(np.float32))
        fid = jnp.asarray((df["dtype"].values == "Calculation").astype(np.int32)) if "dtype" in df else jnp.zeros(len(df), jnp.int32)
        rng = np.random.default_rng(self.seed)
        coll = [tuple(jnp.asarray(a) for a in c) for c in self._collocation(rng)]
        pri = {q: (jnp.asarray(v0, jnp.float32), jnp.asarray(_PRIOR_SIG[q], jnp.float32))
               for q, v0 in (("a", _A0), ("b", _B0), ("d", np.zeros(5)), ("c", _C0))}
        lam_mono, lam_add, lam_res, wd = self.lam_mono, self.lam_add, self.lam_res, self.wd
        F = jnp.asarray(fidelity_flag(df), jnp.float32) if self.fidelity else None
        Fc = jnp.zeros(self.n_coll, jnp.float32) if self.fidelity else None

        def loss_fn(p):
            k, aux = forward(p, Zs, T, X, with_aux=True, fid=F)
            r = jnp.log(k) - y
            nll = jnp.mean(student_t_nll(r, p["log_sig"][fid]))
            # monotone effective resistivity: d(L0 T / k)/dT >= 0 at fixed constitution
            rho_eff = lambda TT: L0 * TT / forward(p, Zs, TT, X, fid=F) * 1e8
            _, drho = jax.jvp(rho_eff, (T,), (jnp.ones_like(T),))
            l_mono = jnp.mean(jax.nn.relu(-drho * 1000.0) / 10.0)
            # Matthiessen additivity of Nordheim excess scattering (dilute limit), unlabeled ternaries
            ex = [forward(p, zc, tc, xc, with_aux=True, fid=Fc)[1]["rho_exc"] for zc, xc, tc in coll]
            l_add = jnp.mean(((ex[0] - (ex[1] + ex[2])) / 10.0) ** 2)
            l_res = jnp.mean(aux["delta"] ** 2)
            l2 = sum(jnp.sum(p[w] ** 2) for w in ["W1", "W2", "Wh", "Wr1", "Wr2"])
            l_pri = sum(jnp.sum(((_elem(p, q) - v0) / sg) ** 2) for q, (v0, sg) in pri.items())
            return nll + lam_mono * l_mono + lam_add * l_add + lam_res * l_res + wd * l2 + 1e-3 * l_pri

        sched = optax.cosine_decay_schedule(self.lr, self.steps, alpha=0.03)
        opt = optax.adam(sched)

        def train_one(key):
            p = init_params(key, Zs.shape[1], self.width, n_extra=1 if self.fidelity else 0)
            st = opt.init(p)
            def step(carry, _):
                p, st = carry
                l, g = jax.value_and_grad(loss_fn)(p)
                upd, st = opt.update(g, st, p)
                return (optax.apply_updates(p, upd), st), l
            (p, st), ls = jax.lax.scan(step, (p, st), None, length=self.steps)
            return p, ls

        keys = jax.random.split(jax.random.PRNGKey(self.seed), self.n_members)
        self.params, self.losses = jax.jit(jax.vmap(train_one))(keys)
        return self

    def predict(self, df, return_std=False, return_aux=False):
        Zs = jnp.asarray((self._Z(df) - self.mu) / self.sd)
        T = jnp.asarray(df["T"].values.astype(np.float32))
        X = jnp.asarray(self._x(df))
        F = jnp.asarray(fidelity_flag(df), jnp.float32) if getattr(self, "fidelity", False) else None
        if return_aux:
            k, aux = jax.vmap(lambda p: forward(p, Zs, T, X, with_aux=True, fid=F))(self.params)
            aux = {kk: np.asarray(v).mean(0) for kk, v in aux.items()}
        else:
            k = jax.vmap(lambda p: forward(p, Zs, T, X, fid=F))(self.params)
        lk = np.log(np.asarray(k))
        kp = np.exp(lk.mean(0))
        if return_aux:
            return kp, aux
        return (kp, lk.std(0)) if return_std else kp

    def element_params(self):
        out = {}
        for q in ("ea", "eb", "ed", "ec"):
            v = np.asarray(jax.vmap(lambda p: _elem(p, q[1]))(self.params)).mean(0)
            out[q[1]] = dict(zip(ELEM, np.round(v, 2)))
        return out

    def noise_levels(self):
        return np.exp(np.asarray(self.params["log_sig"])).mean(0)   # [Experiment, Calculation]
