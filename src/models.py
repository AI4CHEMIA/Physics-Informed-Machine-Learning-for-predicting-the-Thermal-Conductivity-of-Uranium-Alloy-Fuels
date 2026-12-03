"""
Model zoo with a uniform interface:  m.fit(df_train) ; m.predict(df) -> k (W/m/K)
  - Paper re-implementations: OLS, SVR, RFR, MLP on the 14 raw features (Lu et al. 2023)
  - Physics-informed: PB (parametric baseline), GBM/ET on physics features with Wiedemann-Franz target,
    Delta-learning GBM on top of PB, GPR with physics mean, PINN (see pinn.py), ensembles.
"""
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as C, RBF, DotProduct
import xgboost as xgb
import lightgbm as lgb

from features import make_X, to_target, from_target, ELEM, PH, PAPER_FEATURES, fidelity_flag
from physics import PhysicsBaseline
from noise import fidelity_noise, plugin_log_variance

warnings.filterwarnings("ignore")
N_JOBS = 2


# ------------------------------------------------------------------------------------------------
class PaperModel:
    """Re-implementation of the four regressors compared in Lu et al. (2023): raw 14 features,
    target k, scikit-learn defaults where the paper gives no hyper-parameters."""
    def __init__(self, name, seed=0):
        self.name, self.seed = name, seed

    def _make(self):
        if self.name == "OLS":
            return make_pipeline(StandardScaler(), LinearRegression())
        if self.name == "SVR":
            return make_pipeline(StandardScaler(), SVR())
        if self.name == "RFR":
            return RandomForestRegressor(n_estimators=100, random_state=self.seed, n_jobs=N_JOBS)
        if self.name == "MLP":
            return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(100, 100), max_iter=3000,
                                                                random_state=self.seed))
        raise ValueError(self.name)

    def fit(self, df):
        self.m = self._make().fit(df[PAPER_FEATURES].values, df.k.values)
        return self

    def predict(self, df):
        return np.maximum(self.m.predict(df[PAPER_FEATURES].values), 0.1)


# ------------------------------------------------------------------------------------------------
TREE_DROP = ["invT", "lnT", "kWF_ROM"]           # monotone transforms of T are redundant for trees
MONO_UP = ["T", "T_ThetaD", "T_Tm", "rho_ROM_T"]   # rho_eff increases with T at fixed constitution


def tree_X(df, kind):
    X = make_X(df, kind)
    return X.drop(columns=[c for c in TREE_DROP if c in X.columns])


class PhysGBM:
    """Gradient boosting on physics features. target in {'k','logk','rho','logrho'};
    delta=True -> learns log-residual w.r.t. the in-fold physics baseline (Delta-learning)."""
    def __init__(self, algo="xgb", target="logrho", feats="phys", delta=False, monotone=True, seed=0,
                 n_estimators=800, lr=0.03, max_depth=5, pb_feature=False, fidelity=False):
        self.__dict__.update(locals()); del self.__dict__["self"]

    def _X(self, df):
        X = tree_X(df, self.feats)
        if self.pb_feature or self.delta:
            X = X.assign(logk_PB=np.log(self.pb.predict(df)))
        if getattr(self, "fidelity", False):  # multi-fidelity: data-type flag (0 = experiment, 1 = calculation)
            X = X.assign(is_calc=fidelity_flag(df))
        return X

    def fit(self, df):
        if self.pb_feature or self.delta:
            self.pb = PhysicsBaseline(use_phases=(self.feats == "phys")).fit(df, df.k.values)
        X = self._X(df)
        if self.delta:
            y = np.log(df.k.values) - X["logk_PB"].values
        else:
            y = to_target(df.k.values, df["T"].values, self.target)
        mono = None
        if self.monotone and not self.delta and self.target in ("rho", "logrho"):
            mono = tuple(1 if c in MONO_UP else 0 for c in X.columns)
        if self.algo == "xgb":
            self.m = xgb.XGBRegressor(n_estimators=self.n_estimators, learning_rate=self.lr, max_depth=self.max_depth,
                                      subsample=0.8, colsample_bytree=0.8, min_child_weight=2, reg_lambda=1.0,
                                      monotone_constraints=mono, random_state=self.seed, n_jobs=N_JOBS,
                                      tree_method="hist")
        else:
            self.m = lgb.LGBMRegressor(n_estimators=self.n_estimators, learning_rate=self.lr, num_leaves=15,
                                       max_depth=self.max_depth, subsample=0.8, subsample_freq=1,
                                       colsample_bytree=0.8, min_child_samples=5, reg_lambda=1.0,
                                       monotone_constraints=list(mono) if mono else None,
                                       random_state=self.seed, n_jobs=N_JOBS, verbose=-1)
        self.cols = list(X.columns)
        self.m.fit(X.values, y)
        return self

    def predict(self, df):
        X = self._X(df)[self.cols]
        y = self.m.predict(X.values)
        if self.delta:
            return np.exp(X["logk_PB"].values + y)
        return np.maximum(from_target(y, df["T"].values, self.target), 0.1)


class PhysET:
    def __init__(self, target="logrho", feats="phys", delta=False, seed=0, n_estimators=600):
        self.__dict__.update(locals()); del self.__dict__["self"]

    def _X(self, df):
        X = tree_X(df, self.feats)
        if self.delta:
            X = X.assign(logk_PB=np.log(self.pb.predict(df)))
        return X

    def fit(self, df):
        if self.delta:
            self.pb = PhysicsBaseline(use_phases=(self.feats == "phys")).fit(df, df.k.values)
        X = self._X(df)
        y = (np.log(df.k.values) - X["logk_PB"].values) if self.delta else to_target(df.k.values, df["T"].values, self.target)
        self.m = ExtraTreesRegressor(n_estimators=self.n_estimators, min_samples_leaf=1, max_features=0.5,
                                     random_state=self.seed, n_jobs=N_JOBS).fit(X.values, y)
        self.cols = list(X.columns)
        return self

    def predict(self, df):
        X = self._X(df)[self.cols]
        y = self.m.predict(X.values)
        if self.delta:
            return np.exp(X["logk_PB"].values + y)
        return np.maximum(from_target(y, df["T"].values, self.target), 0.1)


# ------------------------------------------------------------------------------------------------
GP_FEATS = ["x_Mo", "x_Nb", "x_Zr", "x_Pu", "lnT", "Nordheim"]
GP_PHASE = ["f_bcc_total", "f_ordered", "ph_aU"]


class PhysGPR:
    """Gaussian process on the log-residual of the physics baseline (physics mean function),
    ARD Matern + white noise. Returns predictive std (in log k) for UQ.
      fidelity=True : data-type flag as an extra ARD input (multi-fidelity GP; its length-scale sets the
                      correlation between experimental and calculated records). Prediction for a new alloy
                      is made at the experimental fidelity.
      hetero=True   : fixed per-record noise from a model-free difference-based estimate on the training
                      records (relative for experiments, absolute/rounding-limited for calculations), on top of
                      the learned white-noise term."""
    def __init__(self, feats="phys", seed=0, restarts=0, fidelity=False, hetero=False, nu=2.5):
        self.__dict__.update(locals()); del self.__dict__["self"]

    def _X(self, df):
        X = make_X(df, self.feats)
        cols = GP_FEATS + (GP_PHASE if self.feats == "phys" else [])
        X = X[cols].values
        if getattr(self, "fidelity", False):
            X = np.column_stack([X, fidelity_flag(df)])
        return X

    def fit(self, df):
        self.pb = PhysicsBaseline(use_phases=(self.feats == "phys")).fit(df, df.k.values)
        r = np.log(df.k.values) - np.log(self.pb.predict(df))
        X = self._X(df)
        self.sc = StandardScaler().fit(X)
        Xs = self.sc.transform(X)
        d = Xs.shape[1]
        alpha = 1e-10
        if self.hetero:
            self.noise_ = fidelity_noise(df)
            alpha = plugin_log_variance(df, self.noise_)
        kern = C(0.01, (1e-5, 1.0)) * Matern(length_scale=np.ones(d) * 2.0, length_scale_bounds=(0.05, 200.0),
                                             nu=self.nu) \
            + WhiteKernel(1e-3, (1e-7 if self.hetero else 1e-6, 1e-1))
        self.m = GaussianProcessRegressor(kern, alpha=alpha, normalize_y=False, n_restarts_optimizer=self.restarts,
                                          random_state=self.seed).fit(Xs, r)
        return self

    def predict(self, df, return_std=False):
        mu, sd = self.m.predict(self.sc.transform(self._X(df)), return_std=True)
        k = np.exp(np.log(self.pb.predict(df)) + mu)
        return (k, sd) if return_std else k


class PB:
    """Parametric physics baseline as a stand-alone model."""
    def __init__(self, feats="phys", seed=0):
        self.feats = feats

    def fit(self, df):
        self.m = PhysicsBaseline(use_phases=(self.feats == "phys")).fit(df, df.k.values)
        return self

    def predict(self, df):
        return self.m.predict(df)


# ------------------------------------------------------------------------------------------------
class MeanEnsemble:
    """Equal-weight geometric mean (mean in log k) of diverse physics-informed members."""
    def __init__(self, members):
        self.members = members

    def fit(self, df):
        for m in self.members:
            m.fit(df)
        return self

    def predict(self, df, return_members=False):
        P = np.stack([m.predict(df) for m in self.members], 1)
        k = np.exp(np.log(P).mean(1))
        return (k, P) if return_members else k
