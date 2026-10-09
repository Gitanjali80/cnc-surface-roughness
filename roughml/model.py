"""Physics-informed gradient boosting with prediction intervals."""
from __future__ import annotations

import itertools

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from threadpoolctl import threadpool_limits

from .data import INPUT_COLUMNS, MATERIALS, theoretical_ra

def featurize(df: pd.DataFrame, physics: bool = True) -> pd.DataFrame:
    X = df[INPUT_COLUMNS].copy()
    X["coolant"] = X["coolant"].astype(int)
    X["material"] = X["material"].map({m: i for i, m in enumerate(MATERIALS)})
    if X["material"].isna().any():
        raise ValueError(f"unknown material; expected one of {list(MATERIALS)}")
    if physics:
        X["log_ra_theory"] = np.log(theoretical_ra(df.feed, df.nose_radius))
        X["slenderness"] = df.depth_of_cut * (df.overhang_ratio / 4) ** 3
    return X


class RoughnessModel:
    """Predicts Ra (um) with a split-conformal prediction interval.

    The regressor is trained on log(Ra), so errors are multiplicative, as they
    are in real roughness measurements. A held-out calibration slice sets the
    interval half-width so that, for exchangeable data, at least `coverage`
    of new measurements fall inside it (distribution-free guarantee).
    """

    def __init__(self, physics: bool = True, coverage: float = 0.90, seed: int = 0):
        self.physics, self.coverage, self.seed = physics, coverage, seed
        self.reg = HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
            categorical_features=["material"], random_state=seed)
        self.q_log = None

    # Small tabular data: one OpenMP thread is far faster than many
    # (oversubscription makes HistGradientBoosting crawl on many-core CPUs).
    @threadpool_limits.wrap(limits=1, user_api="openmp")
    def fit(self, df: pd.DataFrame, calib_frac: float = 0.2):
        cal = df.sample(frac=calib_frac, random_state=self.seed)
        fit = df.drop(cal.index)
        self.reg.fit(featurize(fit, self.physics), np.log(fit.ra_um.values))
        resid = np.abs(np.log(cal.ra_um.values) - self.reg.predict(featurize(cal, self.physics)))
        n = len(resid)
        level = min(1.0, np.ceil((n + 1) * self.coverage) / n)
        self.q_log = float(np.quantile(resid, level, method="higher"))
        return self

    @threadpool_limits.wrap(limits=1, user_api="openmp")
    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        mu = self.reg.predict(featurize(df, self.physics))
        return pd.DataFrame({"ra_pred": np.exp(mu), "ra_lo": np.exp(mu - self.q_log),
                             "ra_hi": np.exp(mu + self.q_log)}, index=df.index)

    def evaluate(self, df: pd.DataFrame) -> dict:
        p = self.predict(df)
        y = df.ra_um.values
        return {
            "r2": r2_score(np.log(y), np.log(p.ra_pred)),
            "mae_um": mean_absolute_error(y, p.ra_pred),
            "mape": float(np.mean(np.abs(p.ra_pred - y) / y)),
            "interval_coverage": float(np.mean((y >= p.ra_lo) & (y <= p.ra_hi))),
        }

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "RoughnessModel":
        return joblib.load(path)


def optimize(model: RoughnessModel, ra_max: float, material: str, nose_radius: float,
             flank_wear: float = 0.1, overhang_ratio: float = 3.0, coolant: bool = True,
             vc_range=(50, 350), f_range=(0.04, 0.4), ap_range=(0.2, 3.0), steps=25, top=5):
    """Grid-search the cutting parameters that maximise material removal rate
    while the upper prediction bound of roughness stays under ra_max."""
    grid = pd.DataFrame(
        list(itertools.product(np.linspace(*vc_range, steps), np.linspace(*f_range, steps),
                               np.linspace(*ap_range, steps))),
        columns=["cutting_speed", "feed", "depth_of_cut"],
    )
    grid["nose_radius"] = nose_radius
    grid["flank_wear"] = flank_wear
    grid["overhang_ratio"] = overhang_ratio
    grid["coolant"] = int(coolant)
    grid["material"] = material
    grid = pd.concat([grid, model.predict(grid)], axis=1)
    grid["mrr_cm3_min"] = grid.cutting_speed * grid.feed * grid.depth_of_cut
    ok = grid[grid.ra_hi <= ra_max]
    return ok.sort_values("mrr_cm3_min", ascending=False).head(top)
