"""
Machine-learning model of ward surface temperature.

Question: how much of a ward's summer surface temperature is explained by its
tree canopy, land cover, density and location, and how much cooler would it get
with more trees?

* Target    LST_Day_C — Landsat 8/9 summer (Mar–May 2022–26) daytime land surface temperature, 30 m, ward mean
* Features  tree canopy %, green cover %, built-up %, log population density, latitude, longitude
* Validation: SPATIAL cross-validation. Wards are grouped into 8 geographic
  clusters and each cluster is held out in turn, so the model is always tested
  on a part of the city it never saw. (Random splits would leak information
  between neighbouring wards and overstate accuracy.)

Several models are compared. For what-if simulations we only use a model whose
response is guaranteed to have the physically sensible sign (more green → cooler,
more built-up → hotter): a monotonic-constrained gradient-boosting model or a
linear model with correctly-signed coefficients. The most accurate model is
reported even if it can't be used for simulations.

Note: in Bengaluru, bare and agricultural land on the city edge heats up more
by day than dense built-up areas, so built-up share is NOT forced to warm.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict

FEATURES = ["Canopy_Pct", "Green_Cover", "Built_Up", "log_density", "lat", "lon"]
LAND = ["Canopy_Pct", "Green_Cover", "Built_Up"]
FEATURE_LABELS = {"Canopy_Pct": "Tree canopy", "Green_Cover": "Green cover", "Built_Up": "Built-up area",
                  "log_density": "Population density (log)", "lat": "Latitude", "lon": "Longitude"}
COOLING = ["Canopy_Pct", "Green_Cover"]  # must never warm a ward
TARGET = "LST_Day_C"
N_FOLDS = 8
SEED = 0


def _features(df: pd.DataFrame) -> pd.DataFrame:
    X = df.copy()
    X["log_density"] = np.log10(X["Pop_Density"].clip(lower=100))
    return X[FEATURES]


def _candidates():
    mono = [-1, -1, 0, 0, 0, 0]  # canopy ↓ and green ↓ temperature
    return {
        "Linear regression (land cover only)": (LinearRegression(), LAND),
        "Linear regression (land cover + density)": (LinearRegression(), LAND + ["log_density"]),
        "Linear regression (all features)": (LinearRegression(), FEATURES),
        "Gradient boosting, monotonic (all features)": (
            HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=10,
                                          monotonic_cst=mono, random_state=SEED), FEATURES),
        "Random forest (all features)": (
            RandomForestRegressor(n_estimators=150, min_samples_leaf=5, random_state=SEED, n_jobs=1), FEATURES),
    }


@dataclass
class ModelReport:
    scores: pd.DataFrame                # one row per candidate: MAE, R², usable for simulation
    best_name: str                      # most accurate in spatial CV
    sim_name: str                       # model used for what-if simulations
    sim_model: object
    sim_features: list
    predictions: pd.DataFrame           # ward, observed, out-of-fold predicted, residual (sim model)
    importance: pd.DataFrame            # permutation importance of the sim model
    baseline_mae: float
    green_effect_per_10pp: float        # median °C change for +10 pp tree canopy
    folds: np.ndarray = field(repr=False, default=None)


def _sign_ok(model, features) -> bool:
    """True if the model can never say 'more trees / more green → hotter'."""
    if isinstance(model, HistGradientBoostingRegressor):
        return True  # monotonic constraints enforce it
    if isinstance(model, LinearRegression):
        coef = dict(zip(features, model.coef_))
        return all(coef.get(f, -1) <= 0 for f in COOLING)
    return False  # random forests have no such guarantee


def train(wards: pd.DataFrame) -> ModelReport:
    X_all = _features(wards)
    y = wards[TARGET].to_numpy()
    folds = KMeans(N_FOLDS, n_init=10, random_state=SEED).fit_predict(wards[["lat", "lon"]])
    cv = GroupKFold(N_FOLDS)

    rows, fitted, oof = [], {}, {}
    for name, (model, feats) in _candidates().items():
        pred = cross_val_predict(model, X_all[feats], y, cv=cv, groups=folds)
        model.fit(X_all[feats], y)
        fitted[name] = (model, feats)
        oof[name] = pred
        rows.append({"Model": name, "MAE (°C)": mean_absolute_error(y, pred), "R²": r2_score(y, pred),
                     "Safe for what-if": _sign_ok(model, feats)})
    scores = pd.DataFrame(rows).sort_values("MAE (°C)").reset_index(drop=True)
    best = scores.iloc[0]["Model"]
    sim = scores[scores["Safe for what-if"]].iloc[0]["Model"]
    sim_model, sim_feats = fitted[sim]

    preds = pd.DataFrame({"Ward": wards["Ward"], "Zone": wards["Zone"], "Observed": y,
                          "Predicted": oof[sim], "Residual": y - oof[sim]})
    imp = permutation_importance(sim_model, X_all[sim_feats], y, n_repeats=10, random_state=SEED)
    importance = pd.DataFrame({"Feature": [FEATURE_LABELS[f] for f in sim_feats],
                               "Importance": imp.importances_mean, "Std": imp.importances_std}
                              ).sort_values("Importance", ascending=False)

    report = ModelReport(scores, best, sim, sim_model, list(sim_feats), preds, importance,
                         baseline_mae=float(np.abs(y - y.mean()).mean()),
                         green_effect_per_10pp=0.0, folds=folds)
    mask = np.ones(len(wards), dtype=bool)
    plus10 = plant_trees(report, wards, mask, 10)
    report.green_effect_per_10pp = float(np.median(plus10[TARGET] - wards[TARGET]))
    return report


def lst_change(report: ModelReport, before: pd.DataFrame, after: pd.DataFrame) -> np.ndarray:
    """Predicted change in surface temperature (°C) when land cover changes from `before` to `after`."""
    f = report.sim_features
    return report.sim_model.predict(_features(after)[f]) - report.sim_model.predict(_features(before)[f])


def plant_trees(report: ModelReport, wards: pd.DataFrame, mask, canopy_pp: float) -> pd.DataFrame:
    """
    Add `canopy_pp` percentage points of tree canopy in the masked wards (street trees,
    parks; canopy can overhang roads and roofs, so other land cover is unchanged), then
    update their summer surface temperature with the model's predicted change.
    """
    after = wards.copy()
    after.loc[mask, "Canopy_Pct"] = (after.loc[mask, "Canopy_Pct"] + canopy_pp).clip(upper=100)
    after[TARGET] = wards[TARGET] + lst_change(report, wards, after)
    return after
