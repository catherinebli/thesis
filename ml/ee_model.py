"""Linear model from IMU stroke features to metabolic power (Slade et al. 2021).

    P_met ~ b + w . x,   x = [mass, height, duration, 30 bins x 6 channels x IMUs]

* SladeScaler normalises each *signal* with one mean / std pooled over all its
  bins (so the waveform shape across the stroke is kept), and the subject
  constants over their unique values (so subjects with more strokes don't
  dominate). Columns that never vary (e.g. mass with one subject) get zero
  weight.
* Ridge regression; alpha picked by inner cross-validation, error reported by
  an outer leave-one-group-out loop (nested CV - the error is never measured
  on data used to choose alpha). Groups are subjects when there are several,
  otherwise sessions, otherwise contiguous time blocks of one session.
* The saved model is a plain .npz with the normalisation folded into the
  weights, so prediction is just  P = b + X @ w  (no sklearn needed, and the
  same numbers can later be exported to the Teensy).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline

SUBJECT_CONSTANTS = ("mass_kg", "height_m")
ALPHAS = np.logspace(-1, 6, 15)


def signal_key(name: str) -> str:
    return re.sub(r"_b\d+$", "", name)


class SladeScaler(BaseEstimator, TransformerMixin):
    def __init__(self, feature_names=None):
        self.feature_names = feature_names

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        names = list(self.feature_names) if self.feature_names is not None else \
            [f"f{j}" for j in range(X.shape[1])]
        keys = np.array([signal_key(n) for n in names])
        self.mean_ = np.zeros(X.shape[1])
        self.scale_ = np.ones(X.shape[1])
        self.keep_ = np.ones(X.shape[1], bool)
        for k in dict.fromkeys(keys):
            idx = np.flatnonzero(keys == k)
            vals = X[:, idx]
            if k in SUBJECT_CONSTANTS:
                vals = np.unique(vals)
            m, s = float(np.mean(vals)), float(np.std(vals))
            self.mean_[idx] = m
            if s < 1e-12:
                self.keep_[idx] = False
            else:
                self.scale_[idx] = s
        return self

    def transform(self, X):
        Z = (np.asarray(X, float) - self.mean_) / self.scale_
        Z[:, ~self.keep_] = 0.0
        return Z


def make_pipeline(feature_names, alpha: float = 1.0) -> Pipeline:
    return Pipeline([("scale", SladeScaler(feature_names)), ("ridge", Ridge(alpha=alpha))])


def time_blocks(n: int, k: int = 5) -> np.ndarray:
    """Contiguous block id per row (rows in time order)."""
    return np.minimum((np.arange(n) * k) // max(n, 1), k - 1)


def _inner_cv(groups: np.ndarray):
    """Inner CV splitter: by group if >= 2 groups, else 3 contiguous blocks."""
    ng = len(np.unique(groups))
    if ng >= 2:
        return GroupKFold(n_splits=min(5, ng)), groups
    return KFold(n_splits=3, shuffle=False), None


def _tune(X, y, groups, names, alphas) -> GridSearchCV:
    cv, g = _inner_cv(groups)
    gs = GridSearchCV(make_pipeline(names), {"ridge__alpha": alphas}, cv=cv,
                      scoring="neg_mean_absolute_error")
    gs.fit(X, y, groups=g)
    return gs


@dataclass
class EEModel:
    feature_names: list[str]
    w: np.ndarray                 # raw-unit weights (normalisation folded in)
    b: float
    meta: dict = field(default_factory=dict)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.feature_names if c not in X]
        if missing:
            raise ValueError(f"features don't match the model ({len(missing)} missing, e.g. "
                             f"{missing[:3]}); were IMUs / n_bins the same as in training?")
        return self.b + X[self.feature_names].to_numpy(float) @ self.w

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, w=self.w, b=self.b, feature_names=np.array(self.feature_names),
                 meta=json.dumps(self.meta, default=float))
        return path

    @classmethod
    def load(cls, path) -> "EEModel":
        z = np.load(path, allow_pickle=False)
        return cls(feature_names=[str(s) for s in z["feature_names"]], w=z["w"],
                   b=float(z["b"]), meta=json.loads(str(z["meta"])))


def fit_ee_model(X: pd.DataFrame, y, groups, duration_s, alphas=ALPHAS,
                 meta: dict | None = None) -> tuple[EEModel, dict]:
    """Nested-CV report + final model refit on all data.

    X: feature table (multi_imu.features), y: P_met labels (W),
    groups: CV group per row, duration_s: stroke durations (for energy error).
    """
    names = list(X.columns)
    Xa, y, groups = X.to_numpy(float), np.asarray(y, float), np.asarray(groups)
    dur = np.asarray(duration_s, float)
    ug = list(dict.fromkeys(groups))
    if len(ug) < 2:
        raise ValueError("need at least 2 CV groups")

    pred = np.full(len(y), np.nan)
    folds = []
    for tr, te in LeaveOneGroupOut().split(Xa, y, groups):
        gs = _tune(Xa[tr], y[tr], groups[tr], names, alphas)
        pred[te] = gs.predict(Xa[te])
        base = y[tr].mean()
        e_true = (y[te] * dur[te]).sum()
        folds.append({
            "group": str(groups[te][0]), "strokes": int(len(te)),
            "alpha": float(gs.best_params_["ridge__alpha"]),
            "label_mean_W": float(y[te].mean()),
            "mae_W": float(np.abs(pred[te] - y[te]).mean()),
            "mape_pct": float(100 * np.mean(np.abs(pred[te] - y[te]) / y[te])),
            "energy_err_pct": float(100 * ((pred[te] * dur[te]).sum() - e_true) / e_true),
            "baseline_mae_W": float(np.abs(base - y[te]).mean()),
            "baseline_energy_err_pct": float(100 * ((base * dur[te]).sum() - e_true) / e_true),
        })
    ss_res = float(((pred - y) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    report = {
        "folds": folds,
        "mae_W": float(np.abs(pred - y).mean()),
        "mape_pct": float(100 * np.mean(np.abs(pred - y) / y)),
        "r2": 1 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "mean_abs_energy_err_pct": float(np.mean([abs(f["energy_err_pct"]) for f in folds])),
        "baseline_mae_W": float(np.mean([f["baseline_mae_W"] for f in folds])),
        "label_std_W": float(y.std()),
        "cv_pred": pred,
    }

    gs = _tune(Xa, y, groups, names, alphas)
    pipe = gs.best_estimator_
    sc, rg = pipe.named_steps["scale"], pipe.named_steps["ridge"]
    coef = rg.coef_ * sc.keep_
    w = coef / sc.scale_
    b = float(rg.intercept_ - (coef * sc.mean_ / sc.scale_).sum())
    meta = dict(meta or {}, alpha=float(gs.best_params_["ridge__alpha"]),
                n_train=int(len(y)), cv={k: v for k, v in report.items() if k != "cv_pred"})
    return EEModel(names, w, b, meta), report
