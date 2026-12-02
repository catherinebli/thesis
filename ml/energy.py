"""Metabolic power labels and stroke-by-stroke energy accounting.

Labels (what the model is trained to predict) are gross metabolic power in W,
the quantity indirect calorimetry measures:

    P_met = P_rest + met_ratio * P_mech

Until calorimetry data exists, P_mech is the PM5's per-stroke Watts and
met_ratio = 4 (4 J metabolic per 1 J of work on the flywheel, i.e. ~25 % net
efficiency). The PM5 Cal/Hr column is deliberately NOT used.
When calorimetry arrives, replace label_from_pm5 with a function returning
measured P_met per stroke (or per steady-state bout); nothing else changes.

P_rest = Mifflin-St Jeor BMR x k_rest (k_rest = 1.0: seated rest ~ BMR; revisit).

Energy over a session: every stroke is billed P * duration. Invalid strokes
hold the last valid estimate; gaps between strokes longer than pause_s, and
the time before the first / after the last stroke, are billed at P_rest.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

J_PER_KCAL = 4184.0
KCAL_PER_DAY_TO_W = J_PER_KCAL / 86400.0
MET_RATIO = 4.0
K_REST = 1.0
P_MAX_W = 2500.0
PAUSE_S = 8.0


@dataclass
class Subject:
    mass_kg: float
    height_m: float
    age: float
    sex: str                 # "M" / "F"
    id: str = "S00"

    def bmr_watts(self) -> float:
        """Mifflin-St Jeor: 10 kg + 6.25 cm - 5 age + (5 | -161) kcal/day."""
        s = -161.0 if self.sex.upper().startswith("F") else 5.0
        kcal_day = 10.0 * self.mass_kg + 625.0 * self.height_m - 5.0 * self.age + s
        return kcal_day * KCAL_PER_DAY_TO_W

    def rest_watts(self, k_rest: float = K_REST) -> float:
        return self.bmr_watts() * k_rest


def w_to_kcal_per_hr(p_w):
    return np.asarray(p_w, float) * 3600.0 / J_PER_KCAL


def label_from_pm5(strokes: pd.DataFrame, subject: Subject, met_ratio: float = MET_RATIO,
                   k_rest: float = K_REST) -> pd.Series:
    """Calorimetry stand-in label per stroke: P_rest + met_ratio * PM5 watts."""
    if "watts" not in strokes:
        raise ValueError("strokes have no 'watts' column (need PM5-synced strokes)")
    return subject.rest_watts(k_rest) + met_ratio * strokes["watts"].astype(float)


def session_energy(strokes: pd.DataFrame, p_hat, subject: Subject, t_begin: float, t_end: float,
                   k_rest: float = K_REST, pause_s: float = PAUSE_S,
                   p_max: float = P_MAX_W) -> tuple[pd.DataFrame, dict]:
    """Bill a session stroke by stroke.

    strokes: t_start, t_end, valid (one row per detected stroke, any order).
    p_hat:   metabolic power per stroke (W), NaN allowed for invalid strokes.
    t_begin, t_end: recording span (s); time outside strokes counts as rest.

    Returns (per-stroke table, summary). Per-stroke columns: t_start, t_end,
    duration_s, valid, P_hat_W, P_used_W, kcal_per_hr, kcal_stroke, kcal_cum
    (cumulative session kcal at t_end, including rest time).
    """
    p_rest = subject.rest_watts(k_rest)
    st = strokes[["t_start", "t_end", "valid"]].copy()
    st["P_hat_W"] = np.asarray(p_hat, float)
    st = st.dropna(subset=["t_start", "t_end"]).sort_values("t_start").reset_index(drop=True)

    E = 0.0                       # joules billed so far
    t_acc = t_begin               # time billed up to here
    p_last = p_rest
    rest_s = 0.0
    used, kcal_stroke, kcal_cum = [], [], []
    for r in st.itertuples():
        a, b = max(r.t_start, t_acc), r.t_end
        gap = a - t_acc
        if gap > 0:               # pause (or before the first stroke) -> rest; short miss -> hold
            resting = gap > pause_s or t_acc == t_begin
            E += (p_rest if resting else p_last) * gap
            rest_s += gap if resting else 0.0
        p = r.P_hat_W
        if r.valid and np.isfinite(p):
            p = float(np.clip(p, p_rest, p_max))
            p_last = p
        else:
            p = p_last
        dur = max(0.0, b - a)
        E += p * dur
        t_acc = max(t_acc, b)
        used.append(p)
        kcal_stroke.append(p * dur / J_PER_KCAL)
        kcal_cum.append(E / J_PER_KCAL)
    if t_end > t_acc:
        E += p_rest * (t_end - t_acc)
        rest_s += t_end - t_acc

    st["duration_s"] = st.t_end - st.t_start
    st["P_used_W"] = used
    st["kcal_per_hr"] = w_to_kcal_per_hr(used)
    st["kcal_stroke"] = kcal_stroke
    st["kcal_cum"] = kcal_cum
    st = st[["t_start", "t_end", "duration_s", "valid", "P_hat_W", "P_used_W",
             "kcal_per_hr", "kcal_stroke", "kcal_cum"]]

    rowing_s = float(st.duration_s.sum())
    total_kcal = E / J_PER_KCAL
    summary = {
        "total_kcal": total_kcal,
        "session_s": t_end - t_begin,
        "rowing_s": rowing_s,
        "rest_s": rest_s,
        "strokes": int(len(st)),
        "valid_strokes": int(st.valid.sum()),
        "mean_kcal_per_hr_rowing": float(st.kcal_stroke.sum() / rowing_s * 3600) if rowing_s else np.nan,
        "mean_kcal_per_hr_session": total_kcal / (t_end - t_begin) * 3600 if t_end > t_begin else np.nan,
        "rest_kcal_per_hr": float(w_to_kcal_per_hr(p_rest)),
    }
    return st, summary
