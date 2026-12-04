"""Post-hoc addendum: literature-motivated alternatives to the frozen model.

Written AFTER the holdout was scored, so nothing here changes the frozen
submission or counts as a clean test. Candidates are compared on the same 13
training-window folds the original selection used; the holdout column is shown
only to describe what would have happened.

Motivation (see reports/05_posthoc_combination.md): the frozen model failed
through its level estimator, and the forecasting literature recommends (a)
recency-weighted levels (exponential smoothing, Theta) and (b) equal-weight
combinations of simple methods when model rankings are unstable.

Run from the repository root:  python analysis/05_posthoc_combination.py
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from cwfc import metrics
from cwfc.baselines import last_cycle_mean, persistence, seasonal_naive, train_mean
from cwfc.data import load_cpu_readings
from cwfc.evaluate import rolling_origin_predictions
from cwfc.models import (
    DEFAULT_SHRINKAGE,
    _checked,
    _effect_at,
    _profile_and_level_series,
    holt_winters,
    profile_last_cycle,
    profile_train_mean,
)
from cwfc.seasonal import detect_period
from cwfc.targets import build_targets, chronological_split

ALPHAS = np.round(np.arange(0.05, 1.0001, 0.05), 2)


def _ses_fit(x):
    """SES level with alpha chosen by in-sample one-step SSE (training data only)."""
    best = (np.inf, None, None)
    for a in ALPHAS:
        lvl = x[0]; sse = 0.0
        for v in x[1:]:
            sse += (v - lvl) ** 2
            lvl = a * v + (1 - a) * lvl
        if sse < best[0]:
            best = (sse, a, lvl)
    return best[1], best[2]


def profile_ses(train, horizon, period=None, shrinkage=DEFAULT_SHRINKAGE):
    """Seasonally adjusted SES (an ETS(A,N,A)-style level) + the phase profile."""
    v = _checked(train)
    eff, des = _profile_and_level_series(v, period, shrinkage)
    _, lvl = _ses_fit(des)
    n = len(v)
    return np.array([lvl + _effect_at(eff, n + h, period) for h in range(horizon)])


def profile_theta(train, horizon, period=None, shrinkage=DEFAULT_SHRINKAGE):
    """Theta-style: SES on the adjusted series plus half the linear-trend slope as drift."""
    v = _checked(train)
    eff, des = _profile_and_level_series(v, period, shrinkage)
    a, lvl = _ses_fit(des)
    t = np.arange(len(des)); slope = np.polyfit(t, des, 1)[0]
    n = len(v)
    return np.array([lvl + 0.5 * slope * (h + 1 - (1 - (1 - a) ** n) / a) + _effect_at(eff, n + h, period)
                     for h in range(horizon)])


def combo_equal(train, horizon, period=None):
    """Equal-weight average of three simple, differently anchored forecasts."""
    return np.mean([last_cycle_mean(train, horizon, period), seasonal_naive(train, horizon, period),
                    profile_ses(train, horizon, period)], axis=0)


def combo_baselines(train, horizon, period=None):
    """Equal-weight average of the four repo baselines (no fitted parameters)."""
    return np.mean([persistence(train, horizon, period), last_cycle_mean(train, horizon, period),
                    seasonal_naive(train, horizon, period), train_mean(train, horizon, period)], axis=0)


MODELS = {
    "persistence": persistence, "last_cycle_mean": last_cycle_mean, "seasonal_naive": seasonal_naive,
    "train_mean": train_mean, "profile_train_mean": profile_train_mean,
    "profile_last_cycle": profile_last_cycle, "holt_winters": holt_winters,
    "profile_ses": profile_ses, "profile_theta": profile_theta,
    "combo_equal": combo_equal, "combo_baselines": combo_baselines,
}

r = load_cpu_readings("challenge_data")
b = build_targets(r)
tr, ho = chronological_split(b, holdout_size=24)
y = tr["aggregate_cpu_utilization"].to_numpy(float)
yh = ho["aggregate_cpu_utilization"].to_numpy(float)

warnings.simplefilter("ignore")
preds = rolling_origin_predictions(y, horizon=24, models=MODELS)
val = preds.groupby("model").agg(val_mae=("abs_error", "mean"), val_bias=("error", "mean"))
last4 = sorted(preds["fold"].unique())[-4:]
val["val_mae_last4"] = preds[preds.fold.isin(last4)].groupby("model")["abs_error"].mean()
# paired standard error vs the frozen model, per fold
pf = preds.groupby(["model", "fold"])["abs_error"].mean().unstack()
d = pf.sub(pf.loc["profile_train_mean"], axis=1)
val["diff_vs_frozen"] = d.mean(axis=1); val["paired_se"] = d.std(axis=1, ddof=1) / np.sqrt(d.shape[1])

period = detect_period(y)
rows = {}
for name, fn in MODELS.items():
    p = np.asarray(fn(y, 24, period), float)
    rows[name] = {"holdout_mae": metrics.mae(yh, p), "holdout_bias": metrics.bias(yh, p)}
out = val.join(pd.DataFrame(rows).T).sort_values("val_mae")
pd.set_option("display.width", 200)
print("period", period, "folds", preds.fold.nunique())
print(out.round(4).to_string())
a, _ = _ses_fit(_profile_and_level_series(y, period, DEFAULT_SHRINKAGE)[1]); print("alpha on full train:", a)

labels = {
    "combo_baselines": "Equal-weight mean of persistence, last-cycle mean, seasonal naive, train mean",
    "combo_equal": "Equal-weight mean of last-cycle mean, seasonal naive, profile_ses",
    "profile_ses": "Phase profile + exponentially smoothed level (alpha fit in-sample)",
    "profile_theta": "profile_ses + Theta-style drift (half the linear-trend slope)",
}
lines = ["# 05 - Post-hoc addendum: combinations and smoothed levels", "",
         "**Written after the holdout was scored. Not a clean test; the frozen submission is unchanged.**", "",
         f"Target: `aggregate_cpu_utilization`. Period {period}, {preds.fold.nunique()} training folds, horizon 24.", "",
         "| model | val MAE (13 folds) | val MAE (last 4) | paired diff vs frozen (SE) | holdout MAE | holdout bias |",
         "|---|---:|---:|---:|---:|---:|"]
for m, row in out.iterrows():
    tag = " (frozen)" if m == "profile_train_mean" else ""
    lines.append(f"| `{m}`{tag} | {row.val_mae:.4f} | {row.val_mae_last4:.4f} | "
                 f"{row.diff_vs_frozen:+.4f} ({row.paired_se:.4f}) | {row.holdout_mae:.4f} | {row.holdout_bias:+.4f} |")
lines += ["", "New candidates:", ""] + [f"- `{k}`: {v}" for k, v in labels.items()]
Path("reports/05_posthoc_combination_table.md").write_text("\n".join(lines) + "\n")
print("wrote reports/05_posthoc_combination_table.md")
