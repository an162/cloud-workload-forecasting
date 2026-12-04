# 05 - Post-hoc addendum: would a combination have avoided the failure?

**Written after the holdout was scored.** Nothing here changes the frozen
submission, and the holdout numbers below are descriptive, not a clean test:
the holdout has been seen, so any choice made now is informed by it.

## Why look again

§7 of the final report traced the failure to the **level estimator**: the
frozen model anchored on the full training mean and assumed a reversion the
data never showed. Two standard remedies from the forecasting literature
address exactly that (see References):

- **Recency-weighted levels:** exponential smoothing and the Theta method
  update the level with recent observations instead of averaging the whole
  window.
- **Equal-weight combinations of simple methods:** averaging forecasts that
  are anchored differently (recent value, last cycle, long-run mean) hedges
  against not knowing which regime comes next, and equal weights avoid
  fitting weights on a handful of overlapping folds.

## What was tested

Four new candidates, on the same 13 rolling-origin folds of the training
window used for the original selection
([`analysis/05_posthoc_combination.py`](../analysis/05_posthoc_combination.py)):

| candidate | definition |
|---|---|
| `combo_baselines` | equal-weight mean of persistence, last-cycle mean, seasonal naive and train mean; no fitted parameters |
| `combo_equal` | equal-weight mean of last-cycle mean, seasonal naive and `profile_ses` |
| `profile_ses` | phase profile + exponentially smoothed level (alpha chosen in-sample on training data; 0.70 on the full window) |
| `profile_theta` | `profile_ses` + Theta-style drift (half the linear-trend slope) |

Full table: [`05_posthoc_combination_table.md`](05_posthoc_combination_table.md).

## Results

| model | val MAE (13 folds) | val MAE (last 4 folds) | holdout MAE | holdout bias |
|---|---:|---:|---:|---:|
| `profile_train_mean` (frozen) | **0.1952** | 0.1839 | 0.1609 | +0.145 |
| `combo_baselines` | 0.2162 | 0.1281 | **0.1167** | **−0.016** |
| `last_cycle_mean` (best original holdout) | 0.2615 | 0.1637 | 0.1230 | −0.053 |
| `profile_ses` | 0.2176 | **0.0668** | 0.1402 | −0.121 |
| `persistence` | 0.2267 | 0.1213 | 0.1468 | −0.104 |

1. **The equal-weight combination of the four baselines would have placed
   first on the holdout**: MAE 0.1167, 5% below `last_cycle_mean` and 27%
   below the frozen model, with almost no bias (−0.016 against +0.145). It
   has no fitted parameters, so it cannot have overfitted the training folds.
2. **Validation alone would still not have picked it.** On the 13 folds the
   frozen model remains best; the combination is 0.0210 worse with a paired
   standard error of 0.0208, just outside the one-SE rule of entry 19. On the
   last four folds, the regime that continued into the holdout, it is much
   better (0.128 vs 0.184).
3. **A recency-weighted level fixes the bias but overshoots.** `profile_ses` is
   by far the best on the last four folds (0.067) but under-forecasts the
   holdout's mild recovery (bias −0.121). Theta-style drift makes this worse,
   because it extrapolates the decline.

## Takeaway

The failure was a selection problem more than a modelling one. A rule that
prefers an equal-weight combination whenever the validation ranking is
unstable across folds, which entry 22 had already documented, would have
been defensible *before* the holdout and would have avoided the 31% gap. With
24 holdout points and one regime change, the 0.006 margin over
`last_cycle_mean` is not evidence that the combination is better in general;
the robust lesson is the absence of bias.

## References

- Assimakopoulos, V. & Nikolopoulos, K. (2000). The theta model: a decomposition approach to forecasting. *International Journal of Forecasting* 16(4). https://doi.org/10.1016/S0169-2070%2800%2900066-2
- Hyndman, R. J. & Billah, B. (2003). Unmasking the Theta method. *International Journal of Forecasting* 19(2). https://doi.org/10.1016/S0169-2070%2801%2900143-1
- Hyndman, R. J., Koehler, A. B., Snyder, R. D. & Grose, S. (2002). A state space framework for automatic forecasting using exponential smoothing methods. *International Journal of Forecasting* 18(3). https://doi.org/10.1016/S0169-2070%2801%2900110-8
- Smith, J. & Wallis, K. F. (2009). A simple explanation of the forecast combination puzzle. *Oxford Bulletin of Economics and Statistics* 71(3). https://doi.org/10.1111/j.1468-0084.2008.00541.x
- Claeskens, G., Magnus, J. R., Vasnev, A. L. & Wang, W. (2016). The forecast combination puzzle: A simple theoretical explanation. *International Journal of Forecasting* 32(3). https://doi.org/10.1016/j.ijforecast.2015.12.005
- Makridakis, S., Spiliotis, E. & Assimakopoulos, V. (2020). The M4 Competition: 100,000 time series and 61 forecasting methods. *International Journal of Forecasting* 36(1). https://doi.org/10.1016/j.ijforecast.2019.04.014
