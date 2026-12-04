# 05 - Post-hoc addendum: combinations and smoothed levels

**Written after the holdout was scored. Not a clean test; the frozen submission is unchanged.**

Target: `aggregate_cpu_utilization`. Period 12, 13 training folds, horizon 24.

| model | val MAE (13 folds) | val MAE (last 4) | paired diff vs frozen (SE) | holdout MAE | holdout bias |
|---|---:|---:|---:|---:|---:|
| `profile_train_mean` (frozen) | 0.1952 | 0.1839 | +0.0000 (0.0000) | 0.1609 | +0.1452 |
| `train_mean` | 0.2045 | 0.1843 | +0.0094 (0.0024) | 0.1746 | +0.1451 |
| `combo_baselines` | 0.2162 | 0.1281 | +0.0210 (0.0208) | 0.1167 | -0.0161 |
| `profile_ses` | 0.2176 | 0.0668 | +0.0225 (0.0312) | 0.1402 | -0.1208 |
| `persistence` | 0.2267 | 0.1213 | +0.0316 (0.0251) | 0.1468 | -0.1044 |
| `profile_theta` | 0.2331 | 0.0777 | +0.0380 (0.0326) | 0.1459 | -0.1272 |
| `combo_equal` | 0.2371 | 0.1235 | +0.0420 (0.0305) | 0.1266 | -0.0754 |
| `profile_last_cycle` | 0.2553 | 0.1567 | +0.0601 (0.0323) | 0.1159 | -0.0526 |
| `last_cycle_mean` | 0.2615 | 0.1637 | +0.0663 (0.0314) | 0.1230 | -0.0526 |
| `seasonal_naive` | 0.2758 | 0.1598 | +0.0807 (0.0307) | 0.1400 | -0.0526 |
| `holt_winters` | 0.2875 | 0.0753 | +0.0924 (0.0645) | 0.1400 | -0.1201 |

New candidates:

- `combo_baselines`: Equal-weight mean of persistence, last-cycle mean, seasonal naive, train mean
- `combo_equal`: Equal-weight mean of last-cycle mean, seasonal naive, profile_ses
- `profile_ses`: Phase profile + exponentially smoothed level (alpha fit in-sample)
- `profile_theta`: profile_ses + Theta-style drift (half the linear-trend slope)
