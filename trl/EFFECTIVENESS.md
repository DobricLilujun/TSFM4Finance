# Effectiveness benchmark

Generated 2026-11-29 07:14:26 from 13 lane files: `reports/pass7_watson_win/lane_win32.jsonl` (sedan-gpu3), `reports/pass7_trux_win/lane_cuda-a.jsonl` (trux-tsubame), `reports/pass7_trux_win/lane_cuda-b.jsonl` (trux-tsubame), `reports/pass7b_trux_32/lane_cuda-a.jsonl` (trux-tsubame), `reports/pass7b_trux_32/lane_cuda-b.jsonl` (trux-tsubame), `reports/pass7b_trux_32/lane_cpu.jsonl` (trux-tsubame), `reports/pass7b_watson_32/lane32.jsonl` (sedan-gpu3), `reports/pass7_gpu7_win/gpu7_pass7_win32.jsonl` (gpu7), `reports/pass7c_watson_extra35/lane32.jsonl` (sedan-gpu2), `reports/pass7c_trux_extra35/lane_cuda-a.jsonl` (trux-tsubame), `reports/pass7c_trux_extra35/lane_cuda-b.jsonl` (trux-tsubame), `reports/pass7c_trux_extra35/lane_cpu.jsonl` (trux-tsubame), `reports/pass7c_trux_extra35_gpu/lane_cuda-a.jsonl` (trux-tsubame) — 3838 evaluation rows over 101 series, horizons 21, 63. Protocol: `docs/09_benchmark.md`.

Rows are **zero-shot** (no adaptation) and slide windows over the span(s) named above — for zero-shot rows the whole series is legitimate because the model saw no training data; an *adapted* checkpoint must be scored with `--spans test`, or the comparison leaks. Same horizon grid, same window count, same seed for every model. Rows carry the **registry key the sweep requested** (adapters may report a family-level key internally). `ctx` is the context actually used (an oversized one is clamped to the span, which is recorded, not hidden). **CRPS/WQL/pinball appear only for models that emit quantiles**; a point-only model gets point metrics and is marked `pt` — a probabilistic column with a dash is not a zero. `skill` is `1 − MASE` (MASE normalises by the in-sample mean |Δ| of the train span), so MASE is the column to read and a negative skill means the model lost to that trivial scaler on this series. `cov@80` is empirical coverage of the nominal 80% band (`nominal_80` in the JSON rows carries the nominal value the model actually claims, which is not always exactly 0.8 for models with their own quantile grid).

## Which interpreter produced which row

Every model runs in the venv its registry env names; a device column is there because CPU-versus-GPU changes the numbers. `?` means the field was not recorded by that run, or the interpreter path is relative to a different machine and cannot be probed from here ('not probed') — treat those rows as provenance-incomplete.

| interpreter | machine | device | torch (cuda?) | models |
|---|---|---|---|---|
| `/home/lujun.li/envs/tsfm-trl/core/bin/python` | sedan-gpu2 | cuda | 2.7.1+cu128 (cuda) | `chronos-t5-base`, `chronos-t5-small`, `flowstate-r1`, `timesfm-3.0` |
| `/home/lujun.li/envs/tsfm-trl/core/bin/python` | sedan-gpu3 | cuda | 2.7.1+cu128 (cuda) | `chronos-t5-base`, `flowstate-r1`, `moving_average`, `patchtst-fm-r2`, `timesfm-2.5-200m`, `timesfm-3.0`, `ttm-r2`, `ttm-r3` |
| `/home/lujun.li/envs/tsfm-trl/moment/bin/python` | sedan-gpu3 | cuda | 2.7.1+cu128 (cuda) | `moment-1-large`, `moment-1-small` |
| `/home/lujun.li/envs/tsfm-trl/timemoe/bin/python` | sedan-gpu2 | cuda | 2.7.1+cu128 (cuda) | `timemoe-50m` |
| `/home/lujun.li/envs/tsfm-trl/timemoe/bin/python` | sedan-gpu3 | cuda | 2.7.1+cu128 (cuda) | `timemoe-50m` |
| `/home/yiqun/envs/tsfm-trl/core/bin/python` | gpu7 | cpu | 2.9.1+cu130 (cuda) | `arima`, `chronos-2`, `chronos-bolt-base`, `chronos-bolt-small`, `chronos-t5-small`, `naive`, `seasonal_naive`, `theta` |
| `/raid/yewei/envs/tsfm-trl/core/bin/python` | trux-tsubame | cpu | 2.7.1+cu128 (cuda) | `arima`, `chronos-2`, `chronos-bolt-base`, `chronos-bolt-small`, `moving_average`, `naive`, `seasonal_naive`, `theta` |
| `/raid/yewei/envs/tsfm-trl/core/bin/python` | trux-tsubame | cuda | 2.7.1+cu128 (cuda) | `arima`, `chronos-2`, `chronos-bolt-base`, `chronos-bolt-small`, `chronos-t5-base`, `chronos-t5-small`, `flowstate-r1`, `moving_average`, `naive`, `patchtst-fm-r2`, `seasonal_naive`, `theta`, `timesfm-2.5-200m`, `timesfm-3.0`, `ttm-r2`, `ttm-r3` |
| `/raid/yewei/envs/tsfm-trl/moment/bin/python` | trux-tsubame | cuda | 2.7.1+cu128 (cuda) | `moment-1-large`, `moment-1-small` |
| `/raid/yewei/envs/tsfm-trl/timemoe/bin/python` | trux-tsubame | cuda | 2.7.1+cu128 (cuda) | `timemoe-50m` |

## Headline ranking

`beat naive` is the share of cells where the model's MASE beats the **naive row scored on the same (series, span, horizon) cell** - not MASE < 1: MASE's denominator is the in-sample mean |delta| of the train span, so on these series naive itself sits near 4.5 and a MASE < 1 test calls everything a loss. The ratio column is the median of per-cell `mase_model / mase_naive`, which is comparable across data paths (same bytes, same split, same denominator on both sides); raw median MASE is scoped to this pass. `ctx` prints the context lengths actually used - different ctx is a different measurement. `win` is the number of windows sampled per cell, and `--max-windows` draws them **uniformly at random** from the test span, so the window count is part of the measurement, not a knob: switching seed at 8 windows moves naive's own MASE ~55% median (max 100%) and the paired model/naive ratio ~12% (max 25%); at 32 windows those fall to ~21% and ~7% (measured 2026-11-27 on four arena series, same bytes, same code). Worse than noise: the share is a **threshold on that noisy ratio**, and the ratio sits just above 1, so a small window count inflates it. Re-scoring the same 66 series at 32 windows instead of 8 lowered every model's share (`chronos-bolt-small` 42.4% -> 15.2%, `arima` 56.1% -> 40.9%) and moved one pairwise ordering; 32.3% of cells change winner between 8 and 32 windows. A single cell within ~12% of parity is neither a win nor a loss - read aggregate shares at 32 windows or more, not cells. `no measurement` counts cells whose windows were all non-finite or unscored; those never enter a median.

| model_key | cells | beat naive | med MASE/naive | median MASE | median RMSE | ctx | win | no measurement |
|---|--:|--:|--:|--:|--:|---|--:|--:|
| `arima` | 202 | 43% (86/202) | 1 | 5.41 | 1.92 | 256 | 32 | 0 |
| `chronos-2` | 202 | 20% (41/202) | 1.03 | 5.67 | 1.95 | 256 | 32 | 0 |
| `chronos-t5-base` | 202 | 19% (38/202) | 1.06 | 5.86 | 2.03 | 256 | 32 | 0 |
| `flowstate-r1` | 202 | 18% (37/202) | 1.25 | 6.43 | 2.09 | 1536 | 32 | 0 |
| `timesfm-2.5-200m` | 202 | 16% (32/202) | 1.05 | 5.8 | 1.94 | 256 | 32 | 0 |
| `chronos-bolt-small` | 202 | 16% (32/202) | 1.05 | 5.68 | 2.05 | 256 | 32 | 0 |
| `chronos-t5-small` | 202 | 14% (28/202) | 1.06 | 5.94 | 2.05 | 256 | 32 | 0 |
| `chronos-bolt-base` | 202 | 14% (28/202) | 1.08 | 6.04 | 2.1 | 256 | 32 | 0 |
| `theta` | 202 | 13% (27/202) | 1.06 | 5.82 | 1.96 | 256 | 32 | 0 |
| `ttm-r2` | 202 | 12% (24/202) | 1.12 | 6.07 | 1.99 | 512 | 32 | 0 |
| `timesfm-3.0` | 202 | 11% (22/202) | 1.09 | 5.85 | 2.07 | 256 | 32 | 0 |
| `seasonal_naive` | 202 | 7% (14/202) | 1.09 | 5.99 | 2.04 | 256 | 32 | 0 |
| `patchtst-fm-r2` | 202 | 7% (14/202) | 1.21 | 6.44 | 2.05 | 512 | 32 | 0 |
| `moving_average` | 202 | 2% (4/202) | 1.21 | 6.7 | 2.34 | 256 | 32 | 0 |
| `timemoe-50m` | 202 | 1% (2/202) | 1.47 | 8.05 | 2.42 | 256 | 32 | 0 |
| `naive` | 202 | 0% (0/202) | 1 | 5.39 | 1.91 | 256 | 32 | 0 |
| `moment-1-large` | 202 | 0% (0/202) | 2.45 | 12.7 | 3.79 | 256 | 32 | 0 |
| `moment-1-small` | 202 | 0% (0/202) | 2.48 | 12.9 | 3.83 | 256 | 32 | 0 |
| `ttm-r3` | 202 | 0% (0/146) | 3.51 | 19.1 | 3.24 | 512 | 32 | 56 |

_Per-cell tables are omitted (`--summary-only`): a 3,600-row page is ~2 MB of HTML, and GitHub Pages does not serve the directory URL for a page that large - the full tables live in the repo's merged report instead._

## Repeated cell keys: 3566

These `(model, series, span, horizon)` keys were measured more than once in the merge inputs; the table keeps the newest. Every pair is classified by what changed. **4514** pairs asked the same question of the same bytes (same ctx, `data_hash`, window count) on a different stack - machine, torch build or commit - so their gap is the **reproducibility spread**. **90** pairs changed what was measured (context contract, data path, window sample): their gap is the size of that change, not noise. **0** pairs share a full signature, so their gap is run variance.

Superseded by a protocol change (what was measured differs): ttm-r3 (90)

Re-measured on another stack (same bytes, same protocol): naive (334), seasonal_naive (334), arima (334), theta (334), chronos-bolt-small (334), chronos-bolt-base (334), chronos-2 (334), chronos-t5-small (294)

Stack-to-stack gap on those pairs: median 0.000%, max 17.382% - the per-family version of this number is `probes/trux/cross_machine_check.py`.

Quote a model's ranking only where its gap to the next model exceeds the spread above and the series-level confidence interval from `probes/pass4_share_bootstrap.py`; a share is a resample of ~100 series, so two models whose intervals overlap are tied however the table orders them.

## Not in this table (27 of 46 registry models)

No row was produced for these yet — they are **not** measured here, and their absence is not a pass:

`aurora`, `hirondel-7m`, `kairos-10m`, `kairos-50m`, `kronos-base`, `kronos-mini`, `kronos-small`, `moirai-1.1-R-base`, `moirai-1.1-R-small`, `moirai-2.0-R-small`, `moirai-moe-1.0-R-base`, `sundial-base-128m`, `t0-alpha`, `t0-beta`, `t0-gamma`, `timesfm-2.0-500m`, `timestral-123m`, `timestral-209m`, `timestral-28m`, `timestral-5m`, `tirex`, `tirex-2`, `toto-2-22m`, `toto-2-313m`, `toto-open-1.0`, `visiontspp-base`, `yug`

## Flagged: the scored head was never trained

These rows ran fine and are **kept**, because a number you can see beats a blank — but they do not measure the model doing this task. The checkpoint ships no trained head for it, and `init()` randomises the one that gets built. Read them as a reference point for a fine-tune column, not as zero-shot performance:

- **moment-1-large**: 101 series (std_equity_1d_10104, std_equity_1d_10107, std_equity_1d_11308, std_equity_1d_11850, std_equity_1d_12060, std_equity_1d_12490 …)
- **moment-1-small**: 101 series (std_equity_1d_10104, std_equity_1d_10107, std_equity_1d_11308, std_equity_1d_11850, std_equity_1d_12060, std_equity_1d_12490 …)

