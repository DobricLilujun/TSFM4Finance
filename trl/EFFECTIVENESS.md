# Effectiveness benchmark

Generated 2026-11-29 01:52:40 from 8 lane files: `reports/pass7_watson_win/lane_win32.jsonl` (sedan-gpu3), `reports/pass7_trux_win/lane_cuda-a.jsonl` (trux-tsubame), `reports/pass7_trux_win/lane_cuda-b.jsonl` (trux-tsubame), `reports/pass7b_trux_32/lane_cuda-a.jsonl` (trux-tsubame), `reports/pass7b_trux_32/lane_cuda-b.jsonl` (trux-tsubame), `reports/pass7b_trux_32/lane_cpu.jsonl` (trux-tsubame), `reports/pass7b_watson_32/lane32.jsonl` (sedan-gpu3), `reports/pass7_gpu7_win/gpu7_pass7_win32.jsonl` (gpu7) — 2508 evaluation rows over 66 series, horizons 21, 63. Protocol: `docs/09_benchmark.md`.

Rows are **zero-shot** (no adaptation) and slide windows over the span(s) named above — for zero-shot rows the whole series is legitimate because the model saw no training data; an *adapted* checkpoint must be scored with `--spans test`, or the comparison leaks. Same horizon grid, same window count, same seed for every model. Rows carry the **registry key the sweep requested** (adapters may report a family-level key internally). `ctx` is the context actually used (an oversized one is clamped to the span, which is recorded, not hidden). **CRPS/WQL/pinball appear only for models that emit quantiles**; a point-only model gets point metrics and is marked `pt` — a probabilistic column with a dash is not a zero. `skill` is `1 − MASE` (MASE normalises by the in-sample mean |Δ| of the train span), so MASE is the column to read and a negative skill means the model lost to that trivial scaler on this series. `cov@80` is empirical coverage of the nominal 80% band (`nominal_80` in the JSON rows carries the nominal value the model actually claims, which is not always exactly 0.8 for models with their own quantile grid).

## Which interpreter produced which row

Every model runs in the venv its registry env names; a device column is there because CPU-versus-GPU changes the numbers. `?` means the field was not recorded by that run, or the interpreter path is relative to a different machine and cannot be probed from here ('not probed') — treat those rows as provenance-incomplete.

| interpreter | machine | device | torch (cuda?) | models |
|---|---|---|---|---|
| `/home/lujun.li/envs/tsfm-trl/core/bin/python` | sedan-gpu3 | cuda | 2.7.1+cu128 (cuda) | `chronos-t5-base`, `flowstate-r1`, `moving_average`, `patchtst-fm-r2`, `timesfm-2.5-200m`, `timesfm-3.0`, `ttm-r2`, `ttm-r3` |
| `/home/lujun.li/envs/tsfm-trl/moment/bin/python` | sedan-gpu3 | cuda | 2.7.1+cu128 (cuda) | `moment-1-large`, `moment-1-small` |
| `/home/lujun.li/envs/tsfm-trl/timemoe/bin/python` | sedan-gpu3 | cuda | 2.7.1+cu128 (cuda) | `timemoe-50m` |
| `/home/yiqun/envs/tsfm-trl/core/bin/python` | gpu7 | cpu | 2.9.1+cu130 (cuda) | `arima`, `chronos-2`, `chronos-bolt-base`, `chronos-bolt-small`, `chronos-t5-small`, `naive`, `seasonal_naive`, `theta` |

## Headline ranking

`beat naive` is the share of cells where the model's MASE beats the **naive row scored on the same (series, span, horizon) cell** - not MASE < 1: MASE's denominator is the in-sample mean |delta| of the train span, so on these series naive itself sits near 4.5 and a MASE < 1 test calls everything a loss. The ratio column is the median of per-cell `mase_model / mase_naive`, which is comparable across data paths (same bytes, same split, same denominator on both sides); raw median MASE is scoped to this pass. `ctx` prints the context lengths actually used - different ctx is a different measurement. `win` is the number of windows sampled per cell, and `--max-windows` draws them **uniformly at random** from the test span, so the window count is part of the measurement, not a knob: switching seed at 8 windows moves naive's own MASE ~55% median (max 100%) and the paired model/naive ratio ~12% (max 25%); at 32 windows those fall to ~21% and ~7% (measured 2026-11-27 on four arena series, same bytes, same code). Worse than noise: the share is a **threshold on that noisy ratio**, and the ratio sits just above 1, so a small window count inflates it. Re-scoring the same 66 series at 32 windows instead of 8 lowered every model's share (`chronos-bolt-small` 42.4% -> 15.2%, `arima` 56.1% -> 40.9%) and moved one pairwise ordering; 32.3% of cells change winner between 8 and 32 windows. A single cell within ~12% of parity is neither a win nor a loss - read aggregate shares at 32 windows or more, not cells. `no measurement` counts cells whose windows were all non-finite or unscored; those never enter a median.

| model_key | cells | beat naive | med MASE/naive | median MASE | median RMSE | ctx | win | no measurement |
|---|--:|--:|--:|--:|--:|---|--:|--:|
| `arima` | 132 | 41% (54/132) | 1 | 5.49 | 2.14 | 256 | 32 | 0 |
| `chronos-2` | 132 | 22% (29/132) | 1.03 | 5.72 | 2.37 | 256 | 32 | 0 |
| `flowstate-r1` | 132 | 20% (26/132) | 1.25 | 6.47 | 2.35 | 1536 | 32 | 0 |
| `timesfm-2.5-200m` | 132 | 19% (25/132) | 1.05 | 5.8 | 2.33 | 256 | 32 | 0 |
| `chronos-t5-base` | 132 | 17% (23/132) | 1.07 | 5.92 | 2.26 | 256 | 32 | 0 |
| `theta` | 132 | 16% (21/132) | 1.06 | 5.79 | 2.36 | 256 | 32 | 0 |
| `chronos-bolt-small` | 132 | 15% (20/132) | 1.05 | 5.81 | 2.36 | 256 | 32 | 0 |
| `ttm-r2` | 132 | 14% (18/132) | 1.13 | 6 | 2.46 | 512 | 32 | 0 |
| `chronos-bolt-base` | 132 | 12% (16/132) | 1.08 | 6.07 | 2.33 | 256 | 32 | 0 |
| `chronos-t5-small` | 132 | 11% (14/132) | 1.07 | 6.11 | 2.24 | 256 | 32 | 0 |
| `timesfm-3.0` | 132 | 10% (13/132) | 1.09 | 5.88 | 2.44 | 256 | 32 | 0 |
| `patchtst-fm-r2` | 132 | 9% (12/132) | 1.2 | 6.38 | 2.64 | 512 | 32 | 0 |
| `seasonal_naive` | 132 | 7% (9/132) | 1.1 | 5.99 | 2.35 | 256 | 32 | 0 |
| `moving_average` | 132 | 2% (2/132) | 1.22 | 6.86 | 2.56 | 256 | 32 | 0 |
| `timemoe-50m` | 132 | 1% (1/132) | 1.48 | 8.05 | 2.79 | 256 | 32 | 0 |
| `naive` | 132 | 0% (0/132) | 1 | 5.47 | 2.14 | 256 | 32 | 0 |
| `moment-1-large` | 132 | 0% (0/132) | 2.47 | 12.8 | 4.57 | 256 | 32 | 0 |
| `moment-1-small` | 132 | 0% (0/132) | 2.51 | 12.9 | 4.6 | 256 | 32 | 0 |
| `ttm-r3` | 132 | 0% (0/92) | 3.51 | 19.1 | 3.04 | 512 | 32 | 40 |

_Per-cell tables are omitted (`--summary-only`): a 3,600-row page is ~2 MB of HTML, and GitHub Pages does not serve the directory URL for a page that large - the full tables live in the repo's merged report instead._

## Repeated cell keys: 2332

These `(model, series, span, horizon)` keys were measured more than once in the merge inputs; the table keeps the newest. Every pair is classified by what changed. **3260** pairs asked the same question of the same bytes (same ctx, `data_hash`, window count) on a different stack - machine, torch build or commit - so their gap is the **reproducibility spread**. **62** pairs changed what was measured (context contract, data path, window sample): their gap is the size of that change, not noise. **0** pairs share a full signature, so their gap is run variance.

Superseded by a protocol change (what was measured differs): ttm-r3 (62)

Re-measured on another stack (same bytes, same protocol): naive (264), seasonal_naive (264), arima (264), theta (264), chronos-bolt-small (264), chronos-bolt-base (264), chronos-2 (264), chronos-t5-small (198)

Stack-to-stack gap on those pairs: median 0.000%, max 12.781% - the per-family version of this number is `probes/trux/cross_machine_check.py`.

Quote a model's ranking only where its gap to the next model exceeds the spread above and the series-level confidence interval from `probes/pass4_share_bootstrap.py`; a share is a resample of ~100 series, so two models whose intervals overlap are tied however the table orders them.

## Not in this table (27 of 46 registry models)

No row was produced for these yet — they are **not** measured here, and their absence is not a pass:

`aurora`, `hirondel-7m`, `kairos-10m`, `kairos-50m`, `kronos-base`, `kronos-mini`, `kronos-small`, `moirai-1.1-R-base`, `moirai-1.1-R-small`, `moirai-2.0-R-small`, `moirai-moe-1.0-R-base`, `sundial-base-128m`, `t0-alpha`, `t0-beta`, `t0-gamma`, `timesfm-2.0-500m`, `timestral-123m`, `timestral-209m`, `timestral-28m`, `timestral-5m`, `tirex`, `tirex-2`, `toto-2-22m`, `toto-2-313m`, `toto-open-1.0`, `visiontspp-base`, `yug`

## Flagged: the scored head was never trained

These rows ran fine and are **kept**, because a number you can see beats a blank — but they do not measure the model doing this task. The checkpoint ships no trained head for it, and `init()` randomises the one that gets built. Read them as a reference point for a fine-tune column, not as zero-shot performance:

- **moment-1-large**: 66 series (std_equity_1d_10107, std_equity_1d_11308, std_equity_1d_12060, std_equity_1d_12490, std_equity_1d_13901, std_equity_1d_13928 …)
- **moment-1-small**: 66 series (std_equity_1d_10107, std_equity_1d_11308, std_equity_1d_12060, std_equity_1d_12490, std_equity_1d_13901, std_equity_1d_13928 …)

