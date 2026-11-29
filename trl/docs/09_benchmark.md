# 09 · Running this as a benchmark

The compatibility matrix answers **"does this architecture work here at all"**. A
benchmark answers a different question: **"how well does it forecast, and how do the
architectures compare"**. Both run through the same API, and conflating them is the most
common way to over-claim from this repo, so the two are kept formally separate here.

## The two claims, in one table

| | question | command | what a ✅ / a number means |
|---|---|---|---|
| **compatibility** | can the architecture be loaded, forecast, be scored, and be reached by a training/RL path in *this* environment | `tsfm-trl doctor` → `COMPATIBILITY.md` | the code ran end-to-end at smoke size; nothing about accuracy |
| **effectiveness** | how accurate is it, and how does it compare across families, horizons, domains | `tsfm-trl evaluate` (`forecast_eval`) | numbers on held-out windows with a defined metric, split and seed |

`COMPATIBILITY.md` deliberately contains **no accuracy numbers**. Its fine-tune column
carries a two-step loss for one reason only: to prove the objective is differentiable and
the logging works. Reading it as "fine-tuning helped" is a category error
(`docs/03_fine_tune.md`).

## Metrics that exist (all hand-written, all NaN-safe)

`tsfm_trl/eval/metrics.py`, on the canonical `LEVELS` grid unless stated otherwise:

| family | function | note |
|---|---|---|
| point | `rmse`, `mae`, `mape`, `smape`, `nd` | scale-free ones (`nd`, `smape`) for cross-series comparison |
| scale-free skill | `mase`, `relative_skill` | both need the training span and a `season` (1 for the finance panels) |
| direction | `directional_accuracy` | anchor-relative: the last observed value by default, which is the version that matters for the finance labels (`docs/07_finance_tasks.md`) |
| ranking | `rank_corr` | per-window Spearman, useful for signal-style tasks |
| probabilistic | `pinball`, `crps_from_quantiles`, `wql`, `quantile_coverage` | quantile-based; **coverage only counts bands the model actually emits** — a model that ships 9 levels is not scored on 21 |
| classification | `classification_report` | PR-AUC (multiclass OVR), ROC-AUC, macro-F1, F2-beta, precision/recall, base rate; hard labels give `nan` for PR/ROC rather than a fabricated score |

`forecast_report(y, pred, train)` bundles the point + probabilistic set into one dict;
`forecast_eval(...)` produces one row per (span, horizon).

## Protocol

The library fixes the parts of a protocol that would otherwise differ per family:

* **one quantile grid** (`LEVELS`, 21 levels) — adapters that emit fewer levels are
  mapped onto their own subset and `Pred.meta["levels_emitted"]` records it;
* **one normalisation of the question** — anchor-relative targets for the finance labels,
  and the model's own scaler is never re-implemented outside the adapter;
* **context handling** — `ctx_step`/`max_context` per adapter, left-padding with the
  model's own pad mask instead of zeros (Moirai, FlowState) — a silent zero-pad changes
  the score for patch models; and `min_context` for checkpoints that declare a fixed
  input length (Granite/TTM): the evaluation window is raised to it, or padded with the
  oldest observation when the span cannot supply it, because feeding a shorter window
  makes those models pad themselves and scale the answer by the padded fraction;
* **split discipline** — `SeriesDataset.splits`, and any checkpoint carries
  `split_end` so `load_finetuned` can refuse an evaluation window that overlaps training.

Budget names in `TrainingConfig` are also evaluation sizes:

```python
BUDGETS = {"fs16": 16 windows / 40 steps / lr 1e-5,
           "fs64": 64 windows / 120 steps / lr 1e-5,
           "full": all windows / 3 epochs / lr 5e-6}
```

## Running an effectiveness pass

One model, several horizons, JSON rows out (stdout is a data channel — progress lines go
to stderr):

```bash
tsfm-trl evaluate --model chronos-2 --series px.csv --horizons 21,63,126 --ctx 512
tsfm-trl evaluate --model chronos-2 --adaptation reports/ft/chronos-2__…/model.pt \
                  --series px.csv --horizons 21,63
```

The second form is the zero-shot-vs-adapted comparison: the checkpoint's provenance
(base id, peft level, trained parameter names, `split_end`) is validated on load, so the
comparison cannot silently swap a TimesFM head onto a Moirai trunk or evaluate on
windows the run trained on.

The whole registry at once, one interpreter per family, one row per model per series per
horizon — this is what produced `EFFECTIVENESS.md` (rendered as the site's *Measured effectiveness* page):

```bash
# canonical series: fev-style directories with real train/validation/test splits and
# OHLCV covariates (panel-consuming models such as Kronos need them)
scripts/sweep_evaluate.py \
    --series data/open/sp500_long --series data/open/audusd --series data/open/btc_crypto \
    --horizons 21,63,126 --max-windows 12 --spans all \
    --out reports/effectiveness_dgx.jsonl --fresh

# merge several machines/runs; merging is per (model, series, span, horizon), so partial
coverage from different machines unions instead of overwriting, and every row keeps the
machine/interpreter/torch stamp of the run that produced it
scripts/sweep_evaluate.py --report reports/effectiveness_dgx.jsonl,\
reports/effectiveness_watson.jsonl,reports/effectiveness_laptop_vendor.jsonl \
    --md EFFECTIVENESS.md
```

The sweep refuses to run a model in an environment the registry does not name for it (a
missing env is a recorded skip, not a `core` fallback), writes rows to JSONL as they
land, and stamps each run with its machine, series, spans and window count — so a
published table can always be traced to the interpreter that produced each row.

Reward runs get the same treatment: `scripts/reward_seeds.py --model … --seeds 0,1,2`
reports the spread of the late-minus-early reward delta instead of one curve.

Through the API, which is what a sweep should use:

```python
from tsfm_trl import ModelHub
from tsfm_trl.eval.evaluate import forecast_eval

m = ModelHub.load("moirai-1.1-R-small", device="cuda", ctx_cap=512, batch=16)
rows = forecast_eval(m, "panels/px.csv", horizons=(21, 63, 126),
                     spans=("test",), ctx=512, max_windows=64, seed=0, season=1)
```

Across environments, use the same subprocess dispatch the matrix uses — one interpreter
per family (`envs/local.json`), because the family pins are mutually contradictory
(`docs/01_install.md`):

```bash
tsfm-trl doctor --all-envs --tasks load,predict,quantiles \
                --json reports/matrix_bench_core.json
```

`predict` is the benchmark's inference half: every row that is ✅ there can be dropped
into `forecast_eval` without further adaptation work.

### Sampling noise (measured 2026-11-27, four arena series, same bytes, same code)

`--max-windows` draws the test windows **uniformly at random**; same seed, same windows. At the
fleet default of 8 windows per cell, seed 0 vs seed 1 moves naive's own MASE by ~55% median
(max 100%), a model's MASE by ~54%, and the paired model/naive ratio by ~12% (max 25%). At 32
windows: ~21%, ~13%, ~7%. So aggregate shares over hundreds of cells are trustworthy, a single
cell within ~12% of parity is not a win or a loss, and `n_windows` + lane `seed` are part of the
merge protocol signature (`proto`) and a hard precondition in `cross_machine_check.py`.

**The noise does not average out symmetrically, because the headline statistic is a threshold.**
Pass 7 re-scored the same 66 series on the same node at 32 windows: *every* model's beat-naive share
fell (`chronos-bolt-small` 42.4% -> 15.2%, `arima` 56.1% -> 40.9%), the head-to-head
`chronos-bolt-small > chronos-2` moved 53.8% -> 40.2%, and **32.3% of cells change winner** between
the two window counts. Cause: the per-cell model/naive ratio is centred just *above* 1 with a wide
spread at 8 windows, so counting cells below 1.0 collects more false wins than true ones. Table and
mechanism in docs/08 ("The beat-naive share is a threshold on a noisy number"); reproduce with
`probes/window_sensitivity.py`. The 64-window pass says where it stops: 32w vs 64w shares differ by at
most 8 pp, so 32 is enough. Consequence for this document: **every share in the tables below is an
8-window number and is labelled as such**; any pass whose numbers will be quoted runs at
`--max-windows 32` (now the default of `sweep_evaluate.py`).

## Reporting rules (what goes in a table, what does not)

1. **Report the metric family the model can serve.** A point-only head (TTM r2/r3) has no
   CRPS; write `—`, do not integrate a degenerate distribution. Same reason TiRex's
   NPP and Chronos-Bolt's samples both get empirical quantiles first: different routes to
   the same grid, then the same metric.
2. **Report coverage per emitted band** and say which bands (`Pred.meta`).
3. **One row per (model, environment)**; a model that is ✅ on one machine and OOM on
   another is a fact about the machine, and the matrix keeps both under *other machine*.
4. **State the parameter budget for adapted rows** — `peft="lora"` now means a frozen
   trunk, and `TrainResult.trainable_parameters` is the number to print
   (`docs/08_known_issues.md` explains why that sentence exists).
5. **Multiple seeds and windows.** A single 16-window pass is a smoke test; the harness
   defaults are deliberately smoke-sized (`fs16`/`fs64`) so an accidental 10-hour run is
   impossible by default.
6. **Baselines in the same table.** `naive`, `seasonal_naive`, `theta`, `arima`,
   `moving_average` are registered models with their own rows, so every effectiveness
   table can carry skill relative to them (`relative_skill`, MASE) rather than raw loss.

## What pass 1 shows (and what it does not license)

43 of 46 registry models have rows; the three that do not are named in the table with
their reason (TimeMoE ran out of a 6 GB laptop GPU, TiRex-2's mLSTM kernels fail on this
toolchain, VisionTS++ ships weights with no installable package). All numbers are
zero-shot, one seed, 12 windows per pass, on three daily series.

* **No published checkpoint beats the trivial scaler on point accuracy at these
  horizons.** On `sp500_long` every model — statistical baseline or foundation model —
  has MASE above ~4 at h=21 and above ~9 at h=126. MASE normalises by the in-sample mean
  |Δ| of the training span, so this says: at three-week and half-year horizons on a daily
  index, the level scale dominates and none of these weights produce point-forecast skill
  over "tomorrow ≈ today".
* **Directional accuracy sits at 0.5.** The best cells in the `dir-acc` column are
  ~0.53–0.59 and many are below 0.5, which is what noise looks like. For a finance
  benchmark that is the headline result, not a caveat.
* **What does separate the models is calibration.** On `sp500_long` at h=21 TiRex's
  nominal 80% band covers 0.81 (close to nominal), Chronos-T5-base's covers 0.74, and
  ARIMA's covers 0.98 — ARIMA's intervals are simply too wide. At h=126 on
  `btc_crypto`, coverage collapses for the same models (TiRex 0.27, ARIMA 0.30): long
  crypto bands from these weights are not usable as stated. A point-only model cannot
  even be charged with this failure, which is why the `pt` marker matters.
* **Ranking is not stable across series or horizon.** TiRex and Moirai-1.1-R-base lead on
  the index; Moirai-2.0-R-small and t0-gamma lead on crypto at h=126. Anyone quoting "X
  is the best TSFM" from one dataset is quoting noise.
* **The benchmark found a library bug the compatibility matrix could not.** TiRex's
  roll-forward path for horizons longer than one vendor output block mixed the batch axis
  into a 1-D context and raised — at `h ≤ 63` (the matrix grid) that code never ran, so
  the model "worked". It is now fixed and measurable, and it happens to be the best
  zero-shot point model on the index. A green `✅` in a capability matrix is evidence the
  call returned, not that the numbers are right.

What this does **not** license: any statement about a family being better in general
(12 windows, one seed, three daily series), anything about *adapted* checkpoints (not
run), or the word "significant" (no variance estimate exists for a forecast row).

## What pass 3 shows (the whole `standard/` corpus: 101 series, 3,628 cells)

Scope: every one of the 101 independent per-instrument series in `standard/`, 19 models,
horizons 21 and 63, 8 windows per series, one seed, zero-shot. Series were split 66/35
between trux (2× RTX 6000 Ada, `core`+`moment`+`timemoe` envs) and watson (one A6000 via
SLURM, `core` only), disjoint, allocated 2:1 inside every dataset family so neither
machine's table is confounded with one family. Merged per `(model, series, span, horizon)`.

Median MASE relative to the naive scaler on the same cell (1.00 = equal), share of cells
where the model beat naive:

| model | cells | beat naive | med MASE/naive | med MASE | cov@40 | ctx |
|---|---:|---:|---:|---:|---:|---:|
| `arima` | 202 | **55%** | 1.00 | 4.50 | 0.47 | 256 |
| `chronos-2` | 202 | 40% | 1.02 | 4.66 | 0.38 | 256 |
| `chronos-bolt-small` | 202 | 41% | 1.03 | 4.73 | 0.38 | 256 |
| `theta` | 202 | 30% | 1.04 | 4.79 | — | 256 |
| `chronos-bolt-base` | 202 | 32% | 1.04 | 4.99 | 0.39 | 256 |
| `chronos-t5-base` | 202 | 35% | 1.05 | 4.99 | 0.33 | 256 |
| `chronos-t5-small` | 360 | 2.626% | 7.849% | 12.346% | 212 |
| `chronos-t5-base` | 136 | 2.520% | 8.347% | 12.888% | 81 |
| `ttm-r3` | 264 | 1.758% | 6.124% | 12.781% | 120 |
| `moment-1-small` | 202 | 0.632% | 2.872% | 4.120% | 16 |
| `moment-1-large` | 202 | 0.251% | 0.961% | 2.035% | 1 |
| `patchtst-fm-r2` | 378 | 0.081% | 0.496% | 1.193% | 0 |
| `timemoe-50m` | 136 | 0.006% | 0.213% | 1.466% | 0 |
| `flowstate-r1` | 356 | 0.000% | 0.197% | 0.687% | 0 |
| `timesfm-2.5-200m` | 462 | 0.000% | 0.000% | 0.001% | 0 |
| `timesfm-3.0` | 458 | 0.000% | 0.000% | 1.390% | 0 |
| `chronos-2`, `chronos-bolt-small`, `chronos-bolt-base` | 1,398 | 0.000% | 0.000% | 0.000% | 0 |
| `arima`, `naive`, `seasonal_naive`, `theta` | 1,864 | 0.000% | 0.000% | 0.000% | 0 |
| `ttm-r2` | 466 | 0.000% | 0.000% | 0.000% | 0 |
| `moving_average` | 202 | 0.000% | 0.000% | 0.000% | 0 |

**6,884 cross-stack comparisons over four hosts** (`gpu7` GB10/aarch64 torch 2.9.1+cu130, `sedan-gpu3`
and `sedan-gpu2` A6000 torch 2.7.1+cu128, `trux-tsubame` RTX 6000 Ada and CPU), **12 of 19 families at
0.000% median**, and every out-of-tolerance cell in the whole set belongs to the two generative
`chronos-t5` checkpoints, the NaN-unstable `ttm-r3`, and `moment-1-small` (0.63% median, just outside
the band). Full table: `reports/pass7c_merged/crossmachine_32w_four_hosts.md`.

Pass 7d (`probes/watson/watson_pass7d_recheck.sh`, watson job 3394) sharpens what that means: the same
eleven keys were re-scored on a **second A6000 node** with the same envs, torch build, seed and bytes.
Seven of eleven families are bit-exact again, but `chronos-t5-base` still disagrees by **2.167% median
/ 10.769% max** - so the exception is not hardware and not the software stack, it is **token-sampling
decoding being irreproducible across processes**. `patchtst-fm-r2` is the mirror case (0.000%
host-to-host, 0.08-0.11% between `trux` and `watson`: kernel-order, i.e. hardware). `ttm-r3` is its own
instability (0.684% host-to-host, and only 64 of 132 pairs even comparable). See docs/08.

`gpu7` now contributes a genuinely different stack - GB10, aarch64, torch 2.9.1+cu130 - for six of the
keys it swept at 32 windows (`ttm-r2`, `ttm-r3`, `timesfm-2.5-200m`, `timesfm-3.0`, `flowstate-r1`,
`patchtst-fm-r2`), all of which stay inside the tolerance band against both A6000 hosts. Its lane
carries no `moment`/`timemoe` rows (that machine has only the `core` env) and no `chronos-t5-base` rows
(the model record was never flushed after a per-model timeout). How that lane went missing for two days
and what it actually was is written up in docs/08.

The 101-series 8-window table (passes 3-6, `reports/pass3_merged/`, `probes/pass4_merge_files.txt`)
stays in the repo and is labelled as such; it is not comparable to the table above.

## What is *not* done yet (so nobody reads it in)

* The effectiveness sweep that *has* been run is zero-shot only: 46 registry models ×
  3 canonical series (`sp500_long`, `audusd`, `btc_crypto`) × horizons 21/63/126, 12
  windows per pass, one seed, on three machines (DGX Spark aarch64, an x86 node with an
  RTX A6000, and a 6 GB laptop for the vendor-family models). The result lives in
  `EFFECTIVENESS.md` (rendered as the site's *Measured effectiveness* page).
* What that does **not** cover: more than one seed (so no confidence intervals on any
  cell), more datasets or frequencies (three daily series is a start, not GIFT-Eval),
  adapted checkpoints (`--spans test` + `--adaptation <ckpt>`, never `all`), and any
  statement that a family is "better" — with one seed and twelve windows a MASE ordering
  is a measurement, not a verdict.
* No multi-seed confidence intervals, no Diebolt–Mariano / MZ statistics, no horizon-grid
  plots.
* The finance label set (`dir5`, `extreme`) and a tiny public UEA/UCR subset are wired for
  classification; external-validity classification numbers across all 46 models are not
  in the repo either.
* Fine-tune effectiveness (does adaptation improve out-of-sample skill, per family, at a
  stated parameter budget) is a separate experiment that the checkpoint provenance format
  is designed to make auditable, and has not been run at benchmark scale.

If a paper table is the goal, the honest structure is: **compatibility matrix** (this
repo, complete), **effectiveness table** (to run: `evaluate` across families × horizons ×
budgets, with baselines), **adaptation table** (zero-shot vs LoRA at a stated budget, for
the 29 families where the training path exists).
