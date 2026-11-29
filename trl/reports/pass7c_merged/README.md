# Pass 7c merged report: the whole fleet on the whole corpus at one protocol

`PASS7c_full_corpus_32w.md` is the full per-cell merge: **19 model keys × 101 arena series ×
horizons 21/63 at `--max-windows 32`, seed 0**, arena-parquet data path, on four machines (`trux`
x86 CPU + RTX 6000 Ada, `watson` sedan-gpu2/sedan-gpu3 RTX A6000, `gpu7` GB10 for the eight keys it
re-scored at this window count). The site page (`EFFECTIVENESS.md`, rendered at `docs/effectiveness.md`)
is the `--summary-only` form of the same merge: GitHub Pages will not serve the directory URL for the
2 MB page this table used to be (docs/08).

Protocol, in one line: same bytes (`data_hash` recorded per row), same window sample (32 windows,
seed 0), same horizons, same context policy per family, zero-shot only. Rows carry `model_key`,
`machine`, `code_sha`, `torch`, `device`, `data_kind`, `data_hash`, `n_windows` and `max_windows`, so
any two rows can be checked for whether they are the same measurement.

Reproduce:

```bash
TSFMTRL_PY=/path/to/core/env/bin/python
$TSFMTRL_PY scripts/sweep_evaluate.py --report "$(grep -v '^#' probes/pass7c_merge_files.txt | grep -v '^$' | tr '\n' ',' | sed 's/,$//')" \
    --md reports/pass7c_merged/PASS7c_full_corpus_32w.md            # full per-cell table
$TSFMTRL_PY scripts/sweep_evaluate.py --report "…same list…" --summary-only --md EFFECTIVENESS.md   # the site page
$TSFMTRL_PY probes/crossmachine_table.py $(grep -v '^#' probes/pass7c_merge_files.txt | grep -v '^$')  # per-family stack gaps
$TSFMTRL_PY probes/pass4_share_bootstrap.py $(grep -v '^#' probes/pass7c_merge_files.txt | grep -v '^$')  # series-level CIs
```

What the classification section means: **4,514 pairs are the same bytes measured on a different
stack** (their gap is the reproducibility spread: median 0.000%, max 17.382%, all of it in the two
generative `chronos-t5` checkpoints, `ttm-r3` and `moment-1-small`), **90 pairs changed what was
measured** (all `ttm-r3`, whose surviving-window count differs per stack because of its NaN
instability), **0 pairs share a full signature** (no run-variance measurement exists in this corpus).

Missing by design: `gpu7`'s pass-7b lane (the eleven keys it never got to at 32 windows — its worker's
inbox pull died silently while the heartbeat kept beating, docs/08). The eleven families keep
`watson`|`trux` replication.
