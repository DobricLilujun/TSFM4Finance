#!/usr/bin/env bash
# gpu7 (DGX Spark, GB10) pass 7b: the 11 model keys that only watson and trux measured at 32 windows.
#
# Why: the 32-window cross-machine stratum currently pairs watson (A6000) with trux (RTX 6000 Ada and
# x86 CPU) for eleven families - chronos-t5-base, flowstate-r1, timesfm-3.0, ttm-r3, patchtst-fm-r2,
# moment-1-small/large, timemoe-50m, ttm-r2, moving_average. Adding a third stack (aarch64 GB10, torch
# 2.9.1+cu130) means a family's disagreement is no longer attributable to one pair of builds. It also
# puts every published model key on every machine at one protocol, so "which architectures are
# RL/benchmark compatible" and "which numbers reproduce" answer with the same row set.
#
# GENERATED before dispatch - one file crosses the bridge:
#
#   probes/trux/bridge/gpu7_generate.sh \
#       probes/trux/bridge/gpu7_070_rest32.sh probes/trux/gpu7_full66.series /tmp/job.sh
#   probes/trux/bridge/trux_dispatch.sh /tmp/job.sh
#
# Machine-specific endpoints come from an untracked sibling file so this public tree carries no lab
# hostnames or internal IPs.
_BRIDGE_DIR="$(cd "$(dirname "$0")" && pwd)"
[ -f "$_BRIDGE_DIR/bridge.env" ] && . "$_BRIDGE_DIR/bridge.env"

set -euo pipefail
ENVROOT=${ENVROOT:-$HOME/envs/tsfm-trl}
REPO=${REPO:-}
for c in "$HOME/TSFM4Finance-trl/trl" "$HOME/TSFM4Finance-trl" "$HOME/tsfm-trl"; do
  [ -f "$c/scripts/sweep_evaluate.py" ] && { REPO=$c; break; }
done
[ -n "$REPO" ] || { echo "FATAL: no harness clone (looked for scripts/sweep_evaluate.py under \$HOME)"; exit 6; }
timeout 200 git -C "$REPO" pull -q --ff-only origin trl-integration 2>/dev/null \
  || echo "WARN: repo not advanced (offline or diverged); rows carry the sha printed below"

MARKER='@@'
# A row says which machine scored it, so a job that runs on the wrong box writes a wrong table.
HOST_NOW=$(hostname)
case "$HOST_NOW" in
  *gpu7*|*spark*) : ;;
  *) echo "FATAL: this job is written for the Spark worker, hostname=$HOST_NOW"; exit 6 ;;
esac
echo "-- host: $HOST_NOW"
TRUX=${TRUX:-"@@TRUX@@"}
TRUX_SSH=${TRUX_SSH:-"@@TRUX_SSH@@"}
SRC=${SRC:-"@@SRC@@"}
# how *this* box reaches trux (its own key), not how trux reaches this box
GPU_SSH=${GPU_SSH:-"@@GPU_SSH@@"}
# The endpoint names below were filled from trux's bridge.env, which describes *trux's* key and
# hostname. On the Spark those are wrong (job_031: "Identity file /raid/yewei/.ssh/... not
# accessible", then a DNS failure for a name only trux resolves). The worker that started this job
# already holds a working endpoint in its environment, so when it is present, it wins.
if [ -n "${BRIDGE_SSH:-}" ] && [ -n "${BRIDGE_USER:-}" ] && [ -n "${BRIDGE_HOST:-}" ]; then
  GPU_SSH="$BRIDGE_SSH"; TRUX="$BRIDGE_USER@$BRIDGE_HOST"
fi
for _v in TRUX TRUX_SSH GPU_SSH SRC; do
  case "${!_v}" in
    *"$MARKER"*) echo "FATAL: $_v still holds a generator marker; run gpu7_generate.sh"; exit 6 ;;
  esac
done
DATA=${DATA:-$HOME/tsfm_data/standard}
OUTDIR=${OUTDIR:-$HOME/spark_bridge/outbox/results}
# filled at generation time from probes/trux/gpu7_full66.series
SERIES_LIST=${SERIES_LIST:-"@@SERIES@@"}
case " $SERIES_LIST " in
  *"$MARKER"*) echo "FATAL: SERIES_LIST still holds a generator marker; generate this job"; exit 6 ;;
esac
n_ser=$(echo $SERIES_LIST | wc -w)
echo "host=$(hostname) repo=$REPO sha=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "date=$(date -u +%FT%TZ)  series=$n_ser"

echo "-- corpus: $n_ser arena dirs (pulling only what is missing from $TRUX:$SRC)"
mkdir -p "$DATA"
missing=0
for s in $SERIES_LIST; do
  [ -f "$DATA/$s/train.parquet" ] && continue
  missing=$((missing+1))
  rsync -e "$GPU_SSH" -a "$TRUX:$SRC/$s/" "$DATA/$s/" || { echo "FATAL: corpus pull failed for $s"; exit 5; }
done
echo "  pulled: $missing | present: $(ls -1 "$DATA" | wc -l)"

# The card on this box swings from 1 GiB to 40 GiB free within minutes. The floor is a wait, not a
# verdict: poll for room, then fall back to CPU - and say so, because the device column of every row
# in the lane depends on which branch was taken.
GPU_FLOOR_MIB=${GPU_FLOOR_MIB:-4000}
GPU_WAIT_SECS=${GPU_WAIT_SECS:-2700}
GPU_RETRY_SECS=${GPU_RETRY_SECS:-120}
free_mib() {
  "$ENVROOT/core/bin/python" -c '
import torch
print(torch.cuda.mem_get_info(0)[0] >> 20 if torch.cuda.is_available() else 0)
' 2>/dev/null || echo 0
}
pick_device() {
  local now end
  end=$(( $(date +%s) + GPU_WAIT_SECS ))
  while :; do
    f=$(free_mib)
    if [ "$f" -ge "$GPU_FLOOR_MIB" ]; then echo cuda; return; fi
    now=$(date +%s)
    if [ "$now" -ge "$end" ]; then
      echo "  WARN: still only $f MiB free after ${GPU_WAIT_SECS}s; this lane runs on CPU and its rows will say device=cpu" >&2
      echo cpu; return
    fi
    echo "  waiting for the GPU: $f MiB free (floor $GPU_FLOOR_MIB), retry in ${GPU_RETRY_SECS}s" >&2
    sleep "$GPU_RETRY_SECS"
  done
}
DEVICE=${DEVICE:-}
if [ -n "$DEVICE" ]; then
  echo "-- device: $DEVICE (requested explicitly; no memory poll)"
else
  echo "-- device: chosen by free memory (floor ${GPU_FLOOR_MIB} MiB, up to ${GPU_WAIT_SECS}s of waiting)"
fi

# pass 7k: the two generative checkpoints over the 35 extras, in small chunks. On this box another
# workload holds 59 GiB of the unified pool, so the lane falls back to CPU, and at CPU speed
# chronos-t5-small needs ~13 min per series: a single 35-series model run would blow any sane per-model
# timeout, and because the sweep writes ONE record per model, the timeout discards every row that model
# had already scored - which is what happened to chronos-t5-base in pass 7b. Nine series per file means
# a timeout costs a chunk, not a model. The output name is derived from the series list so four
# generated jobs from one template cannot overwrite each other.
MODELS=chronos-t5-small,chronos-t5-base
ARGS=()
for s in $SERIES_LIST; do ARGS+=(--series "$DATA/$s"); done
OUT=$OUTDIR/gpu7_pass7k_t5_$(printf "%s" "$SERIES_LIST" | md5sum | cut -c1-8).jsonl
echo "== windows=32 -> $OUT"
if [ -n "$DEVICE" ]; then DEV=$DEVICE; else DEV=$(pick_device); fi
echo "  device for this lane: $DEV"
"$ENVROOT/core/bin/python" -u "$REPO/scripts/sweep_evaluate.py" \
  "${ARGS[@]}" --envs "$ENVROOT" --models "$MODELS" \
  --horizons 21,63 --max-windows 32 --ctx 256 --seed 0 --timeout 7200 \
  --out "$OUT" --device "$DEV" --fresh

"$ENVROOT/core/bin/python" - "$OUT" <<'SUMMARY'
import json, sys
recs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
meta = next((r["meta"] for r in recs if "meta" in r), {})
ok = [r for r in recs if "meta" not in r and r.get("rows")]
bad = [(r.get("model"), str(r.get("error"))[:160]) for r in recs if "meta" not in r and not r.get("rows")]
cells = sum(len(r["rows"]) for r in ok)
print(f"models ok={len(ok)} failed={len(bad)} cells={cells}")
print(f"meta: machine={meta.get('machine')} sha={meta.get('code_sha')} device={meta.get('device')} "
      f"max_windows={meta.get('max_windows')} data_kinds={meta.get('data_kinds')}")
for m, e in bad:
    print(f"  FAILED {m}: {e}")
SUMMARY

echo "== staging the lane where the worker ships it from"
# The return leg must not invent an endpoint. The trux-side key path and hostname that
# bridge.env knows about are wrong on this machine - job_031 died with "Identity file
# /raid/yewei/.ssh/id_ed25519_gm_transfer not accessible" and then a DNS failure for
# trux-tsubame.uni.lux, while the worker itself had been dialling trux successfully for
# days. The worker pushes its whole outbox with the config it was started with, so the
# job only has to leave the lane in outbox/results. A direct push is best-effort, using
# the endpoint this process was actually given, never a path baked in at generation time.
mkdir -p "$HOME/spark_bridge/outbox/results"
cp -a "$OUT" "$HOME/spark_bridge/outbox/results/" 2>/dev/null || true
if [ -n "${BRIDGE_SSH:-}" ]; then
  rsync -e "$BRIDGE_SSH" -a "$OUT" "$BRIDGE_USER@$BRIDGE_HOST:$BRIDGE_DIR/outbox/results/" \
    && echo "  sent directly" || echo "  staged locally; the worker will ship it"
else
  echo "  staged locally; no endpoint in this environment"
fi
