#!/bin/bash
# watson pass 7c: put the remaining 35 series on the 32-window protocol, full fleet.
#
# Why: passes 4-7b cover 66 arena series (the half gpu7 and watson share) plus watson-only extras that
# were only ever scored at 8 windows. Pass 7 showed 8-window shares are inflated by sampling noise
# (bolt-small 42.4%% -> 15.2%% at 32), so those extras cannot be published in the same table as the
# 66. This job re-scores the extras with the same 19 model keys, horizons and window budget, so the
# merged 101-series table shares ONE protocol instead of mixing two measurements.
#
# Submit: sbatch probes/watson/watson_pass7c_extra35.sh   (from the harness root)
#SBATCH --job-name=trl-pass7c
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx_a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --output=/home/lujun.li/pass7c_watson_extra35/slurm_%%j.out
set -uo pipefail
R=/home/lujun.li/TSFM4Finance-trl/trl
P=/home/lujun.li/envs/tsfm-trl/core/bin/python
DATA=/home/lujun.li/tsfm_data/standard
OUTDIR=/home/lujun.li/pass7c_watson_extra35
MODELS=arima,moving_average,naive,seasonal_naive,theta,chronos-2,chronos-bolt-small,chronos-bolt-base,chronos-t5-small,chronos-t5-base,flowstate-r1,timesfm-2.5-200m,timesfm-3.0,ttm-r2,ttm-r3,patchtst-fm-r2,moment-1-small,moment-1-large,timemoe-50m
SERIES="std_equity_1d_10104 std_equity_1d_11850 std_equity_1d_13856 std_equity_1d_14008 std_equity_1d_14593 std_equity_1d_18163 std_equity_1d_20482 std_equity_1d_22592 std_equity_1d_34833 std_equity_1d_47896 std_equity_1d_55976 std_equity_1d_59408 std_equity_1d_66157 std_equity_1d_76076 std_equity_1d_84788 std_equity_1d_89525 std_equity_1d_92602 std_fi_1d_de_20y std_fi_1d_de_7y std_fi_1d_jp_20y std_fi_1d_jp_7y std_fi_1d_uk_10y std_fi_1d_uk_5y std_fi_1d_us_2y std_fi_1d_us_5y std_fx_1d_audjpy std_fx_1d_eurchf std_fx_1d_eurusd std_fx_1d_nzdusd std_fx_1d_usdcad std_fx_1d_usdmxn std_fx_1d_usdthb std_fx_1h_eurusd std_fx_1h_usdcad std_fx_1h_usdchf"
mkdir -p "$OUTDIR"
cd "$R" || exit 7
timeout 200 git -C "$R" pull -q --ff-only origin trl-integration 2>/dev/null \
  || echo "WARN: repo not advanced (offline or diverged); rows carry the sha printed below"
[ -x "$P" ] || { echo "FATAL: no core env at $P (run the watson env setup first)"; exit 8; }
"$P" -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 9)" || {
  echo "FATAL: core env has no CUDA on this allocation"; exit 9; }
ARGS=()
for s in $SERIES; do
  [ -d "$DATA/$s" ] || { echo "FATAL: no arena dir for $s"; exit 6; }
  ARGS+=(--series "$DATA/$s")
done
echo "-- series: $(echo "$SERIES" | wc -w) arena dirs | models: 19 | horizons 21,63 | windows 32"
echo "-- sha=$(git -C "$R" rev-parse --short HEAD) torch=$("$P" -c 'import torch;print(torch.__version__)')"
OUT=$OUTDIR/lane32.jsonl
# moment/timemoe live in their own envs; --envs is what makes those keys scoreable at all
"$P" -u scripts/sweep_evaluate.py --envs /home/lujun.li/envs/tsfm-trl "${ARGS[@]}" \
  --models "$MODELS" --horizons 21,63 --max-windows 32 --seed 0 \
  --device cuda --fresh --out "$OUT"
rc=$?
"$P" - "$OUT" <<'SUMMARY'
import json, sys
recs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
meta = next((r["meta"] for r in recs if "meta" in r), {})
ok = [r for r in recs if "meta" not in r and r.get("rows")]
bad = [(r.get("model"), str(r.get("error"))[:120]) for r in recs if "meta" not in r and not r.get("rows")]
cells = sum(len(r["rows"]) for r in ok)
print(f"models ok={len(ok)} failed={len(bad)} cells={cells}")
print(f"meta: machine={meta.get('machine')} sha={meta.get('code_sha')} device={meta.get('device')} "
      f"max_windows={meta.get('max_windows')} data_kinds={meta.get('data_kinds')}")
for m, e in bad:
    print(f"  FAILED {m}: {e}")
SUMMARY
exit $rc
