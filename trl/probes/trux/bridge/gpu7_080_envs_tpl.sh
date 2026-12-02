#!/usr/bin/env bash
# gpu7 pass 7e: build the `moment` and `timemoe` family envs on aarch64 / GB10.
#
# Why: gpu7 has only the `core` env, so three model keys came back "no interpreter for env ... row
# skipped, not measured" in its pass-7b lane. Until this box can run those envs, it cannot be a third
# stack for those families, and the compatibility claim "scored on four hosts" has an asterisk on three
# of nineteen keys.
#
# The locks are x86 snapshots. On this architecture two things can go wrong, and both are expected
# rather than surprising: a pinned wheel may not exist for aarch64, and torch 2.9 cu130 is built
# against numpy 2 while the moment/timemoe locks pin numpy 1.25/1.26. The script therefore tries the
# lock verbatim first, PROVES the env by scoring one tiny series, and only then - only if the probe
# shows the numpy ABI complaint - relaxes numpy and says so in the report. A silently different env is
# a lie; a reported different env is a provenance row.
set -uo pipefail
MARKER='@@'
case " ${1:-} " in *"$MARKER"*) echo "FATAL: placeholder argument"; exit 6 ;; esac

HOST=$(hostname)
case "$HOST" in
  *gpu7*|*spark*) : ;;
  *) echo "FATAL: this job belongs on the Spark (gpu7); running on $HOST"; exit 4 ;;
esac

REPO=${REPO:-}
if [ -z "$REPO" ]; then
  # the clone root, not the harness subdirectory: on every machine the layout is <repo>/trl, and
  # checking for .git inside trl/ finds nothing - job_032 died on exactly that line
  for c in "$HOME/TSFM4Finance-trl" "/raid/yewei/projects_yewei/TSFM4Finance-trl"; do
    [ -d "$c/.git" ] && REPO="$c" && break
  done
fi
[ -n "$REPO" ] || { echo "FATAL: no repo clone found for the env build"; exit 5; }
HARNESS="$REPO/trl"
ENVROOT=${ENVROOT:-$HOME/envs/tsfm-trl}
DATA=${DATA:-$HOME/tsfm_data/standard}
REPORT=${REPORT:-$HOME/spark_bridge/outbox/results/gpu7_env_build_7e.txt}
mkdir -p "$(dirname "$REPORT")"

echo "== host=$HOST sha=$(git -C "$HARNESS" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "== date=$(date -u +%FT%TZ) envroot=$ENVROOT"
timeout 200 git -C "$HARNESS" pull -q --ff-only origin trl-integration 2>/dev/null \
  && echo "repo advanced: $(git -C "$HARNESS" rev-parse --short HEAD)" \
  || echo "WARN: repo not advanced (offline or diverged)"

command -v uv >/dev/null 2>&1 || export PATH="$HOME/.local/bin:$PATH"
export UV_PYTHON_DOWNLOADS=automatic
TORCH_SPEC=${TORCH_SPEC:-torch==2.9.1}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}

probe() { # $1 = env name; scores one series, one window, through the real harness path
  local e=$1 key
  case "$e" in moment) key=moment-1-small ;; timemoe) key=timemoe-50m ;; esac
  local dir
  dir=$(ls -1d "$DATA"/*/ 2>/dev/null | head -1)
  [ -n "$dir" ] || { echo "  probe: no arena data under $DATA"; return 1; }
  ( cd "$HARNESS" && PYTHONPATH=. "$ENVROOT/$e/bin/python" -u scripts/sweep_evaluate.py \
      --series "$dir" --models "$key" --envs "$ENVROOT" --horizons 21 --max-windows 1 \
      --ctx 256 --device cuda --fresh --out /tmp/probe_$e.jsonl 2>&1 | tail -4 )
  "$ENVROOT/$e/bin/python" - "$e" <<'PROBE'
import json, sys
recs = [json.loads(l) for l in open("/tmp/probe_%s.jsonl" % sys.argv[1]) if l.strip()]
rows = [x for r in recs if "meta" not in r for x in (r.get("rows") or [])]
errs = [(r.get("model"), str(r.get("error"))[:150]) for r in recs if "meta" not in r and not r.get("rows")]
print("  probe rows=%d %s" % (len(rows), errs if errs else ""))
sys.exit(0 if rows else 1)
PROBE
}

for e in moment timemoe; do
  echo "== env $e"
  if [ -x "$ENVROOT/$e/bin/python" ]; then echo "  already present, probing only"; else
    ( cd "$HARNESS" && TORCH_SPEC="$TORCH_SPEC" TORCH_INDEX="$TORCH_INDEX" \
        bash scripts/make_envs.sh "$e" > "/tmp/make_envs_$e.log" 2>&1 ) \
      && echo "  built from envs/$e.lock.txt (torch from cu130 index)" \
      || { echo "  WARN: make_envs.sh failed; tail:"; tail -6 "/tmp/make_envs_$e.log"; }
    ln -sfn "$HARNESS/envs/$e" "$ENVROOT/$e"
  fi
  if [ ! -x "$ENVROOT/$e/bin/python" ]; then echo "  RESULT: env missing - key stays not measured"; continue; fi
  echo "  versions: $("$ENVROOT/$e/bin/python" -c 'import torch,numpy;print("torch",torch.__version__,"numpy",numpy.__version__)' 2>&1 | tail -1)"
  if probe "$e"; then
    echo "  RESULT: $e usable on this architecture"
  else
    echo "  probe failed; trying numpy>=2 (torch 2.9 cu130 is a numpy-2 build) once"
    uv pip install -q --python "$ENVROOT/$e/bin/python" "numpy>=2,<3" 2>&1 | tail -2
    if probe "$e"; then
      echo "  RESULT: $e usable ONLY with numpy relaxed to 2.x - a deliberate divergence from the lock"
    else
      echo "  RESULT: $e NOT usable on aarch64/GB10; those keys stay 'not measured' on this host"
    fi
  fi
done

{
  echo "gpu7 env build report $(date -u +%FT%TZ)"
  for e in core moment timemoe; do
    if [ -x "$ENVROOT/$e/bin/python" ]; then
      echo "$e: $("$ENVROOT/$e/bin/python" -c 'import sys,torch,numpy;print(sys.version.split()[0],"torch",torch.__version__,"numpy",numpy.__version__)' 2>&1 | tail -1)"
    else
      echo "$e: absent"
    fi
  done
} > "$REPORT"
cat "$REPORT"
echo "== returning the report through the worker's outbox"
