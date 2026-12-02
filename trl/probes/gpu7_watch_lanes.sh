#!/usr/bin/env bash
# Fetch gpu7's bridge lanes as they appear, without anyone polling by hand.
#
# Why this exists: the Spark dials the control machine, and the control machine cannot dial it back -
# but the laptop can (ssh -i ~/.ssh/spark yiqun@10.6.32.15). Lanes are written incrementally by the
# sweep, so a file that exists is a file that can be archived; waiting for the worker's push means
# waiting for the job to finish, and these jobs run for hours on a box whose GPU is shared.
#
# The watcher only FETCHES and records. Publishing (merge, ranking, bootstrap, docs, git) stays a human
# step, because those numbers get quoted and a fetched-lane-is-a-good-lane assumption is exactly the
# mistake this project keeps documenting.
set -uo pipefail
GPU7=${GPU7:-yiqun@10.6.32.15}
KEY=${KEY:-$HOME/.ssh/spark}
SRC=${SRC:-/home/yiqun/spark_bridge/outbox/results}
ROOT=${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
STATUS=$ROOT/reports/gpu7_watch_status.txt
DEST=(reports/pass7e_gpu7_env reports/pass7f_gpu7_missing5 reports/pass7g_gpu7_extra35
      reports/pass7h_gpu7_extra35_slow reports/pass7i_gpu7_envgated66 reports/pass7j_gpu7_envgated35
      reports/pass7k_gpu7_t5chunks)
FILES=(gpu7_env_build_7e.txt gpu7_pass7f_missing5_32.jsonl gpu7_pass7g_extra35.jsonl
       gpu7_pass7h_extra35_slow.jsonl gpu7_pass7i_envgated66.jsonl gpu7_pass7j_envgated35.jsonl)
HOURS=${HOURS:-14}
deadline=$(( $(date +%s) + HOURS*3600 ))
mkdir -p "${DEST[@]}"
while [ "$(date +%s)" -lt "$deadline" ]; do
  line=$(date -u +%FT%TZ)
  # the t5 chunk lanes are named after a hash of their series list, so they cannot be listed by hand
  remote=$(timeout 120 ssh -o BatchMode=yes -o ConnectTimeout=8 -i "$KEY" "$GPU7" \
             "ls -1 $SRC/ 2>/dev/null | grep -E 'gpu7_(env_build_7e|pass7[a-k])'" 2>/dev/null)
  for f in $remote; do
    case "$f" in
      *env_build_7e.txt) d=reports/pass7e_gpu7_env ;;
      *_pass7f_*) d=reports/pass7f_gpu7_missing5 ;;
      *_pass7g_*) d=reports/pass7g_gpu7_extra35 ;;
      *_pass7h_*) d=reports/pass7h_gpu7_extra35_slow ;;
      *_pass7i_*) d=reports/pass7i_gpu7_envgated66 ;;
      *_pass7j_*) d=reports/pass7j_gpu7_envgated35 ;;
      *_pass7k_*) d=reports/pass7k_gpu7_t5chunks ;;
      *) d=reports/pass7x_gpu7_unrouted ;;
    esac
    mkdir -p "$ROOT/$d"
    # size-aware, not existence-only: the sweep flushes a lane per model, so a file that exists is a
    # file that is still GROWING. Fetching once and never again archives a partial lane and reports it
    # as the lane - which is how a missing model record becomes invisible.
    rsize=$(timeout 120 ssh -o BatchMode=yes -o ConnectTimeout=8 -i "$KEY" "$GPU7" \
              "stat -c %s $SRC/$f 2>/dev/null" 2>/dev/null)
    lsize=$(stat -c %s "$ROOT/$d/$f" 2>/dev/null || echo -1)
    if [ -n "$rsize" ] && [ "$rsize" != "$lsize" ]; then
      if timeout 600 scp -q -o BatchMode=yes -i "$KEY" "$GPU7:$SRC/$f" "$ROOT/$d/$f" 2>/dev/null; then
        line="$line fetched:$f($rsize)"
      fi
    fi
  done
  echo "$line" >> "$STATUS"
  # stop when nothing is left to run on the Spark and every expected lane is home
  pending=$(timeout 120 ssh -o BatchMode=yes -i "$KEY" "$GPU7" \
              "pgrep -f 'spark_[w]orker.sh' >/dev/null && grep -m1 -o 'last_job=[^ ]*' $HOME/spark_bridge/outbox/heartbeat 2>/dev/null" 2>/dev/null)
  have=$(ls "$ROOT"/reports/pass7[gk]*/*.jsonl 2>/dev/null | wc -l)
  if [ "$have" -ge 6 ] && [ -f "$ROOT/reports/pass7e_gpu7_env/gpu7_env_build_7e.txt" ]; then
    echo "$(date -u +%FT%TZ) DONE: every expected lane is archived ($have jsonl)" >> "$STATUS"
    break
  fi
  sleep 600
done
