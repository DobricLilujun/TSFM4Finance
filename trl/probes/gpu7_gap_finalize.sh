#!/usr/bin/env bash
# Integrate the gpu7 gap lanes (pass 7e-7h) into the published table, end to end.
#
# What it does, and why in one place: the campaign's last gaps are all on one machine and arrive as
# separate bridge lanes - the env-build report (does aarch64/GB10 run moment and timemoe at all, and
# with which numpy), the five keys gpu7 had never scored at 32 windows, and the 35 arenas that only
# watson and trux had ever scored at 32 windows. Fetching them, appending the ones that exist, re-merging,
# re-ranking, re-bootstrapping and re-running the cross-machine table is six steps that were previously
# done by hand, which is where a stale page or a forgotten lane comes from.
#
# Every lane is fetched before anything is computed: a missing lane is reported, never silently absent.
set -uo pipefail
cd "$(dirname "$0")/.."
TRUX=${TRUX:-yewei@trux-tsubame.uni.lux}
RES=$HOME/spark_bridge/outbox/results
RECIPE=probes/pass7c_merge_files.txt
mkdir -p reports/pass7e_gpu7_env reports/pass7f_gpu7_missing5 reports/pass7g_gpu7_extra35 reports/pass7h_gpu7_extra35_slow

fetched=()
for pair in "gpu7_env_build_7e.txt:reports/pass7e_gpu7_env" \
            "gpu7_pass7f_missing5_32.jsonl:reports/pass7f_gpu7_missing5" \
            "gpu7_pass7g_extra35.jsonl:reports/pass7g_gpu7_extra35" \
            "gpu7_pass7h_extra35_slow.jsonl:reports/pass7h_gpu7_extra35_slow"; do
  f=${pair%%:*}; d=${pair##*:}
  if timeout 900 scp -q -o BatchMode=yes "$TRUX:$RES/$f" "$d/$f" 2>/dev/null; then
    fetched+=("$d/$f"); echo "fetched $d/$f ($(wc -l < "$d/$f") lines)"
  else
    echo "NOT YET: $f"
  fi
done

lanes=$(grep -v '^#' "$RECIPE" | grep -v '^[[:space:]]*$' | tr '\n' ',' | sed 's/,$//')
for add in reports/pass7f_gpu7_missing5/gpu7_pass7f_missing5_32.jsonl \
           reports/pass7g_gpu7_extra35/gpu7_pass7g_extra35.jsonl \
           reports/pass7h_gpu7_extra35_slow/gpu7_pass7h_extra35_slow.jsonl; do
  [ -f "$add" ] && lanes="$lanes,$add"
done
echo "== merge inputs: $(echo "$lanes" | tr ',' '\n' | wc -l) lane files"
${PY:-python3} scripts/sweep_evaluate.py --report "$lanes" --summary-only --md EFFECTIVENESS.md
${PY:-python3} probes/crossmachine_table.py $(echo "$lanes" | tr ',' ' ') | tee reports/pass7c_merged/crossmachine_32w_four_hosts.md
echo
echo "reading the env report decides what the table may claim:"
[ -f reports/pass7e_gpu7_env/gpu7_env_build_7e.txt ] && cat reports/pass7e_gpu7_env/gpu7_env_build_7e.txt
