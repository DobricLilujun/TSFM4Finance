#!/usr/bin/env bash
# Run this ON THE SPARK (gpu7). It is the only side that can dial trux, so the worker
# pulls its command from trux and pushes results back. Nothing listens on the Spark *from trux*.
#
# That last sentence is a statement about the route, not about the machine, and confusing the two
# cost two days. On 2026-11-29 `ssh -i ~/.ssh/spark yiqun@10.6.32.15` from the control laptop went
# straight through, and the "deaf worker, needs a human at the box" diagnosis fell apart on the
# first command: the worker had run both jobs, the lane was sitting in its outbox, and only the
# push home was missing. Probe the door before designing around its absence.
#
# Stopping the worker: kill the process group, not the pid. `kill $(cat worker.pid)` orphans the
# running job - it keeps writing into the outbox, its result is never pushed, the heartbeat goes
# stale, and the control side sees a dead worker that also seems deaf.
#
#   BRIDGE_SSH='ssh -i ~/.ssh/id_ed25519_bridge' BRIDGE_USER=you \
#   BRIDGE_HOST=control.example.edu BRIDGE_DIR=/scratch/you/spark_bridge \
#   nohup ./spark_worker.sh > ~/spark_worker.log 2>&1 &
#
#   stop it with:  kill -- -"$(ps -o pgid= -p "$(cat ~/spark_bridge/worker.pid)" | tr -d ' ')"
#
# One job at a time, sequence-numbered, with a heartbeat that carries this machine's
# environment — cross-machine rows are only meaningful with that context attached.
# Machine-specific endpoints (host, user, path, key) come from an untracked sibling
# file so this public tree carries no lab hostnames or internal IPs; the example
# next to it lists the variables. Fail fast if the file is missing.
_BRIDGE_DIR="$(cd "$(dirname "$0")" && pwd)"
[ -f "$_BRIDGE_DIR/bridge.env" ] && . "$_BRIDGE_DIR/bridge.env"

# A worker started from the wrong copy - e.g. an old ~/spark_worker.sh, where no bridge.env sits
# beside it - used to die on `${BRIDGE_SSH:?...}`, which explains the missing variable but not how to
# start correctly. Say what to run, from where, and that the repo copy is the one to use.
# TRANSPORT=local needs no endpoint at all (single-machine control-plane tests), so the guard asks
# for bridge settings only in the mode that dials out.
if [ "${TRANSPORT:-remote}" != local ] && { [ -z "${BRIDGE_SSH:-}" ] || [ -z "${BRIDGE_DIR:-}" ]; }; then
  cat >&2 <<MSG
FATAL: bridge settings are not visible to this copy of the worker.
  this script: $0
  config it looked for: $_BRIDGE_DIR/bridge.env
  start it from the repo copy, in its own directory (so bridge.env is found):
      cd $_BRIDGE_DIR && nohup ./spark_worker.sh > "\$HOME/spark_worker.log" 2>&1 &
  or export BRIDGE_SSH / BRIDGE_USER / BRIDGE_HOST / BRIDGE_DIR before running it.
MSG
  exit 2
fi

set -u
TRANSPORT=${TRANSPORT:-remote}
# The endpoint is required in the mode that dials out, and irrelevant in TRANSPORT=local (a
# single-machine control-plane test). Requiring it always made the local mode unrunnable, and the
# failure looked like a missing config rather than a mode that needs none.
if [ "$TRANSPORT" != local ]; then
  BRIDGE_SSH=${BRIDGE_SSH:?BRIDGE_SSH unset - copy bridge.env.example to bridge.env}
  BRIDGE_USER=${BRIDGE_USER:?BRIDGE_USER unset - copy bridge.env.example to bridge.env}
  BRIDGE_HOST=${BRIDGE_HOST:?BRIDGE_HOST unset - copy bridge.env.example to bridge.env}
  BRIDGE_DIR=${BRIDGE_DIR:?BRIDGE_DIR unset - copy bridge.env.example to bridge.env}
else
  BRIDGE_DIR=${BRIDGE_DIR:?BRIDGE_DIR unset - local transport still needs a work directory}
fi
POLL=${POLL:-60}
LOCAL=${LOCAL:-$HOME/spark_bridge}
# TRANSPORT=local exists for testing the control plane on one machine; the real worker
# uses ssh/rsync and is the only side that can dial trux. Both the transport AND the
# path prefix have to switch — leaving `user@host:` on a local rsync silently does
# nothing, which is how a worker looks alive while never transferring a byte.
RS() { if [ "${TRANSPORT:-remote}" = local ]; then rsync -a "$@"; else rsync -e "$BRIDGE_SSH" -a "$@"; fi; }
# Pulls are the dangerous direction: `rsync -a` takes the SOURCE version whenever mtime/size differ, so
# the poll that fetches new work can roll back a file this machine produced moments earlier - an older
# control-side log beating a newer local one, and the next push shipping the stale copy to the machine
# that asked for the result. Pulls use --update: a pull never replaces something newer at home. Pushes
# keep their semantics, because this worker is the only writer of its own output.
PULL() { if [ "${TRANSPORT:-remote}" = local ]; then rsync -a --update "$@"; else rsync -e "$BRIDGE_SSH" -a --update "$@"; fi; }
RDEST() { if [ "${TRANSPORT:-remote}" = local ]; then printf '%s' "$BRIDGE_DIR/$1";
          else printf '%s' "$BRIDGE_USER@$BRIDGE_HOST:$BRIDGE_DIR/$1"; fi; }
mkdir -p "$LOCAL/inbox" "$LOCAL/outbox/results"
# Exactly one poller per bridge directory. Two workers both see the same inbox, and the
# "have I already run this job?" check is a file that appears only after a run starts, so
# overlapping polls can run one job twice on one GPU. Restarting a worker without killing
# the old one is the normal way this happens.
LOCK="$LOCAL/worker.pid"
if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK" 2>/dev/null)" 2>/dev/null; then
  old=$(cat "$LOCK"); [ "$old" != "$$" ] && {
    echo "another worker (pid $old) is already polling $LOCAL; kill it first" >&2; exit 1; }
fi
echo $$ > "$LOCK"
py_candidate() {
  # The worker's shell rarely has the venv active: PY is set inside job scripts, not in
  # the poller's environment, and a standalone clone keeps its envs under ./envs. Try the
  # interpreters that plausibly hold torch, in order, and use the first that imports.
  for c in "${PY:-}" "$HOME/envs/tsfm-trl/core/bin/python" "$HOME/projects/TSFM4Finance/.venv/bin/python" \
           "${REPO:-.}/envs/core/bin/python" python3; do
    [ -n "$c" ] && command -v "$c" >/dev/null 2>&1 && "$c" -c 'import torch' >/dev/null 2>&1 \
      && { echo "$c"; return; }
  done
}
torch_free() {
  local c; c=$(py_candidate)
  [ -z "$c" ] && return
  "$c" -c 'import torch;print(",".join(str(torch.cuda.mem_get_info(i)[0]>>20) for i in range(torch.cuda.device_count())))' 2>/dev/null | tr '\n' ','
}
beat() {                                   # machine facts = provenance, not decoration
  { echo "host=$(hostname)"; echo "arch=$(uname -m)"; echo "when=$(date -u +%FT%TZ)"
    # REPO differs per machine (standalone clone vs vendored trl/ inside TSFM4Finance);
    # an unresolved path used to leave code_sha blank, which is worse than absent because
    # it looks like a clean tree at an unknown commit.
    r="${REPO:-}"
    [ -d "$r/.git" ] || r="$(for c in "$HOME/TSFM4Finance-trl" "$HOME/tsfm-trl" "$HOME/projects/TSFM4Finance-trl"; do
        [ -d "$c/.git" ] && { echo "$c"; break; }; done)"
    [ -n "$r" ] && [ -d "$r/.git" ] &&
      echo "code_sha=$(git -C "$r" rev-parse --short HEAD) branch=$(git -C "$r" rev-parse --abbrev-ref HEAD) dirty=$(git -C "$r" status --porcelain | wc -l)"
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr '\n' ',')
    case "${free//[[:space:]]/}" in
      *[N/]*|"")
        # GB10/DGX Spark reports [N/A] for memory under unified memory; torch still sees
        # the device, so schedule from torch rather than treating the card as absent.
        free=$(torch_free)
        echo "gpu_free=${free} gpu_free_source=torch"
        ;;
      *) echo "gpu_free=${free} gpu_free_source=nvidia-smi" ;;
    esac
    # the queue's own state, not just the process's: a heartbeat that only says "I am alive"
  # cannot distinguish an idle worker from one that stopped receiving work
  pend=$(ls -1 "$LOCAL/inbox"/*.sh 2>/dev/null | grep -vc '\.done\.sh$' || true)
  unread=0
  for cand in $(ls -1 "$LOCAL/inbox"/*.sh 2>/dev/null | grep -v '\.done\.sh$'); do
    [ -f "$LOCAL/outbox/$(basename "$cand").log" ] || unread=$((unread+1))
  done
  oldest=$(date +%s)
  for cand in $(ls -1 "$LOCAL/inbox"/*.sh 2>/dev/null | grep -v '\.done\.sh$'); do
    m=$(stat -c %Y "$cand" 2>/dev/null || echo "$oldest"); [ "$m" -lt "$oldest" ] && oldest=$m
  done
  echo "queue: inbox_pull_rc=$INBOX_PULL_RC unread=$unread pending=$pend "
  # A pull that cannot land locally looks identical to a pull that found nothing. The two
  # common causes (bridge transport down, local disk/quota full) are both visible here and
  # neither is visible in a heartbeat that only reports the process and the GPU.
  touch "$LOCAL/.wtest" 2>/dev/null && { echo "local: write_ok=1"; rm -f "$LOCAL/.wtest"; } \
    || echo "local: write_ok=0  # the inbox cannot be written here: no job can ever arrive"
  echo "local: free_mib=$(df -m "$LOCAL" 2>/dev/null | awk 'NR==2{print $4}')"
  echo "queue: oldest_pending_age=$(( unread > 0 ? $(date +%s) - oldest : 0 ))s last_job=$LAST_JOB"
  # A job blocks the loop, so without this line a three-hour sweep looks exactly like a dead
  # worker from the control side - which is how gpu7 was misdiagnosed on 2026-11-29: its heartbeat
  # was 3 h stale while job_031 was 20 minutes from finishing and its lane was already on disk.
  if [ -n "${RUNNING_JOB:-}" ]; then
    echo "job: running=$RUNNING_JOB pid=${JOB_PID:-?} age=$(( $(date +%s) - ${JOB_START:-$(date +%s)} ))s"
  fi
  TPY=$(py_candidate)
    echo "torch_py=${TPY:-none}"
    [ -n "$TPY" ] && "$TPY" -c 'import torch;print("torch",torch.__version__,"cuda",torch.cuda.is_available())' 2>/dev/null
  } > "$LOCAL/outbox/heartbeat" 2>/dev/null
  RS "$LOCAL/outbox/heartbeat" "$(RDEST outbox)/" 2>/dev/null
  # Results are the part that must not be stranded. gpu7 ran job_033 for three hours, wrote its lane,
  # and the end-of-job push died in a DNS outage on that box; after that the loop kept beating (the
  # heartbeat push alone succeeded) while the lane sat at the Spark for two more days. A heartbeat that
  # proves the transport works but does not use it for the payload is the failure: so a successful beat
  # also re-pushes the outbox while anything in it is unshipped.
  if [ "${OUTBOX_DIRTY:-0}" = 1 ]; then
    RS "$LOCAL/outbox/" "$(RDEST outbox)/" 2>/dev/null
    [ $? -eq 0 ] && OUTBOX_DIRTY=0
  fi
}
# the worker keeps its own code in git, so the operator's fix can be shipped from the control
# machine: pull here, and a restart (or the next job, which pulls too) lands the change
REPO_HINT=${REPO_HINT:-}
for c in "$HOME/TSFM4Finance-trl/trl" "$HOME/TSFM4Finance-trl" "$HOME/tsfm-trl"; do
  [ -f "$c/scripts/sweep_evaluate.py" ] && { REPO_HINT=$c; break; }
done
if [ -n "$REPO_HINT" ]; then
  timeout 200 git -C "$REPO_HINT" pull -q --ff-only origin trl-integration 2>/dev/null \
    && echo "repo advanced: $(git -C "$REPO_HINT" rev-parse --short HEAD)" \
    || echo "WARN: repo not advanced at start (offline or diverged)"
fi
if [ "$TRANSPORT" = local ]; then
  echo "worker up: transport=local dir=$BRIDGE_DIR poll=${POLL}s"
else
  echo "worker up: $BRIDGE_USER@$BRIDGE_HOST:$BRIDGE_DIR poll=${POLL}s"
fi
INBOX_PULL_RC=0
INBOX_PULL_FAIL_S=0
INBOX_PULL_FAILS=0
LAST_JOB="(none yet)"
OUTBOX_DIRTY=1            # anything left by a previous worker gets shipped on this one's first beat

# leftovers from a worker that was stopped mid-job: push first, then poll. A killed worker never
# reaches the end-of-job push, and the results are the part that matters. (After the state
# variables exist: beat() reads them, and `set -u` does not forgive an early call - which is how
# this first shipped as a worker that died on its own first line.)
RS "$LOCAL/outbox/" "$(RDEST outbox)/" 2>/dev/null
beat
PULL_OK_RUN=0
while :; do
  # A swallowed rsync error here is the difference between "worker idle" and "worker deaf":
  # the heartbeat keeps updating while the inbox stops arriving, and every job on the control
  # machine silently waits forever. Keep the status where the operator can see it.
  PULL "$(RDEST inbox)/" "$LOCAL/inbox/" 2>"$LOCAL/inbox_pull.err"
  INBOX_PULL_RC=$?
  if [ "$INBOX_PULL_RC" -ne 0 ]; then
    [ "$INBOX_PULL_FAIL_S" -eq 0 ] && INBOX_PULL_FAIL_S=$(date +%s)
    echo "WARN: inbox pull failed (rc=$INBOX_PULL_RC): $(tail -2 "$LOCAL/inbox_pull.err" | tr "\n" " ")"
  else
    INBOX_PULL_FAIL_S=0
  fi
  # learn which jobs already have a log: trux keeps the job file in inbox until it
  # reaps it, and rsync will hand it back to us on every poll. Without this check the
  # same job runs forever.
  PULL "$(RDEST outbox)/" "$LOCAL/outbox/" 2>/dev/null
  job=""
  for cand in $(ls -1 "$LOCAL/inbox"/*.sh 2>/dev/null | grep -v '\.done\.sh$' | sort); do
    if [ ! -f "$LOCAL/outbox/$(basename "$cand").log" ]; then job=$cand; break; fi
  done
  if [ -n "$job" ]; then
    name=$(basename "$job"); stamp=$(date -u +%FT%TZ)
    echo "running $name at $stamp"
    # ship whatever the last cycle left in the outbox *before* a long job starts: when a worker is
    # stopped mid-job, the orphaned job still writes its result locally, and the next worker must
    # carry it home instead of sitting on it (that is how gpu7's pass-7b lane survived)
    RS "$LOCAL/outbox/" "$(RDEST outbox)/" 2>/dev/null
    RUNNING_JOB=$name; JOB_START=$(date +%s); JOB_PID=""
    # the log goes next to the job name so trux can tell a failure from an idle worker. Start the job
    # BEFORE the ticker: a subshell captures its environment at fork time, so a ticker forked first
    # beats forever with `pid=?` and the one number an operator would act on is missing.
    bash "$job" > "$LOCAL/outbox/$name.log" 2>&1 & jobpid=$!; JOB_PID=$jobpid
    ( while :; do sleep "${POLL:-60}"; beat; done ) & ticker=$!
    wait "$jobpid"; rc=$?
    OUTBOX_DIRTY=1        # this job produced a log, and probably a lane: it must reach trux
    kill "$ticker" 2>/dev/null
    RUNNING_JOB=""; JOB_PID=""
    mv "$job" "${job%.sh}.done.sh"
    RS "$LOCAL/outbox/" "$(RDEST outbox)/" 2>/dev/null
    RS "$LOCAL/inbox/" "$(RDEST inbox)/" 2>/dev/null
    LAST_JOB="$name rc=$rc at $stamp"
    echo "$LAST_JOB"
  fi
  beat
  # back off after a failed transfer: the loop must survive a deaf bridge, but retrying ssh
  # once a minute forever is how a dead bridge turns into a load problem on both sides
  if [ "$INBOX_PULL_RC" -ne 0 ]; then
    back=$(( POLL * (1 + INBOX_PULL_FAILS) )); [ "$back" -gt 900 ] && back=900
    INBOX_PULL_FAILS=$(( INBOX_PULL_FAILS + 1 ))
    sleep "$back"
  else
    INBOX_PULL_FAILS=0
    sleep "$POLL"
  fi
done
