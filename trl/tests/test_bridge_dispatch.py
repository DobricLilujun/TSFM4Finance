"""The bridge dispatcher must never hand the worker a job number that already has a log.

Why this is worth a test: the Spark/GPU7 worker's job-selection rule is "first inbox/*.sh
with no outbox/<name>.log". A reused number therefore does not fail - the job sits in the
inbox forever while a healthy worker reports a fresh heartbeat. The old numbering counted
*.done.sh files, which misses jobs still in the inbox and jobs whose file was already
reaped, and it produced exactly that silent stall."""
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

HERE = Path(__file__).resolve().parent.parent
SCRIPT = HERE / "probes" / "trux" / "bridge" / "trux_dispatch.sh"


def _bridge(tmp_path):
    b = tmp_path / "bridge"
    for d in ("inbox", "inbox_done", "outbox"):
        (b / d).mkdir(parents=True)
    return b


def _dispatch(b, tmp_path):
    job = tmp_path / "job.sh"
    import datetime as _dt
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    job.write_text("#!/usr/bin/env bash\n"
                   f"# GENERATED {stamp} by gpu7_generate.sh from fixture.sh\n"
                   "echo hi\n")
    r = subprocess.run(["bash", str(SCRIPT), str(job)],
                       env={"BRIDGE": str(b), "PATH": "/usr/bin:/bin"},
                       capture_output=True, text=True, timeout=30)
    return r


def test_the_number_continues_past_finished_and_in_flight_jobs(tmp_path):
    b = _bridge(tmp_path)
    (b / "inbox_done" / "job_001.sh.done.sh").write_text("# done\n")
    (b / "outbox" / "job_001.sh.log").write_text("ran\n")
    (b / "inbox" / "job_002.sh").write_text("# still queued\n")
    r = _dispatch(b, tmp_path)
    assert r.returncode == 0, r.stderr
    assert "queued job_003.sh" in r.stdout, r.stdout
    assert (b / "inbox" / "job_003.sh").is_file()


def test_a_reaped_job_still_blocks_its_number(tmp_path):
    """Log exists, job file already reaped elsewhere: counting done files would say 1, and
    the worker would ignore the new job_001 forever."""
    b = _bridge(tmp_path)
    (b / "outbox" / "job_001.sh.log").write_text("ran\n")
    r = _dispatch(b, tmp_path)
    assert r.returncode == 0, r.stderr
    assert "queued job_002.sh" in r.stdout, r.stdout


def test_an_empty_bridge_starts_at_one(tmp_path):
    b = _bridge(tmp_path)
    r = _dispatch(b, tmp_path)
    assert r.returncode == 0, r.stderr
    assert "queued job_001.sh" in r.stdout, r.stdout


def test_a_flag_before_the_job_path_is_not_mistaken_for_the_job(tmp_path):
    """`trux_dispatch.sh --hold job.sh` used to read `--hold` as the job path, then fail the
    GENERATED-stamp check on it: the error named a flag, and the real job was never queued."""
    dispatch = REPO / "probes" / "trux" / "bridge" / "trux_dispatch.sh"
    bridge = tmp_path / "spark_bridge"
    for d in ("inbox", "inbox_done", "outbox"):
        (bridge / d).mkdir(parents=True)
    import datetime
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    job = tmp_path / "job.sh"
    job.write_text(f"#!/usr/bin/env bash\n# GENERATED {stamp} by gpu7_generate.sh from t.sh\necho hi\n")
    env = {**__import__("os").environ, "BRIDGE": str(bridge)}
    p = subprocess.run(["bash", str(dispatch), "--hold", str(job)],
                       capture_output=True, text=True, timeout=30, env=env)
    assert p.returncode == 0, p.stderr[-300:]
    assert list((bridge / "hold").glob("*.sh"))
    bad = subprocess.run(["bash", str(dispatch), "--nope", str(job)],
                         capture_output=True, text=True, timeout=30, env=env)
    assert bad.returncode == 2 and "unknown flag" in bad.stderr


def test_the_worker_heartbeat_reports_the_queue_not_just_the_process():
    """A heartbeat that only says "alive" cannot tell an idle worker from a deaf one.

    Observed on the Spark bridge: the worker kept writing fresh heartbeats for 20 hours while its
    inbox pull failed silently (`rsync ... 2>/dev/null`), so a dispatched job sat unread and every
    consumer on the control machine waited forever for a lane that would never arrive. The heartbeat
    now carries the queue's own state - unread count, age of the oldest pending job, the pull's exit
    code - because those are the numbers that distinguish "nothing to do" from "cannot hear you".
    """
    src = (HERE / "probes" / "trux" / "bridge" / "spark_worker.sh").read_text()
    assert "inbox_pull_rc=" in src, "the heartbeat must record the inbox pull's exit code"
    assert "unread=" in src, "the heartbeat must count jobs it has not run"
    assert "oldest_pending_age=" in src, "a stuck queue must be measurable, not inferable"
    # the failure path must not be swallowed
    assert '2>"$LOCAL/inbox_pull.err"' in src, "the inbox pull's stderr must be kept, not dropped"


def test_a_bridge_job_hands_its_result_to_the_worker_instead_of_dialling_out_alone():
    """The job files run on the Spark, but they were written on trux, and the return leg of
    gpu7_070 inlined the *trux-side* identity and hostname: `Identity file
    /raid/yewei/.ssh/id_ed25519_gm_transfer not accessible`, then a DNS failure for
    trux-tsubame.uni.lux. The lane survived only because it happened to be written inside
    outbox/results, and the worker - which has a working endpoint because it was started with one -
    ships that whole directory.

    Rule: a job stages its output where the worker can see it. A direct push is allowed only with
    the endpoint the process was actually given (`${BRIDGE_SSH}`), never a path baked in at
    generation time. job_015 died this same way; gpu7_040/050 had learned the lesson; 070 regressed
    it and cost a day.
    """
    import re
    bridge = HERE / "probes" / "trux" / "bridge"
    jobs = sorted(bridge.glob("gpu7_0*.sh"))
    assert jobs, "no gpu7 job files found"
    for j in jobs:
        text = j.read_text()
        # no rsync/ssh line may name a trux-side key path; comments may, since that is how the
        # mistake is remembered
        for line in text.splitlines():
            if line.strip().startswith("#"):
                continue
            if "/raid/yewei/.ssh" in line:
                raise AssertionError(f"{j.name}: endpoint baked into a code line: {line.strip()}")
        if "OUT=" in text and "results" in text:
            assert "spark_bridge/outbox/results" in text, f"{j.name}: no local staging for the worker"
            push = re.findall(r"rsync -e \"\$?([A-Z_]+)\"[^\n]*outbox/results", text)
            for var in push:
                assert var == "BRIDGE_SSH", f"{j.name}: return push uses {var}, not the live endpoint"
