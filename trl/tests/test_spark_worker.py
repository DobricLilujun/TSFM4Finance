"""The Spark worker must survive a deaf bridge and say so.

Observed on the real bridge: the worker's heartbeat kept updating while its inbox pull failed, so a
dispatched job sat unread for hours and every consumer on the control machine waited for a lane that
could never arrive. A liveness signal that cannot distinguish "no work" from "cannot hear you" is a
monitoring lie. These tests run the worker against a transport that always fails and require it to
stay up and report the queue's state.
"""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORKER = REPO / "probes" / "trux" / "bridge" / "spark_worker.sh"


def _isolated_worker(dst: Path) -> Path:
    """Run the worker away from its untracked sibling config.

    spark_worker.sh sources `bridge.env` from its own directory, and that file (real hostnames, real
    paths) overrides the environment a test passes in - the same "config beside the script outranked
    the operator's variable" trap the dispatch scripts now guard against. Copying the script to the
    fixture directory makes the test hermetic without changing production behaviour.
    """
    dst.mkdir(parents=True, exist_ok=True)
    w = dst / "spark_worker.sh"
    w.write_text(WORKER.read_text())
    w.chmod(0o755)
    return w


def test_a_failing_pull_does_not_stop_the_worker_and_is_reported(tmp_path):
    bridge = tmp_path / "bridge"
    local = tmp_path / "local"
    for d in ("inbox", "outbox", "results"):
        (bridge / d).mkdir(parents=True)
    (bridge / "inbox" / "job_001.sh").write_text("#!/bin/bash\necho hi\n")

    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "BRIDGE_SSH": "/bin/false",          # every rsync over this transport fails
        "BRIDGE_USER": "nobody",
        "BRIDGE_HOST": "control.invalid",
        "BRIDGE_DIR": str(bridge),
        "LOCAL": str(local),
        "POLL": "1",
        "TRANSPORT": "remote",
        "REPO_HINT": str(tmp_path / "no-such-repo"),
    }
    # the worker is an infinite poll loop on purpose: start it, let it poll twice, stop it
    proc = subprocess.Popen(["bash", str(WORKER)], env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    hb = local / "outbox" / "heartbeat"
    deadline = time.time() + 15
    while time.time() < deadline and not hb.exists():
        time.sleep(0.5)
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


    assert hb.exists(), f"the worker never heartbeated: {proc.stderr.read()} {proc.stdout.read()}"
    txt = hb.read_text()
    # the failure must be *visible*: this is the whole point. A heartbeat that only reports the
    # process and the GPU looked healthy for 20 hours while no job could ever arrive.
    assert "inbox_pull_rc=" in txt and "inbox_pull_rc=0" not in txt, txt
    assert "write_ok=1" in txt, txt
    assert "free_mib=" in txt, txt
    assert "last_job=" in txt, txt


def test_the_worker_backs_off_after_a_failed_transfer():
    src = WORKER.read_text()
    assert "INBOX_PULL_FAILS" in src, "the retry counter must exist"
    assert "back=900" in src, "backoff must be capped"


def test_a_pending_job_is_picked_up_and_logged(tmp_path):
    """The other half of the signal: with a working transport the queue counts must move.

    `unread=0` is only reassuring when the pull worked; the two facts have to be reported together,
    which is exactly what the old heartbeat could not do.
    """
    bridge = tmp_path / "bridge"
    local = tmp_path / "local"
    for d in ("inbox", "outbox", "results"):
        (bridge / d).mkdir(parents=True)
    (bridge / "inbox" / "job_001.sh").write_text("#!/bin/bash\necho ran\n")

    worker = _isolated_worker(tmp_path / "src")
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "BRIDGE_SSH": "/bin/true",
        "BRIDGE_USER": "nobody",
        "BRIDGE_HOST": "control.invalid",
        "BRIDGE_DIR": str(bridge),
        "LOCAL": str(local),
        "POLL": "1",
        "TRANSPORT": "local",           # control-plane test mode: same code, one machine
        "REPO_HINT": str(tmp_path / "no-such-repo"),
    }
    proc = subprocess.Popen(["bash", str(worker)], env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    hb = local / "outbox" / "heartbeat"
    log = local / "outbox" / "job_001.sh.log"
    deadline = time.time() + 25
    # wait for the beat that REPORTS the finished job, not merely for the log to appear: the log is
    # opened when the job starts, and the worker now beats during the job, so stopping at the log reads
    # a heartbeat that legitimately has no last_job yet
    while time.time() < deadline and "last_job=job_001.sh rc=0" not in (
            hb.read_text() if hb.exists() else ""):
        time.sleep(0.5)
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()

    assert log.exists(), f"the pending job never ran: {hb.read_text() if hb.exists() else 'no heartbeat'}"
    assert "ran" in log.read_text()
    assert (local / "inbox" / "job_001.done.sh").exists(), "a finished job is renamed so it never re-runs"
    txt = hb.read_text()
    assert "inbox_pull_rc=0" in txt, txt
    assert "last_job=job_001.sh rc=0" in txt, txt


def test_a_worker_started_without_its_config_names_the_fix(tmp_path):
    """`${BRIDGE_SSH:?}` explains a missing variable but not the actual mistake.

    The usual mistake is starting an old copy of the script from a directory with no `bridge.env`
    beside it - it exits in a fraction of a second and the control machine sees a dead worker with no
    reason. The worker now prints the path it checked, the path it wants, and the command that works.
    """
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    worker = _isolated_worker(tmp_path / "src2")   # no bridge.env beside this copy
    p = subprocess.run(["bash", str(worker)], env=env, capture_output=True, text=True, timeout=30)
    assert p.returncode == 2, p.stderr
    assert "bridge.env" in p.stderr and "nohup ./spark_worker.sh" in p.stderr, p.stderr


def test_a_long_job_does_not_look_like_a_dead_worker(tmp_path):
    """A job blocks the poll loop, so the heartbeat stopped updating while gpu7 swept for three hours.
    The control side read a 3-hour-old heartbeat, concluded the worker was dead and deaf, and waited
    for a human - while job_031 was already near done and its lane was on the Spark's disk.

    The worker now beats during the job and names what it is running, so `hb_age` means what people
    assume it means: not fresh = not polling.
    """
    bridge = tmp_path / "bridge"
    (bridge / "inbox").mkdir(parents=True)
    (bridge / "inbox" / "job_001.sh").write_text("#!/usr/bin/env bash\nsleep 3\n")
    worker = _isolated_worker(tmp_path / "src")
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "TRANSPORT": "local",
           "BRIDGE_DIR": str(bridge), "LOCAL": str(tmp_path / "local"), "POLL": "1"}
    proc = subprocess.Popen(["bash", str(worker)], env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    hb = tmp_path / "local" / "outbox" / "heartbeat"
    seen_running = False
    try:
        import time as _t
        for _ in range(40):
            _t.sleep(0.5)
            if hb.exists() and "running=job_001.sh" in hb.read_text():
                seen_running = True
                break
    finally:
        proc.terminate()
        proc.wait(timeout=20)
    assert seen_running, "the heartbeat never said which job it was running"


def test_a_result_that_failed_to_ship_is_resent(tmp_path):
    """The lane survived three hours of sweeping and then sat at the Spark for two days: the job's
    push died in a DNS outage, the worker's next beats pushed only the heartbeat (which succeeded), and
    nothing retried the payload. A beat now re-pushes a dirty outbox, so one successful transfer of any
    kind carries the results home."""
    bridge = tmp_path / "bridge"
    local = tmp_path / "local"
    for d in ("inbox", "outbox"):
        (bridge / d).mkdir(parents=True)
    (bridge / "inbox" / "job_001.sh").write_text(
        "#!/usr/bin/env bash\nmkdir -p \"$HOME/spark_bridge/outbox/results\"\n"
        "echo payload > \"$HOME/spark_bridge/outbox/results/lane.jsonl\"\n")
    worker = _isolated_worker(tmp_path / "src3")
    # HOME/spark_bridge IS the worker's outbox root here, so the job's own write lands where the
    # worker can ship it - the same convention the real bridge jobs rely on
    local = tmp_path / "spark_bridge"
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "TRANSPORT": "local",
           "BRIDGE_DIR": str(bridge), "LOCAL": str(local), "POLL": "1"}
    import time as _t
    proc = subprocess.Popen(["bash", str(worker)], env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    landed = bridge / "outbox" / "results" / "lane.jsonl"
    deadline = _t.time() + 25
    try:
        while _t.time() < deadline and not landed.exists():
            _t.sleep(0.5)
    finally:
        proc.terminate(); proc.wait(timeout=20)
    assert landed.exists(), ("the job's result never reached the control outbox",
                             (local / "spark_worker.err").read_text() if False else "")


def test_a_pull_does_not_overwrite_a_newer_result(tmp_path):
    """`rsync -a` takes the source version, so the worker's own poll - trux -> Spark - can roll back a
    file this machine produced moments earlier: an older log on the control side wins over a newer one
    at home, and the next push ships the stale copy to the machine that asked for the result. Pulls now
    use --update; pushes are unchanged, because the worker is the only writer of its own output.

    The concrete shape this protects: a supersede note written on the control machine (a log for a job
    that must not run), and re-dispatched lanes whose local copy is the real one.
    """
    bridge = tmp_path / "bridge"
    local = tmp_path / "local"
    for d in (bridge / "inbox", bridge / "outbox", local / "inbox", local / "outbox"):
        d.mkdir(parents=True)
    # an old log on the control side for a job that is not in the local inbox
    old_log = bridge / "outbox" / "job_009.sh.log"
    old_log.write_text("control side copy, older\n")
    import os as _os
    import time as _t
    past = _t.time() - 7200
    _os.utime(old_log, (past, past))
    # the same job's log exists locally and is NEWER: a plain `rsync -a` pull would take the old one
    new_log = local / "outbox" / "job_009.sh.log"
    new_log.write_text("this machine ran it, newer result\n")

    worker = _isolated_worker(tmp_path / "src4")
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "TRANSPORT": "local",
           "BRIDGE_DIR": str(bridge), "LOCAL": str(local), "POLL": "1"}
    proc = subprocess.Popen(["bash", str(worker)], env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    try:
        _t.sleep(4)
    finally:
        proc.terminate(); proc.wait(timeout=20)
    assert "this machine ran it" in new_log.read_text(), (
        "the control-side copy overwrote the newer local result: " + new_log.read_text())


def test_pull_lines_are_the_update_only_kind():
    """Static companion to the transport rule: the two fetch directions (inbox, outbox) must go through
    `PULL`, which adds --update, and no fetch may call plain `RS` with a control-side source. A push in
    the same shape is fine - the worker owns its own results - but a pull clobbering newer local work is
    how a re-run's lane would be replaced by the copy the control machine already had."""
    import re
    text = WORKER.read_text()
    pulls = [ln.strip() for ln in text.splitlines()
             if re.search(r'^\s*RS "\$\(RDEST ', ln)]
    assert pulls == [], f"control-side sources fetched with plain RS: {pulls}"
    fetched = [ln for ln in text.splitlines() if 'PULL "$(RDEST' in ln]
    assert len(fetched) == 2, fetched
    body = next(ln for ln in text.splitlines() if ln.startswith("PULL()"))
    assert body.count("--update") == 2, body        # both transports, local and ssh
