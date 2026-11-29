"""The cross-stack table must see rows, and only cross-*machine* rows.

A lane file writes one record per model with its rows nested inside. A table script that iterates
lines instead of flattening `rows` sees zero comparisons and prints a verdict that reads like perfect
agreement. These tests pin the flattening and the machine rule.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("cm_table", REPO / "probes" / "crossmachine_table.py")


def _load():
    mod = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(mod)
    return mod


def _rec(machine, sha, mase, series="s1", model_key="chronos-bolt-small", horizon=21):
    row = {"model_key": model_key, "series": series, "horizon": horizon, "span": "all",
           "mase": mase, "rmse": 1.0, "data_kind": "arena_dir", "data_hash": "abc123",
           "max_windows": 32, "seed": 0, "ctx": 256, "machine": machine, "code_sha": sha}
    return {"model": model_key, "machine": machine, "code_sha": sha, "seed": 0, "max_windows": 32,
            "rows": [row]}


def _lane(tmp_path, name, *recs):
    p = tmp_path / name
    p.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    return p


def test_nested_rows_are_counted_and_same_machine_pairs_are_not(tmp_path, capsys):
    mod = _load()
    a = _lane(tmp_path, "a.jsonl", _rec("trux", "aaa", 2.0))
    b = _lane(tmp_path, "b.jsonl", _rec("trux", "bbb", 2.4))     # same machine: not cross-stack
    c = _lane(tmp_path, "c.jsonl", _rec("gpu7", "ccc", 2.0))     # different stack, identical metric
    mod.main([str(a), str(b), str(c)])
    out = capsys.readouterr().out
    assert "chronos-bolt-small" in out, out
    # two lane files ran on trux and one on gpu7: two cross-stack pairs, not three - the
    # trux-vs-trux pair is a re-run on the same machine and must not be counted as replication
    assert "comparisons: 2" in out, f"expected two cross-stack pairs (not the same-machine pair):\n{out}"
    assert "outside 2%: 1" in out, f"the 2.0/2.4 pair is the only real gap:\n{out}"


def test_a_different_window_budget_is_not_counted_as_a_stack_gap(tmp_path, capsys):
    mod = _load()
    a = _lane(tmp_path, "a.jsonl", _rec("trux", "aaa", 2.0))
    d = _rec("gpu7", "ddd", 2.9)
    d["max_windows"] = 8                      # different protocol: the gap measures the protocol
    b = _lane(tmp_path, "b.jsonl", {"model": "chronos-bolt-small", "machine": "gpu7", "code_sha": "ddd",
                                    "seed": 0, "max_windows": 8, "rows": [d]})
    mod.main([str(a), str(b)])
    out = capsys.readouterr().out
    assert "comparisons: 0" in out, f"a window-budget difference must not be counted as a stack gap:\n{out}"
