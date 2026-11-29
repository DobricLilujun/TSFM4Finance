#!/usr/bin/env python3
"""Per-family cross-machine table for a set of lanes: median/max relative MASE gap, share of cells
inside tolerance, and the machine pairs involved.

`cross_machine_check.py` answers "is anything wrong?" and prints offenders. This answers "how big is
the stack effect for each family?", which is what the docs table needs. It refuses cells whose
protocol core differs (data path, window budget, seed), because those gaps measure the protocol.
"""
from __future__ import annotations
import json, sys, statistics
from collections import defaultdict
from pathlib import Path

METRICS = ("mase", "rmse")


def rows_of(paths):
    out = []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if "rows" not in rec:               # meta line, or an already-flat row
                if "model_key" in rec:
                    out.append(rec)
                continue
            carry = {k: rec.get(k) for k in ("machine", "code_sha", "torch", "seed", "max_windows",
                                             "data_kinds") if rec.get(k) is not None}
            for row in rec.get("rows") or []:
                for k, v in carry.items():
                    if row.get(k) is None:
                        row[k] = v
                row.setdefault("model_key", rec.get("model") or rec.get("model_key"))
                out.append(row)
    return out


def main(paths, tol=0.02):
    rows = rows_of(paths)
    core = lambda r: (r.get("data_kind"), r.get("data_hash"), r.get("max_windows") or r.get("n_windows"), r.get("seed"), r.get("ctx"))
    by_cell = defaultdict(list)
    for r in rows:
        if r.get("mase") is None:
            continue
        by_cell[(r["model_key"], r["series"], r.get("span", "all"), r["horizon"])].append(r)
    stat = defaultdict(lambda: {"n": 0, "gaps": [], "bad": 0, "pairs": set()})
    for (mk, srs, sp, h), group in by_cell.items():
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                # a cross-stack comparison is the *same measurement on different hardware*: the
                # protocol core (bytes, window budget, seed, context) must agree, and the machine
                # must differ. Any core mismatch is a protocol gap, not a stack gap.
                if a.get("machine") == b.get("machine"):
                    continue
                if core(a) != core(b):
                    continue
                ma, mb = a.get("mase"), b.get("mase")
                if not ma or not mb:
                    continue
                g = abs(ma - mb) / max(abs(mb), 1e-12)
                key = mk
                d = stat[key]
                d["n"] += 1
                d["gaps"].append(g)
                d["bad"] += 1 if g > tol else 0
                d["pairs"].add(f'{a.get("machine")}|{b.get("machine")}')
    print(f'{"model_key":22s} {"pairs":>6s} {"median":>8s} {"p95":>8s} {"max":>8s} {">tol":>5s}  pairs')
    for mk in sorted(stat, key=lambda k: -statistics.median(stat[k]["gaps"])):
        d = stat[mk]; gs = sorted(d["gaps"])
        med = statistics.median(gs); p95 = gs[min(len(gs) - 1, int(0.95 * len(gs)))]
        print(f'{mk:22s} {d["n"]:6d} {med*100:7.3f}% {p95*100:7.3f}% {max(gs)*100:7.3f}% {d["bad"]:5d}  '
              f'{", ".join(sorted(d["pairs"]))}')
    tot = sum(d["n"] for d in stat.values()); bad = sum(d["bad"] for d in stat.values())
    print(f'\ntotal cross-stack comparisons: {tot}   outside {tol:.0%}: {bad}')


if __name__ == "__main__":
    args = sys.argv[1:]
    tol = 0.02
    for a in list(args):
        if a.startswith("--tol"):
            tol = float(a.split("=", 1)[1]); args.remove(a)
    main(args, tol)
