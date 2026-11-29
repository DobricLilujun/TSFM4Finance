#!/usr/bin/env bash
# Everything that must be green before a matrix run is trusted.
set -uo pipefail
cd "$(dirname "$0")/.."
# Which interpreter the gate runs on is worth printing: the harness pins per-family environments from
# lock files, so "the tests passed" means something different on envs/core, a checkout-wide venv, or
# whatever `python3` happens to be on PATH.
PY=${TSFMTRL_PY:-${PY:-envs/core/bin/python}}
[ -x "$PY" ] || PY=${VIRTUAL_ENV:-.venv2}/bin/python
if [ ! -x "$PY" ] && command -v python3 >/dev/null 2>&1; then
  # a checkout with no venvs (fresh clone, CI runner): fall back to PATH, but say so loudly, because
  # a green run on an unpinned interpreter is not the same claim
  PY=$(command -v python3)
  echo "NOTE: no pinned env found; running the gate on $PY ($($PY -c 'import sys;print(sys.version.split()[0])' 2>/dev/null))"
fi
echo "interpreter: $PY"

# the linter is resolved, never assumed: no ruff anywhere is a hard stop, not a skipped gate
LINT=$(./scripts/resolve_lint.sh "$PY") || { echo "FATAL: $LINT"; exit 1; }
echo "== lint ($LINT)"
$LINT check tsfm_trl tests examples scripts probes --select F,E9 --ignore F841 || exit 1
echo "== tests"
$PY -m pytest -q tests || exit 1
echo "== registry consistency (46 rows, adapters importable in this env)"
$PY - <<'PY'
from tsfm_trl.model import ModelHub
from tsfm_trl.model.base import CAPS
reg = ModelHub.registry()
bad = []
for s in reg.models():
    if not set(s.caps) <= CAPS:
        bad.append(f"{s.key}: unknown caps {set(s.caps) - CAPS}")
    try:
        ModelHub.registry().adapter_class(s)
    except Exception as e:
        bad.append(f"{s.key}: adapter {s.adapter} -> {type(e).__name__}: {e}")
print(f"{len(reg.models())} rows, {len(bad)} broken")
for b in bad:
    print("  ", b)
raise SystemExit(1 if bad else 0)
PY
# The capability probe fits a gradient-boosted probe (sklearn/HistGB), which opens as many OpenMP
# threads as the machine reports. On a shared box that reports 206 cores while running at load 140,
# the tiny fixture fit spends its life in barrier sync and the "mini matrix" never finishes - a gate
# with no deadline is not a gate. Cap the threads, and give the step a hard timeout whose non-zero
# exit fails the gate.
export OMP_NUM_THREADS=${TSFMTRL_THREADS:-4}
export OPENBLAS_NUM_THREADS=${TSFMTRL_THREADS:-4} MKL_NUM_THREADS=${TSFMTRL_THREADS:-4}
export NUMEXPR_NUM_THREADS=${TSFMTRL_THREADS:-4}
echo "== mini matrix (cpu, fixtures, threads=$OMP_NUM_THREADS, cap ${MATRIX_TIMEOUT:-600}s)"
TSFM_WEIGHTS_ROOT=${TSFM_WEIGHTS_ROOT:-$HOME/models} timeout ${MATRIX_TIMEOUT:-600} $PY -m tsfm_trl.cli doctor \
    --model naive,theta,chronos-bolt-small --tasks load,predict,classify,anomaly \
    --device cpu --ctx 128 --horizon 8 --json reports/check_matrix.json --md -
rc=$?
[ "$rc" -eq 0 ] || { echo "FATAL: mini matrix failed (exit $rc; 124 = it hit the ${MATRIX_TIMEOUT:-600}s cap)" >&2; exit 1; }
echo "OK"

# Docs links/nav, if the docs toolchain is present. Not required for the library: the
# site is a view, and CI on GitHub builds it anyway (docs.yml runs --strict).
if [ -x .venv-docs/bin/python ]; then
  DOCS_PY=.venv-docs/bin/python ./scripts/build_docs.sh >/dev/null && echo "docs: OK"
fi
