#!/usr/bin/env bash
# Official 3-salt check of the Gu-style dqi decoder (gu6, DqiParams(decoder="gu"); the default
# since gu7): build it with tasks/dqi/generate.py (no decoder flag = the default; DECODER=gu adds
# --decoder gu), verify it with the OFFICIAL verifier and kickmix.so at
# the salts "", noetl-s1, noetl-s2 (102,400 shots each), and report score / ratio / Q / T / value
# and phase failures per salt.  x86-64 Linux with the official kickmix only (MS-A2).  Nothing is
# submitted; generate.py writes the circuit only if every salt passes.
#
#   DATA=/path/to/competition-data scripts/dqi_gu_verify.sh [WORK_DIR]
#
# WORK_DIR (default: a new temporary directory) must be outside the repository; the circuit
# (WORK_DIR/dqi_gu.kmb, ~620 MB), its report (dqi_gu.report.json) and the log (generate.log) go
# there.  Environment: PYTHON (default python), NICE (default 10), MAX_WORKERS (verifier worker
# processes, default 4; each needs a few GB), THREADS (BLAS threads, default 2), SALTS (default
# ",noetl-s1,noetl-s2"; the portfolio salts: ",noetl-salt-1,noetl-salt-2,noetl-salt-3,noetl-salt-4"),
# DECODER (default empty: generate.py's default decoder; else passed as --decoder), EXPECTED_Q (1819), EXPECTED_T (468172; DQI-4 reuse of 1/Lam_0 across reverse BM rounds, was 472048), GATE_RATIO (12.2).
# Exit: 0 every salt passed with Q / T as expected and the worst ratio >= GATE_RATIO; 1 the run
# failed or a check differs; 2 usage.
set -euo pipefail

usage="usage: DATA=... $0 [WORK_DIR]"
[ $# -le 1 ] || { echo "$usage" >&2; exit 2; }
[ -n "${DATA:-}" ] || { echo "set DATA to the competition data directory" >&2; exit 2; }
[ -d "$DATA" ] || { echo "no data directory at $DATA" >&2; exit 2; }
ROOT=$(cd "$(dirname "$0")/.." && pwd -P)
DATA=$(cd "$DATA" && pwd -P)

# Refuse a WORK_DIR inside the repository before creating anything there.
if [ -n "${1:-}" ]; then
  parent=$1
  while [ ! -d "$parent" ]; do parent=$(dirname "$parent"); done
  case "$(cd "$parent" && pwd -P)/" in "$ROOT"/*) echo "WORK_DIR must be outside the repository" >&2; exit 2 ;; esac
  mkdir -p "$1"
  WORK=$(cd "$1" && pwd -P)
else
  WORK=$(cd "$(mktemp -d)" && pwd -P)
fi
case "$WORK/" in "$ROOT"/*) echo "WORK_DIR must be outside the repository" >&2; exit 2 ;; esac
OUT=$WORK/dqi_gu.kmb
REPORT=$WORK/dqi_gu.report.json
[ ! -e "$OUT" ] && [ ! -e "$REPORT" ] || { echo "$OUT or $REPORT exists; use a fresh WORK_DIR" >&2; exit 2; }

THREADS=${THREADS:-2}
PYTHON=${PYTHON:-python}
SALTS=${SALTS-,noetl-s1,noetl-s2}
DECODER_ARGS=()
[ -z "${DECODER:-}" ] || DECODER_ARGS=(--decoder "$DECODER")
export OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
export VQCC_DATA_DIR=$DATA PYTHONPATH=$DATA/kickmix:$ROOT PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

cd "$ROOT"
echo "generate ${DECODER_ARGS[*]:-(default decoder)} + official verifier, salts \"$SALTS\", max-workers ${MAX_WORKERS:-4} (log: $WORK/generate.log)"
start=$(date +%s)
if ! nice -n "${NICE:-10}" "$PYTHON" tasks/dqi/generate.py ${DECODER_ARGS[@]+"${DECODER_ARGS[@]}"} --kickmix official \
    --salts "$SALTS" --max-workers "${MAX_WORKERS:-4}" --data-dir "$DATA" --out "$OUT" \
    2>&1 | tee "$WORK/generate.log"; then
  echo "FAIL: generate.py did not succeed (see $WORK/generate.log)" >&2
  exit 1
fi
echo "wall time $(( $(date +%s) - start )) s"

"$PYTHON" - "$REPORT" "$SALTS" "${EXPECTED_Q:-1819}" "${EXPECTED_T:-468172}" "${GATE_RATIO:-12.2}" <<'PY'
import json
import sys

path, salts, want_q, want_t, gate = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3]), \
    float(sys.argv[4]), float(sys.argv[5])
OTHER = (11.0899, 5.0008)          # the other two tasks' ratios on main (geomean of three)
try:
    with open(path, encoding="utf-8") as handle:
        rep = json.load(handle)
except (OSError, ValueError) as exc:
    sys.exit(f"FAIL: no readable report ({exc})")
bad = []
ref = rep["reference_score"]
print(f"{'salt':10s} {'status':6s} {'Q':>5s} {'T':>10s} {'value':>5s} {'phase':>5s} {'R':>8s} "
      f"{'score':>22s} {'ratio':>8s}")
for salt, run in zip(rep.get("salts", []), rep.get("runs", [])):
    q, t = run.get("num_qubits"), run.get("toffoli_count")
    ratio = ref / run["score"]
    print(f"{salt or '(empty)':10s} {run.get('status'):6s} {q:5d} {t:10.1f} {run.get('value_errors'):5d} "
          f"{run.get('phase_errors'):5d} {run.get('repetition_factor'):8.5f} {run['score']:22.2f} "
          f"{ratio:8.4f}")
    if q != want_q:
        bad.append(f"salt {salt!r}: Q {q} != {want_q}")
    if t != want_t:
        bad.append(f"salt {salt!r}: T {t} != {want_t}")
if rep.get("salts") != salts:
    bad.append(f"salts are {rep.get('salts')}")
worst = rep.get("improvement_vs_reference") or 0.0
geo = (OTHER[0] * worst * OTHER[1]) ** (1 / 3)
print(f"worst-salt ratio {worst:.4f}x  geomean {geo:.4f}  (main: 11.6289x, geomean 8.6398)")
print(f"official_full {rep.get('official_full')}  not_official_reasons {rep.get('not_official_reasons')}")
print(f"circuit sha256 {rep.get('sha256')}")
if rep.get("official_full") is not True and salts == ["", "noetl-s1", "noetl-s2"]:
    bad.append(f"official_full is {rep.get('official_full')}")
if worst < gate:
    bad.append(f"worst ratio {worst:.4f} < gate {gate}")
if bad:
    sys.exit("FAIL: " + "; ".join(bad))
print("PASS: every salt passed; Q / T as projected; ratio above the gate")
PY
