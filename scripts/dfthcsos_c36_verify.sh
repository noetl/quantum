#!/usr/bin/env bash
# Verify a frozen C=36 table (13,129,36, brot 8): check its sha256, run tasks/dfthcsos/generate.py
# with the official verifier at 3 salts, and compare the result with the recorded one.  This does
# NOT build the table: a frozen table is never regenerated, refitted or re-gauged (see
# tasks/dfthcsos/README.md, "Headline result").  x86-64 Linux with the official kickmix only.
#
# Two tables are recorded; TABLE_SHA256 selects one, and its expected result with it:
#   e42d35ac...6475  G94, the headline (default): the C=36 table after the lambda_eff refit,
#                    5.5882x with the default linear loader (LOADER=unary: 5.0008x)
#   3a91182d...fa22  the previous C=36 headline, 4.8810x (unary loader only; LOADER=linear with it is not meaningful)
#
#   DATA=/path/to/competition-data scripts/dfthcsos_c36_verify.sh TABLE.npz [TABLE_SHA256 [WORK_DIR]]
#
# WORK_DIR (default: a new temporary directory) must be outside the repository; the submission
# (derived from the licensed data) is written to WORK_DIR/dfthcsos, its report next to it and
# the log to WORK_DIR/generate.log.  Environment: PYTHON (default python), THREADS (default 6),
# NICE (default 10), LOADER (linear|unary; default linear, unary for the C36 table),
# EXPECTED_SUBMISSION_SHA256, EXPECTED_SCORE (override the recorded values;
# any other TABLE_SHA256 is compared with G94's unless both are set).
# Exit: 0 reproduced, 1 the run failed or differs, 2 usage / wrong table.
set -euo pipefail

G94_TABLE_SHA256=e42d35ac54a2e69016a04e9ff1513b8c13b39d251421ce467a293aba9c026475
C36_TABLE_SHA256=3a91182d76c19865e3a5c1a845cc828a71e45b4b87c672c5a3558d44fe3bfa22

usage="usage: DATA=... $0 TABLE.npz [TABLE_SHA256 [WORK_DIR]]"
[ $# -ge 1 ] && [ $# -le 3 ] || { echo "$usage" >&2; exit 2; }
[ -n "${DATA:-}" ] || { echo "set DATA to the competition data directory" >&2; exit 2; }
ROOT=$(cd "$(dirname "$0")/.." && pwd -P)
[ -f "$1" ] || { echo "no table at $1" >&2; exit 2; }
[ -d "$DATA" ] || { echo "no data directory at $DATA" >&2; exit 2; }
TABLE=$(cd "$(dirname "$1")" && pwd -P)/$(basename "$1")
DATA=$(cd "$DATA" && pwd -P)
want=${2:-$G94_TABLE_SHA256}
if [ "$want" = "$C36_TABLE_SHA256" ]; then
  LOADER=${LOADER:-unary}  # recorded with the unary loader
  : "${EXPECTED_SUBMISSION_SHA256:=d48308fbd48b706431431f3afb7bdc8371703568b685cbdf7238a2d2316631d3}"
  : "${EXPECTED_SCORE:=687476141.4637724}"
elif [ "${LOADER:-linear}" = "unary" ]; then
  : "${EXPECTED_SUBMISSION_SHA256:=00515ed686527c2c998caff46f7a48701ba10d30d7fb55e509993f29e12d8f9b}"
  : "${EXPECTED_SCORE:=671010597.5636046}"
else
  : "${EXPECTED_SUBMISSION_SHA256:=c09ae29c010d7d874e510b2ba6a0c9cdddfeb8907a5f8c9ce58ad2b2349cfb33}"
  : "${EXPECTED_SCORE:=600483817.6411362}"
fi
LOADER=${LOADER:-linear}
case "$LOADER" in linear|unary) ;; *) echo "LOADER must be linear or unary" >&2; exit 2 ;; esac

if command -v sha256sum >/dev/null 2>&1; then got=$(sha256sum "$TABLE"); else got=$(shasum -a 256 "$TABLE"); fi
got=${got%% *}
[ "$got" = "$want" ] || { echo "table sha256 mismatch: $got, expected $want" >&2; exit 2; }
echo "table sha256 OK: $got"

# Refuse a WORK_DIR inside the repository before creating anything there.
if [ -n "${3:-}" ]; then
  parent=$3
  while [ ! -d "$parent" ]; do parent=$(dirname "$parent"); done
  case "$(cd "$parent" && pwd -P)/" in "$ROOT"/*) echo "WORK_DIR must be outside the repository" >&2; exit 2 ;; esac
  mkdir -p "$3"
  WORK=$(cd "$3" && pwd -P)
else
  WORK=$(cd "$(mktemp -d)" && pwd -P)
fi
case "$WORK/" in "$ROOT"/*) echo "WORK_DIR must be outside the repository" >&2; exit 2 ;; esac
OUT=$WORK/dfthcsos
REPORT=$OUT.report.json
[ ! -e "$OUT" ] && [ ! -e "$REPORT" ] || { echo "$OUT or $REPORT exists; use a fresh WORK_DIR" >&2; exit 2; }

THREADS=${THREADS:-6}
PYTHON=${PYTHON:-python}
export OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
export VQCC_DATA_DIR=$DATA PYTHONPATH=$DATA/kickmix:$ROOT PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

cd "$ROOT"
echo "generate + official verifier, salts \"\", noetl-s1, noetl-s2 (log: $WORK/generate.log)"
if ! nice -n "${NICE:-10}" "$PYTHON" tasks/dfthcsos/generate.py --factorization "$TABLE" --brot 8 \
    --batch-size auto --ancillas auto --gauge global --loader "$LOADER" --kickmix official \
    --salts ",noetl-s1,noetl-s2" --data-dir "$DATA" --out "$OUT" 2>&1 | tee "$WORK/generate.log"; then
  echo "FAIL: generate.py did not succeed" >&2
  exit 1
fi

"$PYTHON" - "$REPORT" "$EXPECTED_SUBMISSION_SHA256" "$EXPECTED_SCORE" <<'PY'
import json
import sys

path, want_sha, want_score = sys.argv[1], sys.argv[2], float(sys.argv[3])
try:
    with open(path, encoding="utf-8") as handle:
        rep = json.load(handle)
except (OSError, ValueError) as exc:
    sys.exit(f"FAIL: no readable official report ({exc})")
bad = []
if rep.get("official_full") is not True:
    bad.append(f"official_full is {rep.get('official_full')}")
if rep.get("salts") != ["", "noetl-s1", "noetl-s2"]:
    bad.append(f"salts are {rep.get('salts')}")
scores = rep.get("scores") or []
# Exact equality: generate is deterministic from the frozen table.
if len(scores) != 3 or any(s != want_score for s in scores):
    bad.append(f"scores {scores} != {want_score}")
if rep.get("score") != want_score:
    bad.append(f"score {rep.get('score')} != {want_score}")
if rep.get("submission_sha256") != want_sha:
    bad.append(f"submission_sha256 {rep.get('submission_sha256')} != {want_sha}")
print(f"score {rep.get('score')}  ratio {rep.get('ratio_vs_reference')}")
print(f"submission_sha256 {rep.get('submission_sha256')}")
if bad:
    sys.exit("FAIL: " + "; ".join(bad))
print("PASS: official 3-salt result reproduced")
PY
