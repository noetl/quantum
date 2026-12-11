#!/usr/bin/env bash
# Regenerate the first compact dfthcsos submission, (R,B,C) = (16,129,44) at brot 10, from the
# repository and the competition data alone.
#
#   DATA=/path/to/competition-data scripts/dfthcsos_compact_pipeline.sh WORK_DIR
#
# WORK_DIR must be outside the repository (every output is derived from the licensed data).
# Steps are skipped when their output exists, so an interrupted run can be restarted.
# THREADS (default 6) pins OpenMP/OpenBLAS/MKL; NICE (default 10) is the nice level.
#
# Expected values and wall times (MS-A2, Ryzen 32 cores shared, 6 BLAS threads):
#   1 seed   baseline (65,60,60) err2 16.133 -> C 30 truncated 20.112 -> L-BFGS 1500 it
#            (memory 30) err2 16.165 mHa (a re-run here gave 16.166: not bit-exact) ~17-25 min
#   2 merge  merge_init clusters the 65 groups into 16 (B 129), pursuit 1351.185,
#            rank-44 core 2929.427, w-only 300 it 758.402 mHa                      ~10 min
#   3 LM     350 Levenberg-Marquardt steps (60 CG each): step 10 33.18, 100 17.149,
#            200 14.543, 300 13.286, 350 12.829 mHa (continuous)                   ~76 min
#   4 table  quantize at brot 10 (official tree, thorough profile):
#            error_1 5.129, error_2 19.677 mHa (< 20), Lambda 471.354, E_gap 4.1156 ~7.5 min
#   5 gen    generate.py --gauge global, official verifier at salts "", noetl-s1,
#            noetl-s2: J 11, anc 6, K 7, T 37,942, Q 804, lambda_eff 59.5524,
#            score 1,816,668,149.27 = 1.8471x reference                           ~5 min
# The verified run's submission_sha256 is
#   fa19ec77a57b7899ec2425b76fac7a8b72d1330768b2835ea3b6d8c1c59d2d0f
# Steps 1-3 are long floating-point optimizations; a different BLAS build or thread count can
# change the last bits and therefore the hash (see tasks/dfthcsos/README.md, "Reproducing").
# Two fresh runs on MS-A2 (seed 16.166 / 16.138) passed officially at 1.9491x / 1.7658x.
set -euo pipefail

WORK=${1:?usage: DATA=... $0 WORK_DIR}
: "${DATA:?set DATA to the competition data directory}"
ROOT=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$WORK"
WORK=$(cd "$WORK" && pwd)
case "$WORK/" in "$ROOT"/*) echo "WORK_DIR must be outside the repository" >&2; exit 2 ;; esac

THREADS=${THREADS:-6}
export OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
export VQCC_DATA_DIR=$DATA PYTHONPATH=$ROOT${PYTHONPATH:+:$PYTHONPATH} PYTHONUNBUFFERED=1
PY=(nice -n "${NICE:-10}" python)
SHAPE=16,129,44
SEED=$WORK/comp_R65_C30.npz
FIT=$WORK/m16
TABLE=$WORK/table_m16s350_b10.npz
stamp() { echo "[$(date +%H:%M:%S)] $*"; }
cd "$ROOT"

# 1. 65-group C-truncated seed: baseline -> C 30 (per-group SVD) -> joint L-BFGS refit
if [ ! -f "$SEED" ]; then
  stamp "1/5 seed"
  "${PY[@]}" scripts/dfthcsos_compress.py --data-dir "$DATA" --C 30 --targets "" \
      --save-iters 1500 --maxcor 30 --out "$WORK/comp" | tee "$WORK/seed.log"
fi

# 2. merge the 65 groups into 16 (B 129), core solve + w-only refit; state.npz = init.npz
if [ ! -f "$FIT/state_init.npz" ]; then
  stamp "2/5 merge init"
  "${PY[@]}" -m vqcc.dfthcsos_compact --data-dir "$DATA" --shape $SHAPE --init merge \
      --src "$SEED" --out "$FIT" --lbfgs-iters 0
  cp "$FIT/init.npz" "$FIT/state.npz"
  cp "$FIT/init.npz" "$FIT/state_init.npz"
fi

# 3. 350 Levenberg-Marquardt steps from the merge init (checkpoint every 10 steps)
if [ ! -f "$FIT/state_s350.npz" ]; then
  stamp "3/5 LM 350 steps"
  cp "$FIT/state_init.npz" "$FIT/state.npz"
  "${PY[@]}" -m vqcc.dfthcsos_compact --data-dir "$DATA" --shape $SHAPE --init resume \
      --src "$SEED" --out "$FIT" --lm-steps 350 --lm-cg 60 --lbfgs-iters 0 --keep-woff
  cp "$FIT/state.npz" "$FIT/state_s350.npz"
fi

# 4. quantize at brot 10 on the official tree (thorough progressive quantization + gauge)
if [ ! -f "$TABLE" ]; then
  stamp "4/5 quantize brot 10"
  "${PY[@]}" scripts/dfthcsos_compact_table.py "$FIT/state_s350.npz" --brot 10 \
      --tree official --profile thorough --data-dir "$DATA" --out "$TABLE" \
      --report "$WORK/table_m16s350_b10.json"
fi

# 5. circuits + official verification (3 salts) with the global column gauge
stamp "5/5 generate + official verify"
"${PY[@]}" tasks/dfthcsos/generate.py --factorization "$TABLE" --brot 10 --batch-size auto \
    --ancillas auto --gauge global --loader unary --data-dir "$DATA" --out "$WORK/dfthcsos"
python - "$WORK/dfthcsos.report.json" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
print("official_full", r["official_full"], "score", r["score"],
      "ratio", round(r["ratio_vs_reference"], 4))
print("submission_sha256", r["submission_sha256"])
EOF
stamp done
