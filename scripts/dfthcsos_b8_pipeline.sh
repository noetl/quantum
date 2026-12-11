#!/usr/bin/env bash
# Brot-8 compact dfthcsos table, CPU-reproducible path (3.4215x): from the brot-10 pipeline's LM
# state to a verified brot-8 submission.  The headline is the frozen refit table G94 (13,129,36),
# 5.0008x with the unary loader (5.5882x with the default linear loader), which this script does not build (see tasks/dfthcsos/README.md, "Headline result").
# Run scripts/dfthcsos_compact_pipeline.sh WORK_DIR first (steps 1-3 at least:
# WORK_DIR/m16/state_s350.npz), then
#
#   DATA=/path/to/competition-data scripts/dfthcsos_b8_pipeline.sh WORK_DIR
#
# Steps (skipped when their output exists; THREADS default 6, NICE default 10):
#   A  LM, no penalty, to cumulative step 450                    (100 steps, ~25 min)
#   B  LM with the LCU-norm penalty mu 1e-7 to step 1020          (570 steps, ~2.5 h)
#   C  LM with mu 5e-7 to step 1090 (continuous err2 ~10.17 mHa)  (70 steps, ~20 min)
#   D  LM progressive row quantization at brot 8 (20 stages x 20 LM steps, error-aware
#      snapping radius 2, mu 5e-7) + build_table: error_2 ~20.96 mHa (infeasible) ~50 min
#   E  exact hard-grid polish (8 rounds of +-1 LSB word moves + weight refits) +
#      build_table: error_1 11.46, error_2 19.31 mHa, E_gap 4.087               ~40 min
#   F  generate.py --brot 8 --gauge global, official verifier at 3 salts:
#      J 13 / anc 12 / K 6, T 35,600, Q 495, lambda_eff 55.654,
#      score 980,727,467.53 = 3.4215x                                          ~5 min
# Each of A-C starts a new LM run (--lm-restart: damping 1e-2) from the previous phase's U/w, as
# the research runs did; a continued LM state is validated against its stored objective, so a
# phase that changes mu could not continue it anyway.  D checkpoints after every stage/round
# (b8/aq8.lmq.npz) and resumes from it if interrupted.
# Provenance (tasks/dfthcsos/README.md, section "CPU-reproducible path: 3.4215x the reference
# (compact factorization at brot 8)"): the verified table came from research runs whose
# phases A-C were stopped and restarted by hand, so A-C are the recipe, not a bit-exact replay;
# D-F were re-run from the recorded step-C state and reproduce the verified files (table sha256
# 836cda94...).
set -euo pipefail

WORK=${1:?usage: DATA=... $0 WORK_DIR}
: "${DATA:?set DATA to the competition data directory}"
ROOT=$(cd "$(dirname "$0")/.." && pwd)
WORK=$(cd "$WORK" && pwd)
case "$WORK/" in "$ROOT"/*) echo "WORK_DIR must be outside the repository" >&2; exit 2 ;; esac
THREADS=${THREADS:-6}
export OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
export VQCC_DATA_DIR=$DATA PYTHONPATH=$ROOT${PYTHONPATH:+:$PYTHONPATH} PYTHONUNBUFFERED=1
PY=(nice -n "${NICE:-10}" python)
SHAPE=16,129,44
SEED=$WORK/comp_R65_C30.npz
FIT=$WORK/m16
B8=$WORK/b8
mkdir -p "$B8"
stamp() { echo "[$(date +%H:%M:%S)] $*"; }
cd "$ROOT"
[ -f "$FIT/state_s350.npz" ] || { echo "missing $FIT/state_s350.npz (run the compact pipeline)" >&2; exit 2; }

lm() {  # lm FROM TO STEPS MU
  if [ ! -f "$FIT/$2" ]; then
    stamp "LM $3 steps, mu $4 -> $2"
    cp "$FIT/$1" "$FIT/state.npz"
    "${PY[@]}" -m vqcc.dfthcsos_compact --data-dir "$DATA" --shape $SHAPE --init resume \
        --src "$SEED" --out "$FIT" --lm-steps "$3" --lm-cg 60 --lbfgs-iters 0 --keep-woff \
        --lambda-penalty "$4" --lm-restart
    cp "$FIT/state.npz" "$FIT/$2"
  fi
}
lm state_s350.npz state_s450.npz 100 0
lm state_s450.npz state_p1e7_s1020.npz 570 1e-7
lm state_p1e7_s1020.npz state_p5e7_s1090.npz 70 5e-7

if [ ! -f "$B8/aq8.npz" ]; then
  stamp "D LM quantize brot 8"
  "${PY[@]}" scripts/dfthcsos_compact_table.py "$FIT/state_p5e7_s1090.npz" --brot 8 \
      --lm-quantize 20 --lm-steps 20 --aware 2 --lambda-penalty 5e-7 --one-body 4,6 \
      --save-grid "$B8/aq8_grid.npz" --lmq-ckpt "$B8/aq8.lmq.npz" --lmq-resume \
      --out "$B8/aq8.npz" | tee "$B8/aq8.log"
fi
if [ ! -f "$B8/aq8_p1.npz" ]; then
  stamp "E hard-grid polish"
  "${PY[@]}" scripts/dfthcsos_grid_polish.py "$B8/aq8.npz" --out "$B8/aq8_p1.npz" \
      --rounds 8 --radius 1 --refit-steps 20 | tee "$B8/aq8_p1.log"
fi
stamp "F generate + official verify (brot 8)"
"${PY[@]}" tasks/dfthcsos/generate.py --factorization "$B8/aq8_p1.npz" --brot 8 --batch-size auto \
    --ancillas auto --gauge global --loader unary --data-dir "$DATA" --out "$B8/dfthcsos"
python - "$B8/dfthcsos.report.json" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))
print("official_full", r["official_full"], "score", r["score"],
      "ratio", round(r["ratio_vs_reference"], 4))
print("submission_sha256", r["submission_sha256"])
EOF
stamp done
