#!/usr/bin/env python3
"""gu4: gate-level checks of the Psi scan and the evaluator (kickmix), driven by the gu2 prototype.

    VQCC_DATA_DIR=... python scripts/dqi_gu_scan_check.py --batches 16 --shots 4096 > scan.json

1. Full 4,095-position scan (``vqcc.dqi_gu_gates.scan_circuit``): every register back to its
   input value (A, B unsquared), ancillas |0>, and the phase equal to the verifier's
   sum_j popcount(e_j & M'_j) over j >= 70 with the TRUE error values e and random per-shot masks.
   Negative control: one flipped sigma^ bit per shot.
2. Windows (scan form in, scan form out) across the skip boundary and the wrap.
3. The evaluator cross block (69 muls) and the whole in-place evaluator (363 muls), forward and
   reverse, vs polymul on random and prototype shots.

Weights: the verifier's DQI weight distribution when VQCC_DATA_DIR is set (loaded at run time,
never stored), else uniform.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vqcc import dqi_gu_gates as G  # noqa: E402
from vqcc.dqi_decoder_model import Params  # noqa: E402


def probs_or_uniform():
    if os.environ.get("VQCC_DATA_DIR"):
        from dqi_slotfree_rates import weight_probs
        return weight_probs(Params()), "verifier"
    p = np.ones(Params().t + 1)
    return p / p.sum(), "uniform"


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, default=4)
    ap.add_argument("--shots", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=20261209)
    args = ap.parse_args()
    probs, kind = probs_or_uniform()
    t0 = time.time()
    full = G.scan_circuit(0, G.SCAN_POSITIONS)
    log("scan built", full.toffoli, full.transient, round(time.time() - t0, 1))
    agg = dict(shots=0, sampled=0, wrong=0, dirty=0, phase_mismatch=0, with_errors=0, ref_ones=0)
    neg = dict(shots=0, mismatch=0, with_errors=0)
    windows, ev = [], []
    for k in range(args.batches):
        d = G.scan_shots(args.shots, args.seed + k, probs)
        r = G.check_scan(d, 0, G.SCAN_POSITIONS, seed=args.seed + 100 + k, bt=full)
        agg["shots"] += r["shots"]
        agg["sampled"] += d["sampled"]
        for a, b in (("wrong", "wrong"), ("dirty", "dirty"), ("phase_mismatch", "phase_mismatch"),
                     ("with_errors", "shots_with_errors_in_window"), ("ref_ones", "ref_phase_ones")):
            agg[a] += r[b]
        c = G.check_scan(d, 0, G.SCAN_POSITIONS, seed=args.seed + 200 + k, corrupt=True, bt=full)
        neg["shots"] += c["shots"]
        neg["mismatch"] += c["phase_mismatch"]
        neg["with_errors"] += c["shots_with_errors_in_window"]
        log("batch", k, r, "neg", c["phase_mismatch"])
        if k == 0:
            for j0, j1 in ((0, 100), (69, 71), (2000, 2100), (4000, 4095)):
                windows.append(G.check_scan(d, j0, j1, seed=args.seed + 300))
            ev.append(dict(cross=G.check_evaluator_cross(2048, args.seed, d),
                           full=G.check_evaluator(2048, args.seed, d)))
            log("windows", windows)
            log("evaluator", ev)
    rep = dict(weights=kind, seed=args.seed,
               scan=dict(toffoli=full.toffoli, positions=G.SCAN_POSITIONS - G.SCAN_SKIP,
                         per_position=full.toffoli / (G.SCAN_POSITIONS - G.SCAN_SKIP),
                         transient=full.transient, named=full.named, **agg),
               negative=neg, windows=windows, evaluator=ev, secs=round(time.time() - t0, 1))
    print(json.dumps(rep, indent=1, default=int))


if __name__ == "__main__":
    main()
