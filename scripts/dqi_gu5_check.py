#!/usr/bin/env python3
"""gu5: gate-level checks of the storage convention and the remaining builds (kickmix), driven by
the classical prototypes.  Needs kickmix (MS-A2).

    VQCC_DATA_DIR=... python scripts/dqi_gu5_check.py --shots 4096 --scan-batches 4 > gu5.json

Sections (every shot: registers == prototype, ancillas |0>, no phase flip):

* ``pad`` (review P2-2): slot-free BM end states (the circuit's own registers: Lam, Dreg) -> the
  whole gate-level pad controlled by the PHYSICAL D register (bits 2..5, NOT bit 6), word 0 =
  Lam_0 -> compare with proto2 ``pad()`` (nu from the locator); the reverse pad back.  An extra
  batch with error weights 0..3 only (nu <= 3: D >= 64 wraps the 7-bit register).  Negative
  control: the literal "j = D >> 2" wiring.
* ``normalize``: Lam -> (Lam_0, sigma_1..35) and back, random Lam plus BM end states.
* ``seed`` / ``finalize``: Euclid round-0 rings from sigma^ (f_0 = 1 by X); the whole finalize
  forward from the prototype's Euclid end state and reverse back.
* ``scan`` (review P2-1): the full 4,095-position scan in the final storage form (sigma^(beta)
  summed into sig1 with a bit-0 flip; word 0 = Lam_0, never read): phase vs the verifier phase of
  the true error values under random masks; negative control: one flipped sigma^ bit.

Weights: the verifier's DQI weight distribution when VQCC_DATA_DIR is set (loaded at run time,
never stored), else uniform over 0..35.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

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


def add(agg: dict, r: dict, keys=("wrong", "dirty", "phase")):
    for k in keys:
        agg[k] = agg.get(k, 0) + r[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=4096)
    ap.add_argument("--small-nu-shots", type=int, default=2048)
    ap.add_argument("--scan-batches", type=int, default=4)
    ap.add_argument("--scan-shots", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--skip-scan", action="store_true")
    args = ap.parse_args()
    probs, kind = probs_or_uniform()
    t0 = time.time()
    rep = dict(weights=kind, seed=args.seed)

    # ---- pad on the physical D register
    d = G.bm_end_shots(args.shots, args.seed, probs)
    small = np.zeros(Params().t + 1)
    small[:4] = 1 / 4
    ds = G.bm_end_shots(args.small_nu_shots, args.seed + 1, small)
    pad = dict(verifier=G.check_pad(d, args.seed), small_nu=G.check_pad(ds, args.seed),
               naive_negative=G.check_pad(d, args.seed, naive=True),
               bm_good=d["good"], bm_sampled=d["sampled"], small_good=ds["good"])
    rep["pad"] = pad
    log("pad", pad, round(time.time() - t0, 1))

    # ---- normalize
    rep["normalize"] = G.check_normalize(args.shots, args.seed, d)
    log("normalize", rep["normalize"], round(time.time() - t0, 1))

    # ---- Euclid seed + finalize
    fd = G.finalize_shots(args.shots, args.seed + 2, probs)
    rep["seed"] = G.check_seed(fd, args.seed)
    rep["finalize"] = G.check_finalize(fd, args.seed)
    rep["finalize"]["good"] = int(fd["good"].sum())
    log("seed", rep["seed"], "finalize", rep["finalize"], round(time.time() - t0, 1))

    # ---- full scan, final storage form
    if not args.skip_scan:
        full = G.scan_circuit(0, G.SCAN_POSITIONS)
        agg = dict(shots=0, wrong=0, dirty=0, phase_mismatch=0, with_errors=0)
        neg = dict(shots=0, mismatch=0, with_errors=0)
        for k in range(args.scan_batches):
            sd = G.scan_shots(args.scan_shots, args.seed + 10 + k, probs)
            r = G.check_scan(sd, 0, G.SCAN_POSITIONS, seed=args.seed + 100 + k, bt=full)
            for a, b in (("shots", "shots"), ("wrong", "wrong"), ("dirty", "dirty"),
                         ("phase_mismatch", "phase_mismatch"), ("with_errors", "shots_with_errors_in_window")):
                agg[a] += r[b]
            c = G.check_scan(sd, 0, G.SCAN_POSITIONS, seed=args.seed + 200 + k, corrupt=True, bt=full)
            neg["shots"] += c["shots"]
            neg["mismatch"] += c["phase_mismatch"]
            neg["with_errors"] += c["shots_with_errors_in_window"]
            log("scan batch", k, r, "neg", c["phase_mismatch"], round(time.time() - t0, 1))
        rep["scan"] = dict(toffoli=full.toffoli, per_position=full.toffoli / (G.SCAN_POSITIONS - G.SCAN_SKIP),
                           transient=full.transient, **agg)
        rep["scan_negative"] = neg
    rep["secs"] = round(time.time() - t0, 1)
    print(json.dumps(rep, indent=1, default=int))


if __name__ == "__main__":
    main()
