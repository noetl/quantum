#!/usr/bin/env python3
"""Tune the invsqrt design parameters by local search on the predicted Q x C.

Every candidate is evaluated exhaustively over all 3,133,452 inputs with the bit-exact
fixed-point model (worst error / tolerance, minimum tolerance margin) and its circuit is
built to read the static Toffoli count and qubit count.  The predicted cost prices the
rotations exactly like the official verifier does (eps from the margin, 0.56*log2(1/eps)+5.3 T).

    python scripts/tune_invsqrt.py                 # start from the shipped defaults, ~1 minute
    python scripts/tune_invsqrt.py --rounds 6 --start 9,2,31,31,31,36
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vqcc.invsqrt_circuit import (  # noqa: E402
    InvSqrtParams, build_invsqrt_circuit, make_design, predicted_cost)

CACHE: dict = {}


def evaluate(p: InvSqrtParams):
    if p in CACHE:
        return CACHE[p]
    try:
        design = make_design(p)
        circuit = build_invsqrt_circuit(p)
    except Exception as exc:  # an unusable parameter set (e.g. a negative register width)
        CACHE[p] = (float("inf"), None, None, repr(exc))
        return CACHE[p]
    stats = circuit.operation_statistics()
    cost = predicted_cost(design, stats.num_toffoli_like, circuit.num_qubits)
    ok = design.worst_ratio < 1.0 and design.min_margin_turns > 0
    CACHE[p] = (cost["score"] if ok else float("inf"), design, cost,
                f"Q={circuit.num_qubits} Tof={stats.num_toffoli_like}")
    return CACHE[p]


def neighbours(p: InvSqrtParams):
    d = p.degree
    for j in range(d + 1):
        for delta in (-1, 1):
            f = list(p.f)
            f[j] += delta
            yield dataclasses.replace(p, f=tuple(f))
    for delta in (-1, 1):
        yield dataclasses.replace(p, phase_bits=p.phase_bits + delta)
        yield dataclasses.replace(p, k=p.k + delta)
    for j in range(d):
        for delta in (-1, 1):
            if p.drop[j] + delta >= 0:
                drop = list(p.drop)
                drop[j] += delta
                yield dataclasses.replace(p, drop=tuple(drop))


def neighbours2(p: InvSqrtParams):
    """Two single moves at once (also reaches drop +-2 and joint f/F moves)."""

    seen = {p}
    for q in neighbours(p):
        for r in neighbours(q):
            if r not in seen:
                seen.add(r)
                yield r


def parse_start(text: str, booth: bool = False, balanced: bool = False) -> InvSqrtParams:
    v = [int(t) for t in text.split(",")]
    k, d = v[0], v[1]
    return InvSqrtParams(k=k, degree=d, f=tuple(v[2:3 + d]), drop=(0,) * d,
                         phase_bits=v[3 + d], booth=booth, balanced=balanced)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=int, default=2, help="local-search rounds (default 2)")
    ap.add_argument("--start", help="k,d,f0..fd,phase_bits (default: shipped defaults)")
    ap.add_argument("--booth", action="store_true", help="radix-4 Booth rows")
    ap.add_argument("--balanced", action="store_true", help="balanced +-1 digit rows")
    ap.add_argument("--pairs", action="store_true",
                    help="search two-move neighbourhoods (slower, escapes shallow local optima)")
    args = ap.parse_args(argv)
    best = (parse_start(args.start, args.booth, args.balanced) if args.start
            else InvSqrtParams(booth=args.booth, balanced=args.balanced))
    t0 = time.time()
    if args.start is None and args.booth:  # the best single-move optima found so far
        best = dataclasses.replace(best, f=(28, 28, 24), drop=(0, 4))
    if args.start is None and args.balanced:
        best = dataclasses.replace(best, f=(29, 29, 26), drop=(0, 4))
    best_score, design, cost, note = evaluate(best)
    print(f"start  {best}\n       score={best_score:.0f} {note}", flush=True)
    for rnd in range(args.rounds):
        round_best = None
        for cand in (neighbours2(best) if args.pairs else neighbours(best)):  # steepest descent
            score, design_c, cost_c, note_c = evaluate(cand)
            if score < best_score and (round_best is None or score < round_best[0]):
                round_best = (score, cand, design_c, cost_c, note_c)
        if round_best is None:
            print(f"round {rnd}: no neighbour improves; local optimum", flush=True)
            break
        best_score, best, design, cost, note = round_best
        print(f"round {rnd}: k={best.k} d={best.degree} f={best.f} drop={best.drop} "
              f"F={best.phase_bits} score={best_score:.0f} worst={design.worst_ratio:.3f} "
              f"{note} ({time.time() - t0:.0f}s)", flush=True)
    print("\nbest:", best)
    print(f"worst error/tol = {design.worst_ratio:.4f}   {note}")
    print(f"predicted: C={cost['C']:.1f} eps={cost['eps']:.3e} rotations={cost['rotations']} "
          f"T={cost['t_total']:.0f} score={cost['score']:.0f} "
          f"ratio vs reference = {cost['ratio_vs_reference']:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
