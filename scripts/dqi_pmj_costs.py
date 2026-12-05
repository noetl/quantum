#!/usr/bin/env python3
"""Gate-level cost model of the PMJ decoder family vs the slot-free BM (dqi round 4).

    python scripts/dqi_pmj_costs.py            # markdown tables

Unit costs (measured in this repo): product ``target ^= x*y`` 42 AND (mul42), controlled
product 84, streamed inverse 66 (deletion free), masked inverse 69, 12-bit zero test 11,
controlled word swap 12.  Scan: the round-3b masked per-position inverse, 80 T/position,
peak 11 + 33 + 1 transient qubits on top of the 70 words.  Score = R Q^2 T with
R(0 failures) = 1.19126, reference score 24,439,466,758,900.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vqcc.dqi_decoder_model import Field, Params  # noqa: E402
from vqcc.dqi_pmj_model import GF, Cost, continuants_inplace, j_forward, level_cost  # noqa: E402

REF = 24_439_466_758_900
R0 = 1.19126
M = 4095
SCAN80 = 80 * M
SCAN23 = 23 * M
WORDS = 840


def score(q, t, r=R0):
    return r * q * q * t


def row(name, q, t, note="", r=R0):
    s = score(q, t, r)
    return f"| {name} | {q:,} | {t:,} | {r:.4f} | {s:.3e} | {REF / s:.2f}x | {note} |"


def j_stage(cap=1):
    c = Cost()
    for k in range(35):
        c.add(level_cost(70 - 2 * k, cap))
    # decision counter: the reverse pass recomputes the 2-bit parse counter of level k by a
    # forward parse over levels 0..k (2 zero tests per level, deleted for free): sum_k 2(k+1)
    c.zero_tests += sum(2 * (k + 1) for k in range(35))
    return c


def continuant_stage():
    """Static schedule = the nu = 35 regular case (every level real)."""
    import numpy as np
    from vqcc.dqi_decoder_model import random_error, syndromes
    f = Field(Params())
    gf = GF(f)
    rng = np.random.default_rng(1)
    while True:
        e = random_error(f, rng, 35)
        W, _ = j_forward(gf, np.array([syndromes(f, e)]), 1)
        ops, _ = continuants_inplace(gf, W[0], 1)
        if len(ops.log) and all(W[0][2 * i] for i in range(35)):
            return ops.cost


def main():
    jc = j_stage(1)
    jt = jc.toffoli()
    cc = continuant_stage()
    ct = cc.toffoli()
    # tail-first continuants with the running-scalar ("rho") form: 2 products per coefficient
    # per level instead of 1 + 2 (in-place scaling): sum_i 2 (deg M_i + 1) + 4 per level
    c_rho = sum(2 * (35 - i + 1) + 4 for i in range(35)) * 42 + 35 * 3 * 66
    # gap routing in the continuant stage: every level's products controlled on the regular
    # path flag is the simple (conservative) way to support gap blocks: +42 per product
    c_gap = (cc.products) * 42
    print("## Stage costs per direction\n")
    print("| stage | products | ctrl products | inverses | zero tests | cswap words | Toffoli |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    print(f"| J stage, per-level inversion, cap 1 | {jc.products:,} | {jc.ctrl_products:,} | "
          f"{jc.inverses + jc.masked_inverses} | {jc.zero_tests:,} | {jc.cswap_words:,} | {jt:,} |")
    print(f"| continuants, monic + in-place scaling (model) | {cc.products:,} | 0 | "
          f"{cc.inverses} | 0 | 0 | {ct:,} |")
    print(f"| continuants, running-scalar form (estimate) | | | | | | {c_rho:,} |")
    print(f"| gap routing in continuants (controlled products, estimate) | | | | | | {c_gap:,} |")
    print()
    q_pmj = WORDS + 12 + 12 + 1 + 31 + 4 + 0   # g, w, AND, inverse workspace, flags
    q_scan = WORDS + 11 + 33 + 1
    q = max(q_pmj, q_scan, WORDS + 12 + 31 + 1 + 4)
    t_rob = 2 * (jt + ct + c_gap) + SCAN80
    t_rob_rho = 2 * (jt + c_rho + c_gap) + SCAN80
    # Codex's table (his counts), and his qd fragility
    t_codex = 734_039
    print("## Whole-circuit projections\n")
    print("| design | Q | T | R | score | ratio | note |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    print(row("main (round 3b, official)", 2676, 637_226, "official"))
    print(row("feat/dqi-pmj base 8ece66d slot-free BM", 1781, 675_278, "official worst salt", 1.19126))
    print(row("Codex PMJ-qd as claimed", 890, t_codex,
              "NOT VALID: qd divides by zero on ~25% of shots (measured), R undefined"))
    print(row("PMJ robust, per-level inversion (model)", q, t_rob, "scan 80 T/pos"))
    print(row("PMJ robust, per-level inv + rho continuants", q, t_rob_rho, "scan 80 T/pos"))
    # Psi scan: half-EEA (Codex 29,916/dir) + Omega*Phi mod sigma (35*35 + 35*35 products/dir)
    psi = 2 * (29_916 + 2 * 35 * 35 * 42)
    print(row("  same with Codex's Psi scan (23 T/pos)", q + 35 * 12,
              2 * (jt + c_rho + c_gap) + SCAN23 + psi,
              "needs Phi = 1/sigma' mod sigma in 35 extra words + the modular product"))
    # Block-Moebius PMJ (unbuilt): m levels per series inversion.  With the per-level map
    # A_i = gamma_i^2 / (Qt_i + A_{i+1}) the m-level composite [[P1,P2],[P3,P4]] has constant
    # determinant Delta = prod gamma_i^2, so A_{i+m} = (Delta / Dn - P4) / P3 with
    # Dn = P3 A_i - P1 (only P3 touches the x^-j part).  In place, right part first while the
    # left 2m words are still raw: Dn (m products/word, reads left raw words), Delta/Dn
    # (factor/rebuild inversion ~N'^2/2 + scaling 2/word), - P4 (m words), / P3 (m/word).
    # P3, P4, Delta from a scratch copy of the left 2m words (J + continuants in 2m+2 words),
    # then the left block by m per-level J levels restricted to its 2m words.
    for m in (2, 3, 4, 6, 8):
        prods = 0
        N = 70
        while N > 0:
            mm = min(m, N // 2)
            Np = N - 2 * mm
            inv_core = 2 * sum(max(0, Np - 1 - 2 * kk) for kk in range(1, Np)) + 2 * Np
            prods += (2 * mm + 4) * Np + inv_core
            for kk in range(mm):     # left block: per-level inversion on 2mm words
                Nl = 2 * mm - 2 * kk
                prods += 2 * sum(max(0, Nl - 1 - 2 * j) for j in range(1, Nl)) + Nl
            prods += 2 * (2 * mm * mm + 4 * mm)   # block BM out of place + uncompute
            N = Np
        tdir = prods * 42 + 35 * 2 * 66 + 35 * 40
        qm = WORDS + 12 * (2 * m + 2) + 45
        print(row(f"PMJ block-Moebius m={m} (estimate)", qm, 2 * (tdir + c_rho + c_gap) + SCAN80,
                  "unbuilt; zero pivots at block edges need lookahead too"))


if __name__ == "__main__":
    main()
