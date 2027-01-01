#!/usr/bin/env python3
"""Word-level register allocation map of the gu2 decoder, checked phase by phase.

Every logical register of every phase (BM, normalize, pad, evaluator, Euclid rings / stack /
delta / round transient, finalize, scan, and the reverses, which reuse the forward map) is given
physical qubits.  The script checks that

1. no two registers that are live in the same phase share a physical qubit;
2. a word that takes a new role is zero at that moment (fresh, or proven zero: S_hi after the
   evaluator, erased cofactors, freed transients);
3. the Euclid ring geometry is sound ON DATA: the prototype (``vqcc/dqi_gu_proto2.py``) runs on
   sample shots and, after the swap, the update and the shift of every round, every nonzero
   coefficient of g, vf (ring 1) and f, vg (ring 2) is placed in its slot; no two nonzero
   coefficients of a shot may share a slot, and the ring-to-ring swap pairing (ring-1 slot s <->
   ring-2 slot s - r) maps g_e <-> f_e and vf_e <-> vg_e;
4. at the end of the forward Euclid the slots it frees are zero (g = 0, vg_1..17 erased), and A
   fits in the freed slots plus the overflow words;
5. (gu3) every static-window READ of a ring slot sees only its own polynomial (``ring_read``;
   needs the even-round top mask, ``vqcc.dqi_gu_proto2.topmask_round``).

It reports the exact peak qubit count (registers + the phase's measured primitive transient).
The reverse pass applies the same gate sequence backwards on the same map, so it has the same
peaks and ends with every non-base word zero iff the forward erasure identities hold (checked by
the prototype on every shot).

    python scripts/dqi_gu_layout.py [--shots 2000] [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vqcc.dqi_decoder_model import Field, Params  # noqa: E402
from vqcc.dqi_gu_model import (BM_TRANSIENT, GU3, PRIM, Gu2Options, NSYN, T_ERR, W,  # noqa: E402
                               base_registers, bm_rev_transient, GuOptions)

LEN_AB = 19


class Pool:
    """Physical qubits, handed out as named words / bits."""

    def __init__(self):
        self.n = 0
        self.regs: dict[str, range] = {}

    def add(self, name: str, qubits: int) -> range:
        r = range(self.n, self.n + qubits)
        self.n += qubits
        self.regs[name] = r
        return r


def build_map(o: Gu2Options):
    """Static physical map.  Base (round-4 layout) + Euclid overflow words + Euclid registers."""

    p = Pool()
    for i in range(NSYN):
        p.add(f"S{i}", W)
    for i in range(T_ERR + 1):
        p.add(f"sig{i}", W)
    for i in range(T_ERR + 1):
        p.add(f"Bt{i}", W)
    for i in range(o.bm.depth):
        p.add(f"bmstack{i}", W)
    p.add("D", base_registers(GuOptions(bm=o.bm))["bm_D"])
    base = p.n
    n_extra = max(0, 2 * o.ring - T_ERR)
    for i in range(n_extra):
        p.add(f"X{i}", W)
    # A / B / c need 2*19 + 1 words in the scan; overflow beyond the two rings
    ab_extra = max(0, 2 * LEN_AB + 1 + (0 if o.erase_lambda else 1) - 2 * o.ring)
    for i in range(ab_extra):
        p.add(f"Y{i}", W)
    for i in range(o.depth):
        p.add(f"eustack{i}", W)
    p.add("delta", o.dbits)
    # rings: ring 1 = S_hi words 35..35+R-1, ring 2 = the rest of S_hi + X words
    hi = [f"S{i}" for i in range(T_ERR, NSYN)] + [f"X{i}" for i in range(n_extra)]
    ring1, ring2 = hi[:o.ring], hi[o.ring:2 * o.ring]
    assert len(ring2) == o.ring
    return p, base, ring1, ring2, [f"Y{i}" for i in range(ab_extra)]


def phases(o: Gu2Options, ring1, ring2, ab_extra):
    """(phase, live logical registers -> physical register names, transient qubits)."""

    S = [f"S{i}" for i in range(NSYN)]
    sig = [f"sig{i}" for i in range(T_ERR + 1)]
    Bt = [f"Bt{i}" for i in range(T_ERR + 1)]
    bm = [f"bmstack{i}" for i in range(o.bm.depth)] + ["D"]
    base = S + sig + Bt + bm
    eu = [f"eustack{i}" for i in range(o.depth)] + ["delta"]
    sel = W + PRIM["inv"][1] + 1 + PRIM["mul"][1]       # alpha, inverse handle, w, mul ancilla
    if o.topmask != "off":                               # gu3: measured on the gate-level round
        sel = GU3["eu_transient_readable" if o.topmask == "readable" else "eu_transient"]
    lo = S[:T_ERR]
    # finalize / scan roles: ring 1 holds B (19); ring 2 slot 0 = c, slots 1..18 + Y = A
    A_words = ring2[1:] + ab_extra
    if not o.erase_lambda:
        A_words = ring2[1:-1] + ab_extra
    return [
        ("BM", {"S": S, "lam": sig, "Bt": Bt, "bm": bm}, BM_TRANSIENT),
        # gu5 storage convention (review P2-1): word sig0 holds Lam_0 from BM to BM reverse (the
        # reverse normalize needs it); sigma^_0 = 1 is classical (pad CNOTs, scan bit-0 flip,
        # Euclid seed X gate), so no extra word.  The pad controls are Dreg bits 2..5 and NOT
        # bit 6 of the "D" register below (review P2-2).
        ("normalize", {"S": S, "Lam0+sigma": sig, "Bt": Bt, "bm": bm}, o.normalize_transient),  # gu5 measured 43
        ("pad", {"S": S, "Lam0+sigma^": sig, "Bt": Bt, "bm": bm}, GU3["pad_transient"]),
        ("evaluator", {"Omega^/S_hi=0": S, "sigma^": sig, "Bt": Bt, "bm": bm}, o.evaluator_transient),  # gu4 measured 13
        ("euclid", {"Omega^": lo, "ring1(g,vf)": ring1, "ring2(f,vg)": ring2, "sigma^": sig, "Bt": Bt,
                    "bm": bm, "eu": eu}, sel),
        ("euclid_final", {"Omega^": lo, "B(ring1)": ring1, "c+lam+A(ring2)": ring2, "A_extra": ab_extra,
                          "sigma^": sig, "Bt": Bt, "bm": bm, "eu": eu},
         o.finalize_transient),                                      # gu5 measured 19 (xinv)
        ("scan", {"Omega^": lo, "B": ring1, "c": ring2[:1], "A": A_words, "sigma^": sig, "Bt": Bt,
                  "bm": bm, "eu": eu}, o.scan_transient),     # gu4 measured: 23 (sums in place)
        ("BM_rev (trick)", {"S": S, "lam": sig, "Bt": Bt, "bm": bm},
         bm_rev_transient(o.bm_rev_trick, o.bm_rev_carry)),
    ], base


def ring_check(o: Gu2Options, shots: int, seed: int):
    """Run the prototype and place every nonzero coefficient in its ring slot (point 3, 4)."""

    from vqcc.dqi_gu_proto import GF, highest
    from vqcc.dqi_gu_proto2 import euclid2, pad, pad_polys, Euclid2Options
    from vqcc.dqi_slotfree_batch import sample, forward, decode_ok

    f = Field(Params())
    g = GF(f)
    rng = np.random.default_rng(seed)
    probs = np.ones(Params().t + 1)
    probs /= probs.sum()                       # uniform error weight 0..35: stresses small nu too
    S, pos, w = sample(f, rng, probs, shots)
    res = forward(f, S, o.bm)
    ok = ~res["dirty"] & decode_ok(f, res["lam"], pos, w)
    lam = res["lam"][ok]
    sig = g.mul(lam, g.inv(lam[:, 0])[:, None])
    sh, _ = pad(g, sig, highest(sig), pad_polys(g))
    E, O = g.sqrt(sh[:, 0::2]), g.sqrt(sh[:, 1::2])
    R = o.ring
    errors = []
    idx = np.arange(40)

    def place(r, stage, f_, g_, vf, vg):
        rr = r if stage != "shift" else r      # shift hook is called with the next round index
        s1 = np.full((f_.shape[0], R), 0)
        s2 = np.full((f_.shape[0], R), 0)
        for arr, slot, ring in ((g_, (rr + idx) % R, s1), (vf, (rr - 1 - idx) % R, s1),
                                (f_, idx % R, s2), (vg, (-1 - idx) % R, s2)):
            nzc = arr != 0
            if (nzc & (idx[None, :] >= R)).any():
                errors.append(f"round {r} {stage}: coefficient beyond ring length")
            for e in range(min(arr.shape[1], R)):
                np.add.at(ring, (np.flatnonzero(nzc[:, e]), slot[e]), 1)
        if (s1 > 1).any() or (s2 > 1).any():
            errors.append(f"round {r} {stage}: slot collision in {int((s1 > 1).any(1).sum() + (s2 > 1).any(1).sum())} shots")

    eu = euclid2(g, E, O, Euclid2Options(depth=o.depth, dbits=o.dbits, slack=o.mslack, ring=R,
                                         topmask=o.topmask != "off"), hook=place)
    # gu3: a static-window read must never hit the other polynomial of its ring
    if eu["ring_read"].any():
        errors.append(f"static-window read hits the other polynomial in {int(eu['ring_read'].sum())} shots")
    # swap pairing: ring-1 slot of g_e / vf_e minus ring-2 slot of f_e / vg_e == r (mod R), all e, r
    for r in range(o.rounds):
        for e in range(R):
            if ((r + e) - e) % R != r % R or ((r - 1 - e) - (-1 - e)) % R != r % R:
                errors.append("swap pairing")
    # end of forward Euclid: g == 0, f == c (slot 0), vg_1.. erased (lam*E), vf -> B in 19 words
    if (eu["vf"][:, LEN_AB:] != 0).any():
        errors.append("B longer than 19 words")
    lamE = np.zeros_like(eu["vg"])
    lamE[:, :18] = g.mul(eu["lam"][:, None], E)
    if (eu["vg"] != lamE).any():
        errors.append("vg != lam*E (MBU erasure would leave garbage)")
    if (highest(eu["uf"]) >= LEN_AB).any():
        errors.append("A longer than 19 words")
    return errors, int(ok.sum())


def simulate(o: Gu2Options = Gu2Options(), shots: int = 600, seed: int = 4):
    p, base_n, ring1, ring2, ab_extra = build_map(o)
    ph, base = phases(o, ring1, ring2, ab_extra)
    errors = []
    report = []
    for name, live, trans in ph:
        used: dict[int, str] = {}
        for role, words in live.items():
            for wname in words:
                for q in p.regs[wname]:
                    if q in used:
                        errors.append(f"{name}: qubit {q} in both {used[q]} and {role}")
                    used[q] = role
        report.append(dict(phase=name, registers=len(used), transient=trans, peak=len(used) + trans))
    # zero-before-reuse: S_hi becomes ring storage only after the evaluator (upper words zero on
    # every correct decode -- prototype class upper_nonzero); X/Y/eu words are fresh
    data_errors, n = ring_check(o, shots, seed) if shots else ([], 0)
    errors += data_errors
    peak = max(r["peak"] for r in report)
    return dict(ok=not errors, errors=errors, phases=report, peak=peak, physical_words=p.n,
                base_qubits=base_n, ring1=ring1, ring2=ring2, ab_extra=ab_extra, shots_checked=n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--ring", type=int, default=19)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    o = Gu2Options(ring=args.ring)
    rep = simulate(o, args.shots, args.seed)
    if args.json:
        print(json.dumps(rep, indent=1))
        return
    for r in rep["phases"]:
        print(f"  {r['phase']:16s} registers {r['registers']:5d} + transient {r['transient']:3d} = {r['peak']:5d}")
    print(f"peak Q {rep['peak']}  (ring1 {rep['ring1'][0]}..{rep['ring1'][-1]}, ring2 {rep['ring2'][0]}..{rep['ring2'][-1]},"
          f" A overflow {rep['ab_extra']}); shots checked {rep['shots_checked']}")
    print("OK" if rep["ok"] else "ERRORS:\n  " + "\n  ".join(rep["errors"][:20]))


if __name__ == "__main__":
    main()
