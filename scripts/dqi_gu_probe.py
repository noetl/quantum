#!/usr/bin/env python3
"""Measure, with kickmix, the exact Toffoli count and transient qubits of every primitive the
Gu-style cost model (``vqcc/dqi_gu_model.py``) uses, and the per-round cost of the existing
round-4 slot-free BM rounds (forward and reverse).  Needs kickmix (MS-A2).

    python scripts/dqi_gu_probe.py > probe.json

Each primitive is built alone in a fresh ``CircuitBuilder`` (only the registers it touches), so
``circuit.num_qubits - registers`` is its exact transient qubit overhead.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import kickmix as km  # noqa: E402

from vqcc.dqi_circuit import ROUND4, DqiParams, _Builder  # noqa: E402

D = 12


def measure(fn, nregs_qubits: int):
    """fn(builder) builds the primitive; returns (toffoli, extra peak qubits)."""

    b = km.CircuitBuilder()
    fn(b)
    c = b.finish_circuit()
    return int(c.operation_statistics().num_toffoli_like), int(c.num_qubits) - nregs_qubits


def regs(b, *widths):
    out = []
    for w in widths:
        r = b.alloc_qubits(w)
        b.reset(r)
        out.append(r)
    return out


def prim_costs():
    field = km.GF2Field(D)
    from vqcc.gf4096_inverse import del_gf_inverse, init_gf_inverse, xor_gf_inverse
    from vqcc.gf4096_mul import ixor_mul42

    out = {}

    def mul(b):
        x, y, t = regs(b, D, D, D)
        ixor_mul42(b, x, y, t, field=field)
    out["mul42"] = measure(mul, 3 * D)

    def inv_readable(b):
        (x,) = regs(b, D)
        b.x(x[0])
        h = init_gf_inverse(b, x, field, in_place=True, readable=True, streamed=True)
        del_gf_inverse(b, x, h, field)
    out["inverse_readable_streamed"] = measure(inv_readable, D)

    def inv_masked(b):
        x, m = regs(b, D, 1)
        b.x(x[0])
        h = init_gf_inverse(b, x, field, in_place=True, mask=m[0], streamed=True)
        del_gf_inverse(b, x, h, field)
    out["inverse_masked_streamed"] = measure(inv_masked, D + 1)

    def inv_xor(b):
        x, t = regs(b, D, D)
        b.x(x[0])
        xor_gf_inverse(b, x, t, field)
    out["inverse_xor"] = measure(inv_xor, 2 * D)

    def ztest(b):
        (x,) = regs(b, D)
        b.x(x)
        tree = b.alloc_qubits(D - 1)
        b.reset(tree)
        b.init_and(x[0], x[1], tree[0])
        for k in range(2, D):
            b.init_and(tree[k - 2], x[k], tree[k - 1])
        for k in range(D - 1, 1, -1):
            b.del_and(tree[k - 2], x[k], tree[k - 1])
        b.del_and(x[0], x[1], tree[0])
        b.free(tree)
        b.x(x)
    out["zero_test"] = measure(ztest, D)

    for bits in (6, 7, 8):
        def cmp(b, bits=bits):
            r, t = regs(b, bits, 1)
            b.flip_if_less_than(r, (1 << (bits - 1)) - 1, target=t[0])
        out[f"cmp{bits}"] = measure(cmp, bits + 1)

        def cmpc(b, bits=bits):
            r, t, c = regs(b, bits, 1, 1)
            b.flip_if_less_than(r, (1 << (bits - 1)) + 1, target=t[0], control=c[0])
        out[f"cmp{bits}_ctrl"] = measure(cmpc, bits + 2)

        def inc(b, bits=bits):
            r, c = regs(b, bits, 1)
            b.iadd(1, target=r, control=c[0])
        out[f"cinc{bits}"] = measure(inc, bits + 1)

    def cswapw(b):
        c, x, y = regs(b, 1, D, D)
        for k in range(D):
            b.cswap(c[0], x[k], y[k])
    out["cswap_word"] = measure(cswapw, 1 + 2 * D)
    return out


def sf_round_costs():
    """Exact Toffoli and transient qubits of every round-4 slot-free BM round, both directions."""

    p = DqiParams(**ROUND4)
    from vqcc.dqi_slotfree_model import dgeom

    DBITS = dgeom(p.n, p.slotfree_options)[0]
    W = p.t + 1
    fwd, rev = [], []
    for forward in (True, False):
        for r in range(p.n):
            bl = _Builder(p)
            b = bl.b
            lam = [bl.alloc(D) for _ in range(W)]
            bt = [bl.alloc(D) for _ in range(W)]
            dreg = bl.alloc(DBITS)
            stack = [bl.alloc(D) for _ in range(p.slotfree_options.depth)]
            base = b.num_allocated_qubits
            bl.sf_round(r, lam, bt, dreg, stack, forward)
            c = b.finish_circuit()
            (fwd if forward else rev).append(
                (int(c.operation_statistics().num_toffoli_like), int(c.num_qubits) - base))
    return fwd, rev


def other_stage_costs():
    """Round-4 in-place omega (both directions) and one Chien body, measured the same way."""

    p = DqiParams(**ROUND4)
    out = {}
    for fwd in (True, False):
        bl = _Builder(p)
        b = bl.b
        lam = [bl.alloc(D) for _ in range(p.t + 1)]
        base = b.num_allocated_qubits
        bl.omega_inplace(lam, forward=fwd)
        c = b.finish_circuit()
        out["omega_fwd" if fwd else "omega_rev"] = (
            int(c.operation_statistics().num_toffoli_like), int(c.num_qubits) - base)
    bl = _Builder(p)
    b = bl.b
    lam = [bl.alloc(D) for _ in range(p.t + 1)]
    base = b.num_allocated_qubits
    bl.chien_body(100, lam, bl.S[:p.t])
    c = b.finish_circuit()
    out["chien_body"] = (int(c.operation_statistics().num_toffoli_like), int(c.num_qubits) - base)
    return out


def main():
    prims = prim_costs()
    fwd, rev = sf_round_costs()
    other = other_stage_costs()
    print(json.dumps({"primitives": prims, "sf_fwd": fwd, "sf_rev": rev,
                      "sf_fwd_total": sum(t for t, _ in fwd), "sf_rev_total": sum(t for t, _ in rev),
                      "round4_other": other}))


if __name__ == "__main__":
    main()
