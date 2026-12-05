#!/usr/bin/env python3
"""dqi5 decision gate: exact word-level reversible cost of the lean K-transducer junction cell.

    python scripts/dqi_kcell_cost.py [--trials 100000]

The generic junction is the transducer case Bd1c (93% of block visits; see
``scripts/dqi_kprepend_probe.py`` for the transducer and its case mix):

    state B(kap, rho) with an open output block (lead Lo, pending constant Co),
    input block b = ell x + beta0:
        close  Co_f = Co + kap/ell;  c = beta0 + rho;  K = ell/kap
        emit open block K((ell/c) x + 1):  lead Lo' = K ell/c, constant Co' = K
        new state B(kap' = K ell/c^2, rho' = 1/c)

In a chain of generic cells kap = Lo * rho (kap' = Lo' rho' after every Bd1c / A1d1c), so the
state is the single word gamma = 1/rho = c_prev.  The cheapest tape format found keeps the
inverse of every block lead (Lambda = 1/lead) and its raw constant.  Registers of one cell:

    Lambda (= 1/Lo, previous open block, read only), Co, gamma | lambda (= 1/ell), B (= beta0)
    ->  Lambda, Co_f, gamma' (= c) | Lambda2 (= 1/Lo'), C2 (= Co')

Primitives (repo unit costs): product ``t ^= x*y`` (fresh or not) 42, streamed inverse into a
fresh word 66, MBU deletion of a fresh word that equals a product / inverse of live words 0,
XOR 0, 12-bit zero test 11, controlled word swap 12.  The script runs the op sequence on random
GF(2^12) inputs, checks the outputs against the transducer formulas, checks that every MBU
deletion is legal (the deleted word still equals its defining expression of live words) and
that the erased registers end at 0, and prints the op log with the exact T count.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vqcc.dqi_decoder_model import Field, Params  # noqa: E402

T_MUL, T_INV, T_ZT, T_CSW = 42, 66, 11, 12


class Cell:
    def __init__(self, f, regs):
        self.f = f
        self.R = dict(regs)
        self.fresh = {}          # name -> (kind, operands)
        self.t = 0
        self.log = []

    def mul_fresh(self, out, a, b):
        assert out not in self.R
        self.R[out] = self.f.mul(self.R[a], self.R[b])
        self.fresh[out] = ("mul", a, b)
        self.t += T_MUL
        self.log.append(f"{out} = {a}*{b}  [42]")

    def inv_fresh(self, out, a):
        assert out not in self.R
        self.R[out] = self.f.inv(self.R[a])
        self.fresh[out] = ("inv", a)
        self.t += T_INV
        self.log.append(f"{out} = 1/{a}  [66]")

    def xor(self, tgt, src):
        self.R[tgt] ^= self.R[src]
        self.log.append(f"{tgt} ^= {src}  [0]")

    def xor_mul(self, tgt, a, b):
        assert tgt not in (a, b)
        self.R[tgt] ^= self.f.mul(self.R[a], self.R[b])
        self.t += T_MUL
        self.log.append(f"{tgt} ^= {a}*{b}  [42]")

    def delete(self, name, expr=None):
        """MBU deletion: legal iff the word equals a product / inverse of live words."""
        kind = expr or self.fresh[name]
        if kind[0] == "mul":
            want = self.f.mul(self.R[kind[1]], self.R[kind[2]])
        else:
            want = self.f.inv(self.R[kind[1]])
        assert self.R[name] == want, f"illegal MBU deletion of {name} via {kind}"
        del self.R[name]
        self.fresh.pop(name, None)
        how = f"{kind[1]}*{kind[2]}" if kind[0] == "mul" else f"1/{kind[1]}"
        self.log.append(f"del {name} (= {how})  [0]")


def bd1c_cell(f, Lam, Co, gamma, lam, B):
    c = Cell(f, dict(Lam=Lam, Co=Co, gamma=gamma, lam=lam, B=B))
    c.inv_fresh("r", "gamma")            # rho = 1/gamma
    c.xor("B", "r")                      # B = beta0 + rho = c
    c.delete("r")
    c.inv_fresh("ell", "lam")            # ell
    c.mul_fresh("t1", "gamma", "Lam")    # gamma/Lo = 1/kap
    c.mul_fresh("C2", "t1", "ell")       # Co' = K = ell/kap
    c.inv_fresh("v", "C2")               # kap/ell
    c.xor("Co", "v")                     # close: Co_f = Co + kap/ell
    c.mul_fresh("t2", "B", "lam")        # c/ell
    c.mul_fresh("Lam2", "t2", "v")       # 1/Lo' = c/(K ell)
    # erase gamma = t1 * Lo
    c.inv_fresh("Lo", "Lam")
    c.xor_mul("gamma", "t1", "Lo")
    c.delete("Lo")
    c.delete("t1", ("mul", "C2", "lam"))  # t1 = C2 / ell = C2 * lam
    c.delete("ell")                       # ell = 1/lam, lam still live
    # erase lam = t2 / c
    c.inv_fresh("ic", "B")
    c.xor_mul("lam", "t2", "ic")
    c.delete("ic")
    c.delete("t2", ("mul", "Lam2", "C2"))  # t2 = Lam2 * C2
    c.delete("v")
    return c


def check(f, trials, seed):
    rng = random.Random(seed)
    q = 1 << f.p.degree
    T, log, n = None, None, 0
    for _ in range(trials):
        Lo = rng.randrange(1, q)
        rho = rng.randrange(1, q)
        kap = f.mul(Lo, rho)                      # generic-chain invariant
        Co = rng.randrange(q)
        ell = rng.randrange(1, q)
        beta0 = rng.randrange(q)
        cc = beta0 ^ rho
        if cc == 0:
            continue                              # merge case, not Bd1c
        cell = bd1c_cell(f, f.inv(Lo), Co, f.inv(rho), f.inv(ell), beta0)
        R = cell.R
        K = f.mul(ell, f.inv(kap))
        Co_f = Co ^ f.mul(kap, f.inv(ell))
        Lo2 = f.mul(f.mul(K, ell), f.inv(cc))
        kap2 = f.mul(f.mul(K, ell), f.inv(f.mul(cc, cc)))
        rho2 = f.inv(cc)
        assert R["gamma"] == 0 and R["lam"] == 0
        assert set(R) == {"Lam", "Co", "gamma", "lam", "B", "C2", "Lam2"}, set(R)
        assert R["Co"] == Co_f and R["C2"] == K and R["Lam2"] == f.inv(Lo2)
        assert R["B"] == cc and f.inv(R["B"]) == rho2
        assert kap2 == f.mul(Lo2, rho2)           # invariant carried to the next cell
        T, log, n = cell.t, cell.log, n + 1
    return T, log, n


def projection(cell_t):
    """Whole-circuit T and ratio for a per-block cell cost (static sweep, 1,190 cells/dir)."""
    M = 4095
    base = 1.19126 * 1770 ** 2 * 676_398
    rows = []
    for cont, cname in ((2 * 85_320, "cont 85k/dir"), (2 * (68_670 + 80_766), "cont 69k+gap 81k /dir")):
        for q in (950, 970):
            t = 2 * 1190 * cell_t + cont + 80 * M
            s = 1.19126 * q * q * t
            rows.append(dict(cell=cell_t, cont=cname, Q=q, T=t, ratio=round(9.5070 * base / s, 2)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args()
    f = Field(Params())
    T, log, n = check(f, args.trials, args.seed)
    print(f"Bd1c cell op sequence (verified on {n} random GF(2^12) generic inputs):")
    for line in log:
        print("   ", line)
    zt = 2 * T_ZT                               # c == 0 (merge) and first word == 0 (d >= 2)
    route = 2 * 6 * T_CSW
    print(json.dumps(dict(generic_cell_T=T, zero_tests=zt, cell_lower_bound=T + zt,
                          with_min_routing=T + zt + route)))
    for ct in (T + zt, T + zt + route):
        for r in projection(ct):
            print(json.dumps(r))


if __name__ == "__main__":
    main()
