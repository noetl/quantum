"""Scale-model search for few-AND GF(2) loaders (gap test cpl3): chained / shared-pool / two-pool.

Original code (written for this repository; no competition sample or third-party code).  Only
generic libraries are used: numpy, numba (optional, for the local-search kernel) and python-sat
(optional, for exact synthesis).

Model
-----
A table ``F`` of ``R = 2^n`` rows and ``m`` output bits is loaded by an *AND circuit*:

* signals: ``s_0 = 1`` (constant), ``s_1 .. s_n`` the address bits, ``s_{n+1+i}`` the output of
  AND gate ``i`` (``i = 0 .. N-1``, in circuit order);
* gate ``i`` computes ``g_i = (u_i . s) AND (v_i . s)``, two GF(2) affine forms over signals that
  are *live* at that time (the constant, the address bits, earlier gate outputs).  A form is built
  in place with CNOTs on one of its signals and undone afterwards: free.  One AND = one Toffoli;
* each output bit ``j`` is an affine form ``c_j . s`` over *all* signals (gate outputs are XOR-ed
  into the targets at creation time by a CNOT fan-out: free);
* cost = ``N`` (number of ANDs).  Width: a gate output that a later gate reads must stay live (one
  ancilla) from its creation to its last read; an output read by nobody is written straight into
  a target (one CCX, CNOT-conjugated fan-out, no ancilla).  ``peak_live`` is the maximum number
  of ancillas held at once; the qubit budget is ``n + m + W`` (``W`` spare qubits).

Classes (all special cases of the chained model, expressed as per-gate read masks):

* ``chained``: gate ``k`` may read gate ``i < k`` iff ``k - i <= W - 1`` (a sufficient condition
  for ``peak_live <= W``);
* ``pool`` (shared-pool, non-chained products): ``K`` *pool* gates first (forms over the constant,
  address bits and earlier pool gates, all kept live, ``K <= W``), then *product* gates whose
  forms read only the constant, the address bits and the pool and that nobody reads;
* ``twopool`` (disjoint pools, cpl1's tensor class generalised): pool A over the high ``a`` address
  bits, pool B over the low ``b`` bits (each pool gate reads its own side only), products
  ``(form over 1, x_hi, A) AND (form over 1, x_lo, B)``; ``|A| + |B| <= W``.

Search
------
* :func:`sat_min_ands`: exact synthesis by SAT (pysat, CaDiCaL), chained model without a width
  cap: "is there a circuit with ``P`` ANDs?" (gate forms WLOG without constant term: ``(u+1) v =
  uv + v`` and ``v`` is a linear signal combination, absorbed by later forms and outputs).
* :func:`local_search`: simulated annealing over the read masks and the output matrix with the
  objective "number of wrong (row, bit) entries"; exact GF(2) output re-solves; after every
  success a gate is removed and the search repairs (descent on ``N``).
* :func:`verify`: independent numpy simulation of a circuit description on all rows (outputs ==
  table, gate count, peak live).

Counting bounds (:func:`lower_bounds`) are documented there.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

MAX_BILINEAR_D = 24  # cap on the bilinear last-product search depth d (<= 2^(d+2) Gray steps/call)

try:  # numba is optional (pure-python fallback is slow but correct)
    from numba import njit
except Exception:  # noqa: BLE001  pragma: no cover
    def njit(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f


# --------------------------------------------------------------------------------------------
# Tables, circuit description, verification
# --------------------------------------------------------------------------------------------


def table_bits(words, brot: int = 8) -> np.ndarray:
    """``(R, J*brot)`` uint8: column ``j*brot + k`` is bit ``k`` of word ``j``."""

    t = np.asarray(words, dtype=np.int64)
    if t.ndim == 1:
        t = t[:, None]
    return ((t[:, :, None] >> np.arange(brot)) & 1).reshape(t.shape[0], -1).astype(np.uint8)


@dataclass
class Circuit:
    """``gates[i] = (u, v)``: tuples of signal indices; ``outs[j]``: tuple of signal indices."""

    n: int
    gates: list
    outs: list
    kinds: list = field(default_factory=list)

    @property
    def num_ands(self) -> int:
        return len(self.gates)

    def to_json(self) -> dict:
        return {"n": self.n, "gates": [[list(map(int, u)), list(map(int, v))] for u, v in self.gates],
                "outs": [list(map(int, o)) for o in self.outs], "kinds": list(self.kinds)}

    @classmethod
    def from_json(cls, d: dict) -> "Circuit":
        return cls(d["n"], [(tuple(u), tuple(v)) for u, v in d["gates"]],
                   [tuple(o) for o in d["outs"]], list(d.get("kinds", [])))


def signal_values(c: Circuit, rows: int) -> np.ndarray:
    """``(rows, 1+n+N)`` bool: value of every signal on every row (independent simulator)."""

    r = np.arange(rows)
    ns = 1 + c.n + len(c.gates)
    s = np.zeros((rows, ns), dtype=bool)
    s[:, 0] = True
    for k in range(c.n):
        s[:, 1 + k] = (r >> k) & 1
    for i, (u, v) in enumerate(c.gates):
        me = 1 + c.n + i
        for x in tuple(u) + tuple(v):
            if not 0 <= x < me:
                raise ValueError(f"gate {i} reads signal {x} that is not computed yet")
        uu = np.logical_xor.reduce(s[:, list(u)], axis=1) if u else np.zeros(rows, bool)
        vv = np.logical_xor.reduce(s[:, list(v)], axis=1) if v else np.zeros(rows, bool)
        s[:, me] = uu & vv
    return s


def peak_live(c: Circuit) -> int:
    """Max ancillas held at once: gate outputs read later, from creation to last read."""

    n_g = len(c.gates)
    last = [-1] * n_g
    for k, (u, v) in enumerate(c.gates):
        for x in set(u) | set(v):
            i = x - 1 - c.n
            if i >= 0:
                last[i] = max(last[i], k)
    peak = 0
    for t in range(n_g):
        live = sum(1 for i in range(t) if last[i] >= t) + (1 if last[t] > t else 0)
        peak = max(peak, live)
    return peak


def verify(c: Circuit, F) -> dict:
    """Exact check on all rows: the circuit's outputs equal ``F`` (``(R, m)`` bits)."""

    F = np.asarray(F, dtype=bool)
    rows, m = F.shape
    if len(c.outs) != m:
        raise ValueError("output count mismatch")
    s = signal_values(c, rows)
    out = np.zeros((rows, m), dtype=bool)
    for j, o in enumerate(c.outs):
        if o:
            out[:, j] = np.logical_xor.reduce(s[:, list(o)], axis=1)
    return {"ok": bool(np.array_equal(out, F)), "ands": len(c.gates), "peak_live": peak_live(c),
            "wrong_entries": int((out != F).sum())}


# --------------------------------------------------------------------------------------------
# Counting bounds
# --------------------------------------------------------------------------------------------


def entropy_bits(col_values, brot: int = 8) -> float:
    """Empirical entropy (bits) of one word column."""

    c = np.bincount(np.asarray(col_values, dtype=np.int64), minlength=1 << brot)
    p = c[c > 0] / c.sum()
    return float(-(p * np.log2(p)).sum())


def lower_bounds(H: float, n: int, m: int, W: int, rows: int | None = None) -> dict:
    """Counting lower bounds on the number of ANDs for ``H`` information bits.

    ``S = n + W`` live signals (production: 11 + 77 = 88 = 128 - m).

    * ``chained_naive = H / (2S + m)`` (the cpl1 formula: each AND described by two forms over
      ``S`` signals and an ``m``-bit fan-out).  Sound; the cpl3 gate used this one.
    * ``chained_ref``: smallest ``P`` with ``sum_i [2 (n + min(W, i)) + m - log2 6] - log2 P! +
      (n+1) m >= H``: gate ``i`` (0-based) can only read ``n + min(i, W)`` signals (ramp; the
      constant is WLOG absent), the product depends on the pair ``(u, v)`` only through its 2-dim
      span up to linear terms (>= 6 equivalent pairs), gate order is free up to dependencies
      (``P!`` relabelings), the linear part ``(n+1) m`` is free description.
      **Heuristic, not a rigorous LB**: subtracting ``log2 P!`` assumes every function has ``P!``
      equivalent descriptions, which is the maximum multiplicity, not the minimum (a fully
      chained circuit has about one valid order), so this value can be too high (~8 % of ``H``
      at n = 7, ~4 % at full size).  Use ``chained_naive`` where a sound bound is needed.
    * ``twopool_naive = H / (A + B + m)`` with ``A + B = S + 1`` (cpl1 tensor LB, products only;
      ``inf`` if ``A * B < R`` at the balanced split: the class cannot express a generic table),
      plus its cache ``A + B - n - 2``.
    """

    S = n + W
    rows = (1 << n) if rows is None else rows
    out = {"S": S, "H": H, "chained_naive": H / (2 * S + m)}
    bits, p = (n + 1) * m, 0
    while bits < H:
        bits += 2 * (n + min(W, p)) + m - math.log2(6) - math.log2(p + 1)
        p += 1
    out["chained_ref"] = p
    ab = S + 1
    if (ab // 2) * (ab - ab // 2) >= rows:
        prods = H / (ab + m)
        out["twopool_naive"] = prods + max(0, ab - n - 2)
        out["twopool_products"] = prods
    else:
        out["twopool_naive"] = float("inf")
        out["twopool_products"] = float("inf")
    return out


# --------------------------------------------------------------------------------------------
# Class read masks
# --------------------------------------------------------------------------------------------


def class_masks(kinds: list, n: int, W: int, hi_bits: int = 0):
    """``(allowU, allowV)`` uint8 ``(N, 1+n+N)`` from per-gate kinds.

    kinds: ``'g'`` chained gate (reads const, x, gates within distance ``W-1``); ``'p'`` pool gate
    (const, x, earlier ``'p'``); ``'q'`` product over (const, x, ``'p'``); ``'a'`` / ``'b'`` pool
    gate on the high / low side (const, own-side x, earlier own-side pool); ``'t'`` two-pool
    product (u: const, x_hi, ``'a'``; v: const, x_lo, ``'b'``).  The high side is the top
    ``hi_bits`` address bits.
    """

    N = len(kinds)
    ns = 1 + n + N
    au = np.zeros((N, ns), np.uint8)
    av = np.zeros((N, ns), np.uint8)
    lo = list(range(1, 1 + n - hi_bits))
    hi = list(range(1 + n - hi_bits, 1 + n))
    for k, kd in enumerate(kinds):
        if kd in "gpq":
            au[k, : 1 + n] = 1
            av[k, : 1 + n] = 1
        for i in range(k):
            s = 1 + n + i
            ki = kinds[i]
            ok = ((kd == "g" and ki == "g" and k - i <= W - 1) or (kd in "pq" and ki == "p"))
            if ok:
                au[k, s] = av[k, s] = 1
        if kd in "abt":
            au[k, 0] = av[k, 0] = 1
            side_u = hi if kd in "at" else lo
            side_v = lo if kd in "bt" else hi
            au[k, side_u] = 1
            av[k, side_v] = 1
            for i in range(k):
                s = 1 + n + i
                ki = kinds[i]
                if ki == "a" and kd in "at":
                    au[k, s] = 1
                if ki == "a" and kd == "a":
                    av[k, s] = 1
                if ki == "b" and kd in "bt":
                    av[k, s] = 1
                if ki == "b" and kd == "b":
                    au[k, s] = 1
    return au, av


# --------------------------------------------------------------------------------------------
# Local-search kernel (numba)
# --------------------------------------------------------------------------------------------

_M1 = np.uint64(0x5555555555555555)
_M2 = np.uint64(0x3333333333333333)
_M4 = np.uint64(0x0F0F0F0F0F0F0F0F)
_H01 = np.uint64(0x0101010101010101)


@njit(cache=True)
def _pc(x):
    x = x - ((x >> np.uint64(1)) & _M1)
    x = (x & _M2) + ((x >> np.uint64(2)) & _M2)
    x = (x + (x >> np.uint64(4))) & _M4
    return np.int64((x * _H01) >> np.uint64(56))


@njit(cache=True)
def _cost(E):
    t = 0
    for j in range(E.shape[0]):
        for w in range(E.shape[1]):
            t += _pc(E[j, w])
    return t


@njit(cache=True)
def _recompute(n, vals, U, V, C, Fp, rowmask, uval, vval, E):
    N = U.shape[0]
    ns = vals.shape[0]
    wd = vals.shape[1]
    for i in range(N):
        for w in range(wd):
            a = np.uint64(0)
            b = np.uint64(0)
            for s in range(1 + n + i):
                if U[i, s]:
                    a ^= vals[s, w]
                if V[i, s]:
                    b ^= vals[s, w]
            uval[i, w] = a
            vval[i, w] = b
            vals[1 + n + i, w] = a & b & rowmask[w]
    for j in range(Fp.shape[0]):
        for w in range(wd):
            e = Fp[j, w]
            for s in range(ns):
                if C[s, j]:
                    e ^= vals[s, w]
            E[j, w] = e


@njit(cache=True)
def _anneal(n, vals, U, V, C, AU, AV, Fp, rowmask, uval, vval, E, iters, t0, t1, pc_frac, seed):
    """Metropolis over single-bit flips of U, V (allowed by AU/AV) and C; returns best cost and
    leaves the BEST state in the arrays."""

    np.random.seed(seed)
    N = U.shape[0]
    ns = vals.shape[0]
    wd = vals.shape[1]
    m = Fp.shape[0]
    cost = _cost(E)
    best = cost
    bU = U.copy()
    bV = V.copy()
    bC = C.copy()
    D = np.zeros((N, wd), np.uint64)
    ch = np.zeros(N, np.uint8)
    sv_vals = vals.copy()
    sv_u = uval.copy()
    sv_v = vval.copy()
    sv_E = E.copy()
    # allowed (gate, side, signal) triples
    cnt = 0
    for i in range(N):
        for s in range(ns):
            cnt += np.int64(AU[i, s]) + np.int64(AV[i, s])
    trip = np.zeros((max(cnt, 1), 3), np.int64)
    c2 = 0
    for i in range(N):
        for s in range(ns):
            if AU[i, s]:
                trip[c2, 0] = i
                trip[c2, 1] = 0
                trip[c2, 2] = s
                c2 += 1
            if AV[i, s]:
                trip[c2, 0] = i
                trip[c2, 1] = 1
                trip[c2, 2] = s
                c2 += 1
    lt0 = math.log(t0)
    lt1 = math.log(t1)
    for it in range(iters):
        if cost == 0:
            break
        T = math.exp(lt0 + (lt1 - lt0) * it / iters)
        if cnt == 0 or np.random.random() < pc_frac:
            s = np.random.randint(ns)
            j = np.random.randint(m)
            d = 0
            for w in range(wd):
                d += _pc(E[j, w] ^ vals[s, w]) - _pc(E[j, w])
            if d <= 0 or np.random.random() < math.exp(-d / T):
                for w in range(wd):
                    E[j, w] ^= vals[s, w]
                C[s, j] ^= 1
                cost += d
        else:
            k = np.random.randint(cnt)
            i = trip[k, 0]
            side = trip[k, 1]
            s = trip[k, 2]
            # save
            for q in range(N):
                for w in range(wd):
                    sv_vals[1 + n + q, w] = vals[1 + n + q, w]
                    sv_u[q, w] = uval[q, w]
                    sv_v[q, w] = vval[q, w]
                ch[q] = 0
            for j in range(m):
                for w in range(wd):
                    sv_E[j, w] = E[j, w]
            if side == 0:
                U[i, s] ^= 1
                for w in range(wd):
                    uval[i, w] ^= vals[s, w]
            else:
                V[i, s] ^= 1
                for w in range(wd):
                    vval[i, w] ^= vals[s, w]
            for q in range(i, N):
                if q > i:
                    for p in range(i, q):
                        if ch[p]:
                            sp = 1 + n + p
                            if U[q, sp]:
                                for w in range(wd):
                                    uval[q, w] ^= D[p, w]
                            if V[q, sp]:
                                for w in range(wd):
                                    vval[q, w] ^= D[p, w]
                any_ = False
                for w in range(wd):
                    nv = uval[q, w] & vval[q, w] & rowmask[w]
                    D[q, w] = nv ^ vals[1 + n + q, w]
                    if D[q, w] != 0:
                        any_ = True
                    vals[1 + n + q, w] = nv
                if any_:
                    ch[q] = 1
                    sq = 1 + n + q
                    for j in range(m):
                        if C[sq, j]:
                            for w in range(wd):
                                E[j, w] ^= D[q, w]
            nc = _cost(E)
            d = nc - cost
            if d <= 0 or np.random.random() < math.exp(-d / T):
                cost = nc
            else:
                if side == 0:
                    U[i, s] ^= 1
                else:
                    V[i, s] ^= 1
                for q in range(N):
                    for w in range(wd):
                        vals[1 + n + q, w] = sv_vals[1 + n + q, w]
                        uval[q, w] = sv_u[q, w]
                        vval[q, w] = sv_v[q, w]
                for j in range(m):
                    for w in range(wd):
                        E[j, w] = sv_E[j, w]
        if cost < best:
            best = cost
            bU[:, :] = U
            bV[:, :] = V
            bC[:, :] = C
    if cost > best:
        U[:, :] = bU
        V[:, :] = bV
        C[:, :] = bC
        _recompute(n, vals, U, V, C, Fp, rowmask, uval, vval, E)
    return best


# --------------------------------------------------------------------------------------------
# Python driver: state, exact output re-solve, descent
# --------------------------------------------------------------------------------------------


def _pack(col_bits) -> np.ndarray:
    """bool vector of R rows -> ``ceil(R/64)`` uint64 words (row r = bit r%64 of word r//64)."""

    col = np.asarray(col_bits, dtype=np.uint8)
    R = col.shape[0]
    wd = (R + 63) // 64
    out = np.zeros(wd, np.uint64)
    for w in range(wd):
        chunk = col[w * 64:(w + 1) * 64]
        out[w] = np.uint64(int("".join(str(int(b)) for b in chunk[::-1]) or "0", 2))
    return out


def _to_int(words) -> int:
    return sum(int(x) << (64 * i) for i, x in enumerate(words))


def _solve_in_span(basis_ints: list, target: int):
    """GF(2): indices ``I`` with XOR of ``basis_ints[I] == target``, or ``None``."""

    piv = {}  # pivot bit -> (vector, combination mask)
    for i, b in enumerate(basis_ints):
        v, comb = b, 1 << i
        while v:
            h = v.bit_length() - 1
            if h in piv:
                pv, pc = piv[h]
                v ^= pv
                comb ^= pc
            else:
                piv[h] = (v, comb)
                break
    v, comb = target, 0
    while v:
        h = v.bit_length() - 1
        if h not in piv:
            return None
        pv, pc = piv[h]
        v ^= pv
        comb ^= pc
    return [i for i in range(len(basis_ints)) if comb >> i & 1]


class _State:
    def __init__(self, F, n, kinds, W, hi_bits, rng):
        F = np.asarray(F, dtype=np.uint8)
        self.R, self.m = F.shape
        self.n, self.W, self.hi = n, W, hi_bits
        self.Fp = np.stack([_pack(F[:, j]) for j in range(self.m)])
        self.wd = self.Fp.shape[1]
        rm = np.zeros(self.wd, np.uint64)
        for w in range(self.wd):
            nb = min(64, self.R - 64 * w)
            rm[w] = np.uint64((1 << nb) - 1)
        self.rowmask = rm
        self.xv = np.zeros((1 + n, self.wd), np.uint64)
        r = np.arange(self.R)
        self.xv[0] = rm
        for k in range(n):
            self.xv[1 + k] = _pack((r >> k) & 1)
        self.kinds = list(kinds)
        self.rng = rng
        self._alloc(random_init=True)

    def _alloc(self, random_init=False, U=None, V=None, C=None):
        N = len(self.kinds)
        ns = 1 + self.n + N
        self.AU, self.AV = class_masks(self.kinds, self.n, self.W, self.hi)
        if random_init:
            U = (self.rng.random((N, ns)) < 0.3).astype(np.uint8) & self.AU
            V = (self.rng.random((N, ns)) < 0.3).astype(np.uint8) & self.AV
            C = np.zeros((ns, self.m), np.uint8)
        self.U, self.V, self.C = U & self.AU, V & self.AV, C
        self.vals = np.zeros((ns, self.wd), np.uint64)
        self.vals[: 1 + self.n] = self.xv
        self.uval = np.zeros((N, self.wd), np.uint64)
        self.vval = np.zeros((N, self.wd), np.uint64)
        self.E = np.zeros((self.m, self.wd), np.uint64)
        _recompute(self.n, self.vals, self.U, self.V, self.C, self.Fp, self.rowmask,
                   self.uval, self.vval, self.E)

    def cost(self) -> int:
        return int(_cost(self.E))

    def resolve_outputs(self) -> None:
        """Exact GF(2) re-solve of every output column that lies in the signal span."""

        basis = [_to_int(v) for v in self.vals]
        changed = False
        for j in range(self.m):
            if not self.E[j].any():
                continue
            sol = _solve_in_span(basis, _to_int(self.Fp[j]))
            if sol is not None:
                self.C[:, j] = 0
                self.C[sol, j] = 1
                changed = True
        if changed:
            _recompute(self.n, self.vals, self.U, self.V, self.C, self.Fp, self.rowmask,
                       self.uval, self.vval, self.E)

    def anneal(self, iters, t0, t1, pc_frac, seed) -> int:
        return int(_anneal(self.n, self.vals, self.U, self.V, self.C, self.AU, self.AV, self.Fp,
                           self.rowmask, self.uval, self.vval, self.E, int(iters), float(t0),
                           float(t1), float(pc_frac), int(seed)))

    def remove_gate(self, i: int) -> None:
        s = 1 + self.n + i
        keep_s = [x for x in range(self.U.shape[1]) if x != s]
        U = np.delete(self.U, i, axis=0)[:, keep_s]
        V = np.delete(self.V, i, axis=0)[:, keep_s]
        C = np.delete(self.C, s, axis=0)
        del self.kinds[i]
        self._alloc(U=U, V=V, C=C)

    def add_gate(self, kind: str, pos: int | None = None) -> None:
        N = len(self.kinds)
        pos = N if pos is None else pos
        s = 1 + self.n + pos
        U = np.insert(np.insert(self.U, s, 0, axis=1), pos, 0, axis=0)
        V = np.insert(np.insert(self.V, s, 0, axis=1), pos, 0, axis=0)
        C = np.insert(self.C, s, 0, axis=0)
        self.kinds.insert(pos, kind)
        ns = U.shape[1]
        U[pos] = (self.rng.random(ns) < 0.3).astype(np.uint8)
        V[pos] = (self.rng.random(ns) < 0.3).astype(np.uint8)
        self._alloc(U=U, V=V, C=C)

    def removal_costs(self) -> list:
        out = []
        for i in range(len(self.kinds)):
            st = _State.__new__(_State)
            st.__dict__.update({k: v for k, v in self.__dict__.items()})
            st.kinds = list(self.kinds)
            st.remove_gate(i)
            out.append(st.cost())
        return out

    def circuit(self) -> Circuit:
        N = len(self.kinds)
        gates = [(tuple(int(x) for x in np.nonzero(self.U[i])[0]),
                  tuple(int(x) for x in np.nonzero(self.V[i])[0])) for i in range(N)]
        outs = [tuple(int(x) for x in np.nonzero(self.C[:, j])[0]) for j in range(self.m)]
        return Circuit(self.n, gates, outs, list(self.kinds))

    def prune_dead(self) -> None:
        """Drop gates whose value is identically 0 or that nothing reads or outputs."""

        changed = True
        while changed:
            changed = False
            for i in range(len(self.kinds) - 1, -1, -1):
                s = 1 + self.n + i
                zero = not self.vals[s].any()
                used = self.C[s].any() or self.U[:, s].any() or self.V[:, s].any()
                if zero or not used:
                    if zero:
                        self.U[:, s] = 0
                        self.V[:, s] = 0
                        self.C[s] = 0
                    self.remove_gate(i)
                    changed = True
                    break


def initial_kinds(cls: str, N: int, W: int, pool: int | None = None, split=None) -> list:
    if cls == "chained":
        return ["g"] * N
    if cls == "pool":
        K = min(W, N if pool is None else pool)
        return ["p"] * K + ["q"] * max(0, N - K)
    if cls == "twopool":
        ka, kb = split
        return ["a"] * ka + ["b"] * kb + ["t"] * max(0, N - ka - kb)
    raise ValueError(cls)


def local_search(F, n: int, cls: str, W: int, *, n_start: int, budget_s: float, seed: int = 0,
                 hi_bits: int = 0, pool: int | None = None, split=None, sweep_iters: int = 200_000,
                 t0: float = 3.0, t1: float = 0.3, pc_frac: float = 0.35, grow: float = 1.25,
                 init: "Circuit | None" = None, log=None) -> dict:
    """Descent on N: anneal to 0 wrong entries, record, remove the cheapest gate, repeat.

    Returns ``{"best": Circuit|None, "best_n": int|None, "trace": [...]}``; every recorded
    circuit passes :func:`verify` (checked here) and the class width bound.
    """

    rng = np.random.default_rng(seed)
    t_start = time.time()
    best, best_n, trace = None, None, []
    if init is not None:
        assert verify(init, F)["ok"]
        best, best_n = init, init.num_ands
        trace.append((0.0, best_n, peak_live(init)))
        st = _from_circuit(init, F, W, hi_bits, rng)
        rc = st.removal_costs()
        st.remove_gate(int(np.argmin(np.array(rc) + rng.random(len(rc)) * 0.5)))
    else:
        kinds = initial_kinds(cls, n_start, W, pool, split)
        st = _State(F, n, kinds, W, hi_bits, rng)
    fails = 0
    k = 0
    removable = {"chained": "g", "pool": "pq", "twopool": "abt"}[cls]
    while time.time() - t_start < budget_s:
        k += 1
        c = st.anneal(sweep_iters, t0, t1, pc_frac, seed * 100003 + k)
        if c > 0:
            st.resolve_outputs()
            c = st.cost()
        if c == 0:
            st.prune_dead()
            circ = st.circuit()
            v = verify(circ, F)
            assert v["ok"], "search produced an invalid circuit"
            if best is None or circ.num_ands < best_n:
                best, best_n = circ, circ.num_ands
                trace.append((round(time.time() - t_start, 1), best_n, v["peak_live"]))
                if log:
                    log(f"  [{cls}] N={best_n} peak={v['peak_live']} t={time.time()-t_start:.0f}s")
            fails = 0
            # remove the gate whose removal hurts least (pool/twopool: keep class limits)
            rc = st.removal_costs()
            order = np.argsort(np.array(rc) + rng.random(len(rc)) * 0.5)
            st.remove_gate(int(order[0]))
            continue
        fails += 1
        if fails >= 6:  # stuck: grow (only when nothing found yet) or reheat from the best
            fails = 0
            if best is None:
                extra = max(1, int(len(st.kinds) * (grow - 1)))
                for _ in range(extra):
                    kind = "g" if cls == "chained" else ("q" if cls == "pool" else "t")
                    st.add_gate(kind)
            else:
                # restart from best minus one gate, randomized
                st = _from_circuit(best, F, W, hi_bits, rng)
                rc = st.removal_costs()
                order = np.argsort(np.array(rc) + rng.random(len(rc)) * 3.0)
                st.remove_gate(int(order[0]))
    return {"best": best, "best_n": best_n, "trace": trace, "seconds": round(time.time() - t_start, 1)}


def _from_circuit(c: Circuit, F, W, hi_bits, rng) -> _State:
    F = np.asarray(F, dtype=np.uint8)
    tmp = _State(F, c.n, list(c.kinds), W, hi_bits, rng)
    N = len(c.kinds)
    ns = 1 + c.n + N
    U = np.zeros((N, ns), np.uint8)
    V = np.zeros((N, ns), np.uint8)
    C = np.zeros((ns, F.shape[1]), np.uint8)
    for i, (u, v) in enumerate(c.gates):
        U[i, list(u)] = 1
        V[i, list(v)] = 1
    for j, o in enumerate(c.outs):
        C[list(o), j] = 1
    tmp._alloc(U=U, V=V, C=C)
    return tmp


# --------------------------------------------------------------------------------------------
# Linear-solve constructor (scalable baseline for the pool / two-pool classes)
# --------------------------------------------------------------------------------------------


def _row_ints(vals_bool) -> list:
    """(R, k) bool -> k Python ints (row r = bit r)."""

    R = vals_bool.shape[0]
    w = (1 << np.arange(R, dtype=object))
    return [int((w * vals_bool[:, i].astype(object)).sum()) for i in range(vals_bool.shape[1])]


class _Span:
    """Incremental GF(2) span of atoms (Python ints) with combination tracking."""

    def __init__(self):
        self.piv = {}
        self.n_atoms = 0

    def add(self, v: int) -> bool:
        comb = 1 << self.n_atoms
        self.n_atoms += 1
        while v:
            h = v.bit_length() - 1
            if h in self.piv:
                pv, pc = self.piv[h]
                v ^= pv
                comb ^= pc
            else:
                self.piv[h] = (v, comb)
                return True
        return False

    def express(self, t: int):
        comb = 0
        while t:
            h = t.bit_length() - 1
            if h not in self.piv:
                return None
            pv, pc = self.piv[h]
            t ^= pv
            comb ^= pc
        return comb

    def copy(self) -> "_Span":
        c = _Span()
        c.piv = dict(self.piv)
        c.n_atoms = self.n_atoms
        return c


def _monomial_pool(bits: list, K: int, sig_of_bit: dict, first_sig: int) -> list:
    """Up to K monomial-cache gates over ``bits`` (size >= 2, smallest first, chained):
    ``[(u_sigs, v_sigs)]``; gate for monomial M = (monomial M - top) AND (top bit)."""

    from itertools import combinations

    gates, where = [], {}
    for size in range(2, len(bits) + 1):
        for combo in combinations(bits, size):
            if len(gates) >= K:
                return gates
            rest, top = combo[:-1], combo[-1]
            a = sig_of_bit[rest[0]] if len(rest) == 1 else where[rest]
            where[combo] = first_sig + len(gates)
            gates.append(((a,), (sig_of_bit[top],)))
    return gates


@njit(cache=True)
def _bil_search(Hw, ZU, VB, sf, N):
    """Enumerate v in span(VB) (Gray code); return (gray, ucomb) with H((Z u) & (Z v)) = sf."""

    K = ZU.shape[0]
    t = VB.shape[0]
    wd = ZU.shape[1]
    zv = np.zeros(wd, np.uint64)
    pv = np.zeros(64, np.uint64)
    pc = np.zeros(64, np.uint64)
    one = np.uint64(1)
    for g in range(1, 1 << t):
        b = 0
        while not (g >> b) & 1:
            b += 1
        for w in range(wd):
            zv[w] ^= VB[b, w]
        for i in range(64):
            pv[i] = 0
        for k in range(K):
            col = np.uint64(0)
            for i in range(N):
                par = 0
                for w in range(wd):
                    par += _pc(Hw[i, w] & ZU[k, w] & zv[w])
                if par & 1:
                    col |= one << np.uint64(i)
            comb = one << np.uint64(k)
            while col != 0:
                h = 63
                while not (col >> np.uint64(h)) & one:
                    h -= 1
                if pv[h] != 0:
                    col ^= pv[h]
                    comb ^= pc[h]
                else:
                    pv[h] = col
                    pc[h] = comb
                    break
        x = sf
        comb = np.uint64(0)
        ok = True
        while x != 0:
            h = 63
            while not (x >> np.uint64(h)) & one:
                h -= 1
            if pv[h] == 0:
                ok = False
                break
            x ^= pv[h]
            comb ^= pc[h]
        if ok:
            return g ^ (g >> 1), np.int64(comb)
    return -1, np.int64(-1)


def _int_words(x: int, wd: int) -> np.ndarray:
    return np.array([(x >> (64 * w)) & ((1 << 64) - 1) for w in range(wd)], dtype=np.uint64)


def _bilinear_last(base_vecs: list, f: int, R: int, u_side: list, v_side: list, sig_ints: list,
                   t: int, rng):
    """One product (u, v) with (Z u)(Z v) in f + span(base): v from a random t-dim subspace of
    the v-side forms (exhaustive), u solved.  ``None`` if not found."""

    from vqcc.dfthcsos_cploader import nullspace

    rows = np.array([[(b >> r) & 1 for r in range(R)] for b in base_vecs], dtype=np.uint8)
    H = nullspace(rows)  # (R - rank) x R: y in span(base) iff H y = 0
    N = H.shape[0]
    if N > 63 or N == 0:
        return None
    wd = (R + 63) // 64
    Hw = np.stack([_pack(H[i]) for i in range(N)])
    fb = np.array([(f >> r) & 1 for r in range(R)], dtype=np.uint8)
    synd = (H.astype(np.int64) @ fb.astype(np.int64)) % 2
    sf = np.uint64(sum(int(synd[i]) << i for i in range(N)))
    ZU = np.stack([_int_words(sig_ints[s], wd) for s in u_side])
    vs = [s for s in v_side if s != 0]
    t = min(t, len(vs))
    forms = []
    for _ in range(t):
        fm = tuple(x for x in vs if rng.random() < 0.5) or (vs[int(rng.integers(len(vs)))],)
        forms.append(fm)
    VB = np.stack([_int_words(_xor_sigs(sig_ints, fm), wd) for fm in forms])
    g, comb = _bil_search(Hw, ZU, VB, sf, N)
    if g < 0:
        return None
    v_set = set()
    for i in range(t):
        if g >> i & 1:
            v_set ^= set(forms[i])
    u_form = tuple(sorted(u_side[k] for k in range(len(u_side)) if int(comb) >> k & 1))
    v_form = tuple(sorted(v_set))
    if not u_form or not v_form:
        return None
    return u_form, v_form


def _gf2_in_span_fast(cols: list, target: int, N: int) -> bool:
    """Is ``target`` (an ``N``-bit Python int) in the GF(2) span of ``cols``?  Arbitrary width
    (Python ints, no 63-bit cap); list-indexed pivots, no combination tracking."""

    piv = [0] * N
    for v in cols:
        while v:
            h = v.bit_length() - 1
            p = piv[h]
            if p:
                v ^= p
            else:
                piv[h] = v
                break
    t = target
    while t:
        p = piv[t.bit_length() - 1]
        if not p:
            return False
        t ^= p
    return True


def _gf2_solve_mask(cols: list, target: int):
    """Bitmask ``m`` over ``cols`` with XOR of ``cols[i]`` (bit ``i`` of ``m``) == ``target``;
    ``None`` if ``target`` is not in the span.  Call only after :func:`_gf2_in_span_fast`."""

    piv = {}
    for i, v in enumerate(cols):
        comb = 1 << i
        while v:
            h = v.bit_length() - 1
            if h in piv:
                pv, pc = piv[h]
                v ^= pv
                comb ^= pc
            else:
                piv[h] = (v, comb)
                break
    t, comb = target, 0
    while t:
        h = t.bit_length() - 1
        if h not in piv:
            return None
        pv, pc = piv[h]
        t ^= pv
        comb ^= pc
    return comb


def _int_bits(x: int, nbytes: int, n: int) -> np.ndarray:
    return np.unpackbits(np.frombuffer(x.to_bytes(nbytes, "little"), dtype=np.uint8),
                         bitorder="little")[:n]


def _bilinear_last_fast(base_vecs: list, f_int: int, R: int, u_side: list, v_side: list,
                        sig_ints: list, max_tries: int, rng):
    """One product (u, v) with (Z u)(Z v) in f + span(base), arbitrary width (no 63-bit cap).

    Syndromes ``H y`` (``H`` = nullspace of ``base``, ``N`` rows) of ``Z u_k & Z v`` are linear in
    ``u`` and in ``v``; ``v`` runs through a Gray-coded random ``t``-dim subspace of the v-side
    forms (``M[b][k]`` cached, ``cur[k]`` updated incrementally) and ``u`` is solved by GF(2)
    elimination.  ``None`` if not found within ``max_tries`` Gray steps."""

    from vqcc.dfthcsos_cploader import nullspace

    nb = (R + 7) // 8
    rows = (np.array([_int_bits(b, nb, R) for b in base_vecs], dtype=np.uint8)
            if base_vecs else np.zeros((0, R), dtype=np.uint8))
    H = nullspace(rows)  # (R - rank) x R: y in span(base) iff H y = 0
    N = H.shape[0]
    if N <= 0:
        return None
    Ht = H.T.astype(np.int32)

    def synd(ints: list) -> list:
        Y = np.array([_int_bits(y, nb, R) for y in ints], dtype=np.int32)
        S = ((Y @ Ht) & 1).astype(np.uint8)
        return [int.from_bytes(np.packbits(S[i], bitorder="little").tobytes(), "little")
                for i in range(S.shape[0])]

    sf = synd([f_int])[0]
    if sf == 0:
        return None
    vs = [s for s in v_side if s != 0]
    if not vs:
        return None
    t = min(len(vs), max(1, (max_tries - 1).bit_length()))
    forms, v_ints = [], []
    for _ in range(t):
        fm = tuple(x for x in vs if rng.random() < 0.5) or (vs[int(rng.integers(len(vs)))],)
        forms.append(fm)
        v_ints.append(_xor_sigs(sig_ints, fm))
    nu = len(u_side)
    zu = [sig_ints[s] for s in u_side]
    flat = synd([zu[k] & v_ints[b] for b in range(t) for k in range(nu)])
    M = [flat[b * nu:(b + 1) * nu] for b in range(t)]
    cur = [0] * nu
    for step in range(1, min((1 << t) - 1, max_tries) + 1):
        bit = (step & -step).bit_length() - 1
        mb = M[bit]
        for k in range(nu):
            cur[k] ^= mb[k]
        if _gf2_in_span_fast(cur, sf, N):
            mask = _gf2_solve_mask(cur, sf)
            if mask is None:
                continue
            g = step ^ (step >> 1)
            v_set = set()
            for i in range(t):
                if g >> i & 1:
                    v_set ^= set(forms[i])
            u_form = tuple(sorted(u_side[k] for k in range(nu) if mask >> k & 1))
            v_form = tuple(sorted(v_set))
            if u_form and v_form:
                return u_form, v_form
    return None


def _xor_sigs(sig_ints: list, form) -> int:
    z = 0
    for s in form:
        z ^= sig_ints[s]
    return z


def linear_construct(F, n: int, cls: str, W: int, *, K: int | None = None, split=None,
                     hi_bits: int = 0, pool_kind: str = "mono", rng=None, order=None,
                     bilinear_t: int = 0, bilinear_d: int = 0) -> Circuit:
    """Valid circuit: pool (``K`` gates, or two pools ``split``), then products with a random
    v-form and the u-form solved exactly over GF(2), output by output; every product of an
    earlier output is a free signal for later outputs.  ~S unknowns per product (scalable,
    no bilinear search).  ``bilinear_t > 0``: the LAST product of each output is found by an
    exhaustive search of v over a random ``t``-dim subspace (``2^t`` linear solves), so it can
    absorb ~``S + t`` constraints instead of ``S`` (non-scalable probe of bilinear gains).
    ``bilinear_d > 0`` (scalable, arbitrary width): when the remaining deficit (constraints left
    minus the expected gain of one more random product) is in ``[1, bilinear_d]``, the last product
    is searched with :func:`_bilinear_last_fast` (<= ``2^(d+2)`` Gray steps PER SEARCH CALL; the
    search may run several times per output, e.g. once per deficit level, not once per output).
    ``0`` = off, and then the output (and RNG use) is identical to the plain construction.
    ``bilinear_d`` must lie in ``[0, MAX_BILINEAR_D]``."""

    if bilinear_d < 0:
        raise ValueError("bilinear_d must be >= 0")
    if bilinear_d > MAX_BILINEAR_D:
        raise ValueError(f"bilinear_d must be <= {MAX_BILINEAR_D}")
    rng = np.random.default_rng(0) if rng is None else rng
    F = np.asarray(F, dtype=np.uint8)
    R, m = F.shape
    lo = list(range(n - hi_bits))
    hi = list(range(n - hi_bits, n))
    sig_of_bit = {k: 1 + k for k in range(n)}
    gates, kinds = [], []
    swapped = False
    if cls == "pool":
        K = W if K is None else K
        if pool_kind == "mono":
            gates = _monomial_pool(list(range(n)), K, sig_of_bit, 1 + n)
        else:
            for i in range(K):
                avail = list(range(1, 1 + n + i))
                u = tuple(s for s in avail if rng.random() < 0.5) or (avail[0],)
                v = tuple(s for s in avail if rng.random() < 0.5) or (avail[-1],)
                gates.append((u, v))
        kinds = ["p"] * len(gates)
        u_side = v_side = list(range(0, 1 + n + len(gates)))
    elif cls == "twopool":
        ka, kb = split
        ga = _monomial_pool(hi, ka, sig_of_bit, 1 + n)
        gb = _monomial_pool(lo, kb, sig_of_bit, 1 + n + len(ga))
        gates = ga + gb
        kinds = ["a"] * len(ga) + ["b"] * len(gb)
        u_side = [0] + [1 + k for k in hi] + list(range(1 + n, 1 + n + len(ga)))
        v_side = [0] + [1 + k for k in lo] + list(range(1 + n + len(ga), 1 + n + len(gates)))
        swapped = len(u_side) > len(v_side)
        if swapped:  # solve on the larger side (gate stored as (hi form, lo form))
            u_side, v_side = v_side, u_side
    else:
        raise ValueError(cls)
    circ = Circuit(n, list(gates), [() for _ in range(m)], list(kinds))
    vals = signal_values(circ, R)
    sig_ints = _row_ints(vals)
    Z_u = [sig_ints[s] for s in u_side]
    f_ints = _row_ints(F.astype(bool))
    order = list(range(m)) if order is None else list(order)
    outs = [()] * m
    prod_kind = "q" if cls == "pool" else "t"
    for j in order:
        if f_ints[j] == 0:
            continue
        base = _Span()
        for x in sig_ints:
            base.add(x)
        atoms = list(range(len(sig_ints)))  # atom index -> signal index or (p, k)
        comb = base.express(f_ints[j])
        new = []
        bil = None
        while comb is None:
            if len(new) > 2 * R:
                raise RuntimeError("span saturated: this class cannot express the table")
            remaining = R - len(base.piv)
            if bilinear_t and remaining <= len(u_side) + bilinear_t - 4:
                cur = [pv for pv, _ in base.piv.values()]
                bil = _bilinear_last(cur, f_ints[j], R, u_side, v_side, sig_ints, bilinear_t, rng)
                if bil is not None:
                    yb = _xor_sigs(sig_ints, bil[0]) & _xor_sigs(sig_ints, bil[1])
                    comb = base.express(f_ints[j] ^ yb)
                    assert comb is not None
                    break
            if bilinear_d > 0:
                exp_gain = max(1, len(u_side) - 2 - len(new))
                deficit = remaining - exp_gain
                if 1 <= deficit <= bilinear_d:
                    cur = [pv for pv, _ in base.piv.values()]
                    max_tries = min(1 << (deficit + 3), 1 << (bilinear_d + 2))
                    bil = _bilinear_last_fast(cur, f_ints[j], R, u_side, v_side, sig_ints,
                                              max_tries, rng)
                    if bil is not None:
                        yb = _xor_sigs(sig_ints, bil[0]) & _xor_sigs(sig_ints, bil[1])
                        comb = base.express(f_ints[j] ^ yb)
                        assert comb is not None
                        break
            v_form = tuple(s for s in v_side if rng.random() < 0.5 and s != 0) or (v_side[-1],)
            zv = 0
            for s in v_form:
                zv ^= sig_ints[s]
            p = len(new)
            new.append(v_form)
            for k, s in enumerate(u_side):
                base.add(sig_ints[s] & zv)
                atoms.append((p, s))
            comb = base.express(f_ints[j])
        used_sigs = [atoms[i] for i in range(len(atoms)) if comb >> i & 1 and isinstance(atoms[i], int)]
        prods = {}
        for i in range(len(atoms)):
            if comb >> i & 1 and isinstance(atoms[i], tuple):
                p, s = atoms[i]
                prods.setdefault(p, []).append(s)
        out_sigs = set(used_sigs)
        if bil is not None:
            prods[len(new)] = list(bil[0])
            new.append(bil[1])
        for p in sorted(prods):
            u_form = tuple(sorted(prods[p]))
            v_form = new[p]
            g = (u_form, v_form) if not swapped else (v_form, u_form)
            circ.gates.append(g)
            circ.kinds.append(prod_kind)
            idx = len(circ.gates) - 1 + 1 + n
            zu = 0
            for s in u_form:
                zu ^= sig_ints[s]
            zv = 0
            for s in v_form:
                zv ^= sig_ints[s]
            sig_ints.append(zu & zv)
            out_sigs ^= {idx}
        outs[j] = tuple(sorted(out_sigs))
    circ.outs = outs
    return circ


# --------------------------------------------------------------------------------------------
# Exact synthesis (SAT)
# --------------------------------------------------------------------------------------------


def _xor_def(cl, vp, lits):
    """Return a literal equal to XOR(lits) (Tseitin chain); ``None`` for the empty XOR (= 0)."""

    if not lits:
        return None
    acc = lits[0]
    for b in lits[1:]:
        z = vp.id()
        cl += [[-z, acc, b], [-z, -acc, -b], [z, -acc, b], [z, acc, -b]]
        acc = z
    return acc


def _and_def(cl, vp, a, b):
    z = vp.id()
    cl += [[-z, a], [-z, b], [z, -a, -b]]
    return z


def sat_min_ands(F, n: int, P: int, timeout_s: float, solver: str = "cadical195"):
    """Chained AND circuit with exactly ``P`` gates (no width cap) loading ``F``?

    Returns ``("SAT", Circuit)``, ``("UNSAT", None)`` or ``("TIMEOUT", None)``.  Only light
    symmetry breaking: gate forms have no constant term (WLOG, see module doc) and are non-zero
    (so a spare gate is a harmless dummy and feasibility is monotone in ``P``).
    """

    from pysat.formula import IDPool

    F = np.asarray(F, dtype=np.uint8)
    R, m = F.shape
    vp = IDPool()
    cl = []
    nsig = 1 + n + P
    a = [[vp.id() for _ in range(1 + n + p)] for p in range(P)]  # index by signal (0 unused)
    b = [[vp.id() for _ in range(1 + n + p)] for p in range(P)]
    cvar = [[vp.id() for _ in range(nsig)] for _ in range(m)]
    y = [[vp.id() for _ in range(R)] for _ in range(P)]
    for p in range(P):
        cl.append([-a[p][0]])
        cl.append([-b[p][0]])
        cl.append(a[p][1:])  # non-zero forms
        cl.append(b[p][1:])

    def sig_terms(sel, upto, r):
        """literals whose XOR is the form ``sel`` evaluated on row r (signals 1..upto-1)."""

        lits = []
        for k in range(1, 1 + n):
            if (r >> (k - 1)) & 1:
                lits.append(sel[k])
        for q in range(upto - 1 - n):
            lits.append(_and_def(cl, vp, sel[1 + n + q], y[q][r]))
        return lits

    for p in range(P):
        for r in range(R):
            uu = _xor_def(cl, vp, sig_terms(a[p], 1 + n + p, r))
            vv = _xor_def(cl, vp, sig_terms(b[p], 1 + n + p, r))
            yy = y[p][r]
            if uu is None or vv is None:
                cl.append([-yy])
                continue
            cl += [[-yy, uu], [-yy, vv], [yy, -uu, -vv]]
    for j in range(m):
        for r in range(R):
            lits = [cvar[j][0]] + sig_terms(cvar[j], nsig, r)
            z = _xor_def(cl, vp, lits)
            cl.append([z] if F[r, j] else [-z])
    status, model = _solve_forked(cl, solver, timeout_s)
    if status != "SAT":
        return status, None
    model = set(x for x in model if x > 0)
    gates = [(tuple(k for k in range(1 + n + p) if a[p][k] in model),
              tuple(k for k in range(1 + n + p) if b[p][k] in model)) for p in range(P)]
    outs = [tuple(k for k in range(nsig) if cvar[j][k] in model) for j in range(m)]
    return "SAT", Circuit(n, gates, outs, ["g"] * P)


def _solve_forked(clauses, solver: str, timeout_s: float):
    """Solve in a forked child, killed at the timeout (pysat's CaDiCaL cannot be interrupted)."""

    import multiprocessing as mp

    ctx = mp.get_context("fork")
    rd, wr = ctx.Pipe(duplex=False)

    def work(conn):
        from pysat.solvers import Solver

        with Solver(name=solver, bootstrap_with=clauses) as s:
            r = s.solve()
            conn.send((bool(r), s.get_model() if r else None))

    proc = ctx.Process(target=work, args=(wr,))
    proc.start()
    wr.close()
    if rd.poll(timeout_s):
        r, model = rd.recv()
        proc.join()
        return ("SAT" if r else "UNSAT"), model
    proc.kill()
    proc.join()
    return "TIMEOUT", None


def sat_minimize(F, n: int, timeout_s: float, p_lo: int = 0, p_hi: int = 64, log=None) -> dict:
    """Ascending ``P``: first SAT ``P*``; optimum proven iff ``P*-1`` was UNSAT."""

    F = np.asarray(F, dtype=np.uint8)
    last, hist = None, []
    for P in range(p_lo, p_hi + 1):
        t0 = time.time()
        st, circ = sat_min_ands(F, n, P, timeout_s)
        hist.append((P, st, round(time.time() - t0, 1)))
        if log:
            log(f"  [sat] P={P} {st} {time.time()-t0:.1f}s")
        if st == "SAT":
            v = verify(circ, F)
            assert v["ok"], "SAT model does not verify"
            return {"P": P, "proven": last == "UNSAT" or P == 0, "circuit": circ, "hist": hist}
        last = st
    return {"P": None, "proven": False, "circuit": None, "hist": hist}


def sat_descend(F, n: int, p_start: int, timeout_s: float, step: int = 2, log=None) -> dict:
    """SAT as a heuristic for larger instances: from ``p_start`` downwards while SAT within the
    time-out (smallest SAT found; ``proven`` iff the next smaller P was UNSAT)."""

    best, hist, P, unsat = None, [], p_start, set()
    while P >= 0 and P not in unsat:
        t0 = time.time()
        st, circ = sat_min_ands(F, n, P, timeout_s)
        hist.append((P, st, round(time.time() - t0, 1)))
        if log:
            log(f"  [sat-desc] P={P} {st} {time.time()-t0:.1f}s")
        if st == "SAT":
            assert verify(circ, F)["ok"], "SAT model does not verify"
            best = circ
            P -= step
            continue
        if st == "UNSAT":
            unsat.add(P)
        if st == "UNSAT" and step > 1 and best is not None:
            P += step - 1  # refine between the UNSAT P and the best SAT
            step = 1
            continue
        break
    proven = best is not None and any(h[0] == best.num_ands - 1 and h[1] == "UNSAT" for h in hist)
    return {"P": best.num_ands if best else None, "circuit": best, "proven": proven, "hist": hist}


__all__ = ["Circuit", "verify", "peak_live", "signal_values", "lower_bounds", "entropy_bits",
           "class_masks", "local_search", "linear_construct", "sat_min_ands", "sat_minimize", "sat_descend", "table_bits"]
