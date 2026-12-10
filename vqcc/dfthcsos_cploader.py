"""Cached-product ANGLE loader for dfthcsos (spike): low-monomial cache + rank-shared products.

Original construction (written for this repository; no competition sample or third-party code).

The ``n``-bit address is split as ``a = (h, l)``: ``l`` the low ``b`` bits, ``h`` the high
``a = n - b`` bits.  The circuit

1. computes a **low cache**: every monomial ``prod_{i in S} l_i`` with ``|S| >= 2`` into a clean
   ancilla (one AND each, built from the monomial of ``S`` minus its top bit).  With the cache,
   *every* Boolean function ``g(l)`` of the low bits is a GF(2) linear combination of available
   signals (cache qubits, low selection bits, the constant), so ``g`` can be formed in place on a
   pivot signal with CNOTs (plus an ``X`` for the constant) and undone afterwards: free.
2. walks a binary tree over the high bits (most significant first).  A node at depth ``d`` is the
   event "the top ``d`` high bits equal a prefix"; its control is a selection bit (depth 1) or a
   holder ancilla built with the sibling trick (one AND per split, the right child is a CNOT away
   from the left child, cleared by ``HMR`` plus a conditioned ``CZ``).  The root has no control.
3. loads, under a node control ``c``, *products* ``c AND g(l)`` XOR-ed into a subset of the word
   bits (one ``CCX`` onto one target bit, CNOT-conjugated onto the others: one Toffoli, no
   ancilla).  A product whose ``g`` is the constant 1, or one at a control-free node, is a pure
   CNOT fan-out: zero Toffolis.

The data of leaf ``h`` is the matrix ``F_h`` (valid low rows x word bits).  A leaf alone needs
``rank(F_h)`` products (``F_h = G C`` over GF(2), ``G``'s columns are the functions ``g``).  A
product placed at an internal node adds the same rank-1 matrix ``beta c^T`` to every leaf below
it; :func:`plan` chooses such shared terms greedily, top-down, with ``beta`` in the intersection of
the leaves' column spaces and ``c`` chosen so that each leaf's rank drops by one (a rank-1 update
``R + R x c^T`` with ``c.x = 1`` is singular), and keeps a term only when it saves more Toffolis
than it costs.  The leaves then take their residual ranks.

Workspace is returned to ``|0>`` only by measurement-based uncomputation (``HMR`` plus ``CZ``
conditioned on the outcome); the selection register is never measured and is restored after
every in-place linear form.  No ``Z_POW``.

Cost of one pass: ``cache (2^b - b - 1) + splits (<= 2^a - 1) + shared terms + sum of residual
leaf ranks``; width ``n + J*brot + cache + holders (<= a - 1)``.  :func:`bounds` gives the counting
model and lower bounds used to choose ``b`` (see ``scripts/dfthcsos_cploader_spike.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil, log2

import numpy as np

from vqcc import dfthcsos_qrom as qrom

QUBIT_CAP = 128


# --------------------------------------------------------------------------------------------
# GF(2) linear algebra on small uint8 matrices
# --------------------------------------------------------------------------------------------


def rref(m):
    """Row-reduced echelon form over GF(2): ``(E, pivots)``; ``E[:len(pivots)]`` is the basis."""

    e = (np.asarray(m, dtype=np.uint8) & 1).copy()
    rows, cols = e.shape
    piv: list[int] = []
    r = 0
    for c in range(cols):
        if r == rows:
            break
        nz = np.nonzero(e[r:, c])[0]
        if nz.size == 0:
            continue
        k = r + nz[0]
        if k != r:
            e[[r, k]] = e[[k, r]]
        hit = np.nonzero(e[:, c])[0]
        hit = hit[hit != r]
        if hit.size:
            e[hit] ^= e[r]
        piv.append(c)
        r += 1
    return e, piv


def rank(m) -> int:
    m = np.asarray(m)
    if m.size == 0:
        return 0
    return len(rref(m)[1])


def nullspace(m):
    """Basis (rows) of ``{x : m x = 0}``."""

    m = np.asarray(m, dtype=np.uint8)
    cols = m.shape[1]
    if m.shape[0] == 0:
        return np.eye(cols, dtype=np.uint8)
    e, piv = rref(m)
    free = [c for c in range(cols) if c not in set(piv)]
    out = np.zeros((len(free), cols), dtype=np.uint8)
    for i, f in enumerate(free):
        out[i, f] = 1
        for r, p in enumerate(piv):
            out[i, p] = e[r, f]
    return out


def solve(m, b):
    """A particular ``x`` with ``m x = b`` (``None`` if inconsistent)."""

    m = np.asarray(m, dtype=np.uint8)
    b = np.asarray(b, dtype=np.uint8).reshape(-1, 1)
    e, piv = rref(np.concatenate([m, b], axis=1))
    cols = m.shape[1]
    if cols in piv:
        return None
    x = np.zeros(cols, dtype=np.uint8)
    for r, p in enumerate(piv):
        x[p] = e[r, cols]
    return x


def cr_decompose(m):
    """``m = G @ C`` (mod 2) with ``G = m[:, pivots]`` (``rank`` columns)."""

    e, piv = rref(m)
    return m[:, piv].copy(), e[: len(piv)].copy()


def anf(values) -> list[int]:
    """Algebraic normal form of a function on ``2^b`` points: the set of monomial masks."""

    v = (np.asarray(values, dtype=np.uint8) & 1).copy()
    size = v.size
    step = 1
    while step < size:
        for i in range(size):
            if i & step:
                v[i] ^= v[i ^ step]
        step <<= 1
    return [int(s) for s in np.nonzero(v)[0]]


# --------------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------------


def table_bits(table, brot: int):
    """``(L, J*brot)`` uint8 bit matrix: column ``j*brot + k`` is bit ``k`` of word ``j``."""

    t = np.asarray(table, dtype=np.int64)
    bits = (t[:, :, None] >> np.arange(brot)) & 1
    return bits.reshape(t.shape[0], -1).astype(np.uint8)


# --------------------------------------------------------------------------------------------
# Plan
# --------------------------------------------------------------------------------------------


@dataclass
class Term:
    """``ctl AND g(l)`` XOR-ed into the word bits ``outs``; ``g`` given by its ANF masks."""

    anf: list
    outs: list

    @property
    def free(self) -> bool:
        return self.anf == [0]


@dataclass
class CpPlan:
    n: int
    b: int
    m: int
    num_addresses: int
    node_terms: dict = field(default_factory=dict)  # (depth, prefix) -> [Term]
    leaf_terms: dict = field(default_factory=dict)  # h -> [Term]
    stats: dict = field(default_factory=dict)

    @property
    def a(self) -> int:
        return self.n - self.b


def _valid(h: int, b: int, num_addresses: int) -> int:
    return max(0, min(1 << b, num_addresses - (h << b)))


def _leaves(d: int, p: int, a: int, b: int, num_addresses: int) -> list[int]:
    lo, hi = p << (a - d), (p + 1) << (a - d)
    return [h for h in range(lo, hi) if _valid(h, b, num_addresses) > 0]


def _node_has_ctl(d: int, p: int, a: int, b: int, num_addresses: int) -> bool:
    """Whether the walk reaches node ``(d, p)`` with a control (some ancestor split happened)."""

    for dd in range(d):
        parent = p >> (d - dd)
        right = (parent << 1) | 1
        if _leaves(dd + 1, right, a, b, num_addresses):
            return True  # the split at depth dd introduced a literal
    return False


def _to_terms(G, C, b: int, rows: int, rng=None) -> list:
    terms = []
    for r in range(G.shape[1]):
        g = np.zeros(1 << b, dtype=np.uint8)
        g[:rows] = G[:, r]
        outs = [int(j) for j in np.nonzero(C[r])[0]]
        if outs:
            terms.append(Term(anf(g), outs))
    return terms


def _shared_step(res: dict, leaves: list, b: int, num_addresses: int, rng, tries: int = 4):
    """One shared rank-1 term for ``leaves``: ``(beta (2^b,), c (m,), gain)`` or ``None``."""

    full = 1 << b
    cons = []
    for h in leaves:
        r = res[h]
        v = r.shape[0]
        if v == 0:
            continue
        left = nullspace(r.T)  # rows y with y^T R = 0: beta|valid must be orthogonal to all
        if left.shape[0]:
            row = np.zeros((left.shape[0], full), dtype=np.uint8)
            row[:, :v] = left
            cons.append(row)
    space = nullspace(np.concatenate(cons, axis=0)) if cons else np.eye(full, dtype=np.uint8)
    if space.shape[0] == 0:
        return None
    m = next(iter(res.values())).shape[1]
    best = None
    cands = []
    ones = np.ones(full, dtype=np.uint8)
    # the constant function first (free under any control), then random members of the space
    if solve(space.T, ones) is not None:
        cands.append(ones)
    for _ in range(tries):
        coef = rng.integers(0, 2, space.shape[0]).astype(np.uint8)
        if not coef.any():
            coef[rng.integers(space.shape[0])] = 1
        cands.append((coef @ space) & 1)
    for beta in cands:
        # R + beta c^T = R (I + x c^T) with R x = beta loses one rank iff c.x = 1 and c is in
        # the row space of R (c orthogonal to ker R); otherwise the rank is unchanged
        blocks = []
        for h in leaves:
            r = res[h]
            v = r.shape[0]
            x = solve(r, beta[:v])
            if x is None or not x.any():
                continue
            ker = nullspace(r)
            rows = np.concatenate([x[None, :], ker], axis=0) if ker.size else x[None, :]
            rhs = np.zeros(rows.shape[0], dtype=np.uint8)
            rhs[0] = 1
            blocks.append((rows, rhs))
        if not blocks:
            continue
        c = None
        acc_rows = np.zeros((0, m), dtype=np.uint8)
        acc_rhs = np.zeros(0, dtype=np.uint8)
        for rows, rhs in blocks:  # greedy: satisfy as many leaves as possible
            t_rows = np.concatenate([acc_rows, rows], axis=0)
            t_rhs = np.concatenate([acc_rhs, rhs])
            trial = solve(t_rows, t_rhs)
            if trial is not None:
                acc_rows, acc_rhs, c = t_rows, t_rhs, trial
        if c is None or not c.any():
            continue
        gain = 0
        for h in leaves:
            r = res[h]
            v = r.shape[0]
            gain += rank(r) - rank(r ^ np.outer(beta[:v], c).astype(np.uint8))
        is_one = bool(beta.all())
        if best is None or (gain, is_one) > (best[2], best[3]):
            best = (beta, c, gain, is_one)
    return best


def plan(table, brot: int, b: int, sel_bits: int | None = None, *, share: bool = True,
         seed: int = 0, max_share_depth: int | None = None, tries: int = 4, passes: int = 1,
         order: str = "top") -> CpPlan:
    """Plan the cached-product loader of ``table`` (``(L, J)`` words of ``brot`` bits)."""

    bits = table_bits(table, brot)
    num_addresses, m = bits.shape
    n = qrom.selection_bits(num_addresses) if sel_bits is None else int(sel_bits)
    if not 0 <= b <= n:
        raise ValueError("b must lie in [0, n]")
    a = n - b
    rng = np.random.default_rng(seed)
    p = CpPlan(n=n, b=b, m=m, num_addresses=num_addresses)
    res = {}
    for h in range(1 << a):
        v = _valid(h, b, num_addresses)
        if v:
            res[h] = bits[h << b: (h << b) + v].copy()
    shared_cost = 0.0
    shared_terms = 0
    if share:
        top = a if max_share_depth is None else min(a, max_share_depth)
        depths = list(range(0, top + 1))
        if order == "bottom":
            depths = depths[::-1]
        sweep = [(d, pfx) for _ in range(passes) for d in depths for pfx in range(1 << d)]
        for d, pfx in sweep:
            if True:
                leaves = _leaves(d, pfx, a, b, num_addresses)
                if not leaves:
                    continue
                ctl = _node_has_ctl(d, pfx, a, b, num_addresses)
                terms = []
                while True:
                    step = _shared_step(res, leaves, b, num_addresses, rng, tries)
                    if step is None:
                        break
                    beta, c, gain, is_one = step
                    cost = 1 if (ctl and not is_one) else 0
                    if gain <= cost:
                        break
                    for h in leaves:
                        v = res[h].shape[0]
                        res[h] ^= np.outer(beta[:v], c).astype(np.uint8)
                    terms.append(Term(anf(beta), [int(j) for j in np.nonzero(c)[0]]))
                    shared_cost += cost
                    shared_terms += 1
                if terms:
                    p.node_terms.setdefault((d, pfx), []).extend(terms)
    leaf_cost = 0
    for h, r in res.items():
        G, C = cr_decompose(r)
        terms = _to_terms(G, C, b, r.shape[0])
        p.leaf_terms[h] = terms
        leaf_cost += sum(0 if t.free else 1 for t in terms)
    p.stats = {"shared_terms": shared_terms, "shared_toffoli": shared_cost,
               "leaf_toffoli": leaf_cost, "leaves": len(res)}
    return p


# --------------------------------------------------------------------------------------------
# Emission (counting or kickmix backend, emitter interface of vqcc.dfthcsos_qrom)
# --------------------------------------------------------------------------------------------


class _Emitter:
    def __init__(self, em, p: CpPlan, sel, targets) -> None:
        self.em, self.p, self.sel, self.targets = em, p, sel, targets
        self.cache: dict = {}  # monomial mask -> qubit

    def signal(self, mask: int):
        if mask & (mask - 1) == 0:
            return self.sel[mask.bit_length() - 1]
        return self.cache[mask]

    # -- low cache -----------------------------------------------------------------------
    def build_cache(self) -> None:
        em, b = self.em, self.p.b
        order = sorted((s for s in range(1, 1 << b) if s & (s - 1)), key=lambda s: (bin(s).count("1"), s))
        self.order = order
        for s in order:
            top = 1 << (s.bit_length() - 1)
            q = em.alloc()
            em.and_init(self.signal(s ^ top), self.signal(top), q)
            self.cache[s] = q

    def clear_cache(self) -> None:
        em = self.em
        for s in reversed(self.order):
            top = 1 << (s.bit_length() - 1)
            q = self.cache.pop(s)
            bit = em.hmr(q)
            em.push(bit)
            em.cz(self.signal(s ^ top), self.signal(top))
            em.pop()
            em.free_bit(bit)
            em.free(q)

    # -- products ------------------------------------------------------------------------
    def _fan(self, src, outs, ctl) -> None:
        """``targets[outs] ^= src`` (``ctl`` None) or ``^= ctl AND src``."""

        em, tg = self.em, self.targets
        if ctl is None:
            if getattr(em, "counting", False):
                return
            for o in outs:
                em.cx(src, tg[o])
            return
        t0 = tg[outs[0]]
        rest = [tg[o] for o in outs[1:]]
        if not getattr(em, "counting", False):
            for t in rest:
                em.cx(t0, t)
        em.ccx(ctl, src, t0)
        if not getattr(em, "counting", False):
            for t in rest:
                em.cx(t0, t)

    def term(self, t: Term, ctl) -> None:
        em = self.em
        if t.free:  # g == 1
            if ctl is None:
                if not getattr(em, "counting", False):
                    for o in t.outs:
                        em.x(self.targets[o])
                return
            if not getattr(em, "counting", False):
                for o in t.outs:
                    em.cx(ctl, self.targets[o])
            return
        masks = [s for s in t.anf if s]
        const = 0 in t.anf
        pivot = self.signal(masks[0])
        others = [self.signal(s) for s in masks[1:]]
        counting = getattr(em, "counting", False)
        if not counting:
            for q in others:
                em.cx(q, pivot)
            if const:
                em.x(pivot)
        self._fan(pivot, t.outs, ctl)
        if not counting:
            if const:
                em.x(pivot)
            for q in reversed(others):
                em.cx(q, pivot)

    # -- tree ----------------------------------------------------------------------------
    def visit(self, ctl, d: int, pfx: int) -> None:
        p = self.p
        a, b, L = p.a, p.b, p.num_addresses
        if not _leaves(d, pfx, a, b, L):
            return
        for t in p.node_terms.get((d, pfx), ()):
            self.term(t, ctl)
        if d == a:
            for t in p.leaf_terms.get(pfx, ()):
                self.term(t, ctl)
            return
        em = self.em
        bit = self.sel[b + (a - 1 - d)]
        left, right = 2 * pfx, 2 * pfx + 1
        if not _leaves(d + 1, right, a, b, L):
            self.visit(ctl, d + 1, left)
            return
        if ctl is None:
            em.x(bit)
            self.visit(bit, d + 1, left)
            em.x(bit)
            self.visit(bit, d + 1, right)
            return
        t = em.alloc()
        em.x(bit)
        em.and_init(ctl, bit, t)
        em.x(bit)
        self.visit(t, d + 1, left)
        em.cx(ctl, t)
        self.visit(t, d + 1, right)
        m = em.hmr(t)
        em.push(m)
        em.cz(ctl, bit)
        em.pop()
        em.free_bit(m)
        em.free(t)

    def run(self) -> None:
        self.build_cache()
        self.visit(None, 0, 0)
        self.clear_cache()


def emit(em, p: CpPlan, sel, targets) -> None:
    _Emitter(em, p, sel, targets).run()


def count(p: CpPlan) -> dict:
    """Exact Toffolis per pass and width of the planned loader (no kickmix)."""

    em = qrom._CountEmit()
    sel = [("s", i) for i in range(p.n)]
    targets = [("t", i) for i in range(p.m)]
    emit(em, p, sel, targets)
    return {"toffoli": em.toffoli, "ancilla": em.peak, "qubits": p.n + p.m + em.peak,
            "cache": (1 << p.b) - p.b - 1, **p.stats}


def build_circuit(table, brot: int, b: int, sel_bits: int | None = None, *, p: CpPlan | None = None,
                  **plan_kw):
    """The kickmix XOR oracle ``|a>|z> -> |a>|z XOR table[a]>`` (verifier register contract)."""

    import kickmix as km

    table = np.asarray(table, dtype=np.int64)
    if p is None:
        p = plan(table, brot, b, sel_bits, **plan_kw)
    builder = km.CircuitBuilder()
    selection = builder.create_quantum_register(p.n, qrom.SELECTION_REGISTER)
    words = [builder.create_quantum_register(brot, qrom.word_register(j))
             for j in range(table.shape[1])]
    sel = [selection[i] for i in range(p.n)]
    targets = [words[j][k] for j in range(table.shape[1]) for k in range(brot)]
    emit(qrom._KmEmit(builder), p, sel, targets)
    return builder.finish_circuit()


# --------------------------------------------------------------------------------------------
# Counting model and lower bounds
# --------------------------------------------------------------------------------------------


def bounds(num_addresses: int, j: int, brot: int, *, bits_per_row: float | None = None,
           qubit_cap: int = QUBIT_CAP, temps: int = 1) -> dict:
    """Counting model for a ``J``-word file (``m = J*brot`` output bits, ``L`` rows).

    * ``unary``: ``L - 2`` (the repository's unary QROM, any ``J`` within the cap).
    * ``slice_ub[b]``: the unshared cached-product loader with a full ``b``-bit low cache, generic
      (full-rank) data: ``cache + splits + sum_h min(rows_h, m)``; ``qubits`` its width.
    * ``tensor_lb``: two-disjoint-pool products ``(form over A high signals) AND (form over B low
      signals)`` (this bound covers the two-pool class only, not every non-chained design): a rank-``P`` decomposition is described by ``P (A + B + m)`` bits, so a generic
      table of ``H`` information bits needs ``P >= H / (A + B + m)``; the width cap gives
      ``A + B <= qubit_cap + 2 - m - temps`` (linear monomials are selection bits).  Plus the
      cache it needs (``A + B - n - 2`` ANDs at least).
    * ``chained_lb``: any AND circuit whose products read forms over at most ``Q`` live signals
      (``Q = qubit_cap - m``, every qubit but the targets): ``P (2 Q + m) >= H``.  This covers
      shared-pool non-chained bilinear designs too, and is not ruled out by the planner's results.
    Both bounds ignore free description bits (data-chosen cache contents, product placement) and
    so overstate by a few percent.
    ``H = L * bits_per_row`` (default ``m``: uniform random words).
    """

    m = j * brot
    n = qrom.selection_bits(num_addresses)
    h_bits = num_addresses * (m if bits_per_row is None else bits_per_row)
    out = {"J": j, "m": m, "unary": num_addresses - 2, "info_bits": h_bits}
    sl = {}
    for b in range(1, n + 1):
        a = n - b
        cache = (1 << b) - b - 1
        holders = max(0, a - 1)
        qubits = n + m + cache + holders
        leaves = ceil(num_addresses / (1 << b))
        rows_last = num_addresses - (leaves - 1) * (1 << b)
        prod = (leaves - 1) * min(1 << b, m) + min(rows_last, m)
        sl[b] = {"qubits": qubits, "toffoli": cache + (leaves - 1) + prod, "fits": qubits <= qubit_cap}
    out["slice_ub"] = sl
    ab = qubit_cap + 2 - m - temps
    if ab > 0 and ab * ab >= 4 * num_addresses:  # A*B must cover the rows
        p_lb = h_bits / (ab + m)
        out["tensor_lb"] = p_lb + max(0, ab - n - 2)
        out["tensor_lb_products"] = p_lb
    else:
        out["tensor_lb"] = float("inf")
        out["tensor_lb_products"] = float("inf")
    q = qubit_cap - m
    out["chained_lb"] = h_bits / (2 * q + m) if q > 0 else float("inf")
    return out


def row_entropy_bits(table, brot: int) -> float:
    """Sum over word columns of the empirical entropy (bits per row): a data-information proxy."""

    t = np.asarray(table, dtype=np.int64)
    tot = 0.0
    for j in range(t.shape[1]):
        c = np.bincount(t[:, j], minlength=1 << brot)
        pr = c[c > 0] / c.sum()
        tot += float(-(pr * np.log2(pr)).sum())
    return tot


__all__ = ["plan", "count", "build_circuit", "emit", "bounds", "row_entropy_bits", "CpPlan",
           "Term", "rank", "anf", "table_bits", "log2"]
