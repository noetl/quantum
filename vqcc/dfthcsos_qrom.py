"""ANGLE_k loaders for dfthcsos: an XOR-oracle table lookup with a tunable ancilla budget.

``build_angle_circuit(table, brot, sel_bits)`` returns a ``kickmix`` circuit that maps
``|a>|z> -> |a>|z XOR table[a]>`` where ``table[a]`` is a row of ``J`` ``brot``-bit words,
XOR-ed into the registers ``word_0 .. word_{J-1}`` (little endian).  The registers are named as
the official verifier wants (``selection`` with exactly ``sel_bits`` qubits, ``word_j`` with
``brot`` qubits); everything else is workspace that is returned to ``|0>`` with no phase.

Original construction (written for this repository; it does not copy any competition sample).

Binary tree over the selection bits, most significant first.  A tree node at depth ``d`` is the
event "the top ``d`` address bits equal a given prefix".  Its *control* is the AND of ``d``
literals.  Two things make this cheaper than the textbook one-ancilla-per-level iteration:

* **Kept levels.**  A node at depth ``d`` is *materialised* (one ancilla qubit holds its AND)
  only if ``d`` is in the set ``kept``; otherwise its control stays a list of pending literals
  on top of the nearest materialised ancestor.  A materialised node whose parent is a single
  qubit/literal is built with the *sibling trick* (one Toffoli per pair: the left child
  ``p AND NOT b`` is computed, the right child is ``CNOT(p, x)``).  A node whose parent is not a
  single qubit is built by an AND ladder (``c - 1`` Toffolis for ``c`` controls, intermediate
  ladder qubits are cleared at once by measurement), and cleared later by ``HMR`` plus a
  *conditioned* multi-controlled ``Z`` over the ``c`` controls.  That ``Z`` costs ``c - 2``
  Toffoli-like gates on the half of the shots whose outcome is 1, so ``(c - 2) / 2`` per shot.
  Dropping a level saves one ancilla at the price of extra Toffolis, which are cheap near the
  root (few nodes) and expensive near the leaves; ``plan_loader`` picks the cheapest ``kept``
  set within an ancilla budget.
* **Pruning.**  Addresses ``>= L`` never occur, so they are don't-cares: a node whose right
  half is entirely out of range ignores its split bit.  A node whose rows are all equal
  (including the single-address case) fans its value out straight from its own control; an
  all-zero subtree emits nothing; a node whose two halves hold the same table ignores its
  split bit as well (zero Toffolis for that level).

The data bits are written with a CNOT fan-out from the node control into the word registers.
Only measurement-based uncomputation is used: ``HMR`` plus ``CZ``/``CCZ`` conditioned on the
outcome.  No ``Z_POW``.  The selection register is never measured (it is only X-conjugated
around single gates and restored at once).

The Toffoli count of a circuit is exact for the static gates and an expectation (each
conditioned gate counts 1/2 per level of nesting) for the conditioned ones, which is how the
verifier averages it.  ``count_loader`` computes it without ``kickmix``.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from math import ceil

#: nodes built from at most this many selection literals get their phase fix deferred
DEFER_MAX_CONTROLS = 6

SELECTION_REGISTER = "selection"
WORD_REGISTER_PREFIX = "word_"


def word_register(j: int) -> str:
    return f"{WORD_REGISTER_PREFIX}{j}"


def selection_bits(num_addresses: int) -> int:
    """The selection width the verifier demands: ``ceil(log2(num_addresses))`` (at least 1)."""

    return max(1, (int(num_addresses) - 1).bit_length())


# --------------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------------


def delta_tables(words, batch_size: int):
    """``(K, A, J)`` tables of the XOR oracles: ``delta[0] = batch[0]``, ``delta[k] = batch[k] ^
    batch[k-1]``, with each row's words zero padded to ``K*J`` and split into batches."""

    import numpy as np

    words = np.asarray(words)
    if words.ndim != 2 or not np.issubdtype(words.dtype, np.integer):
        raise ValueError("words must be a 2-D integer array (addresses, words)")
    if np.any(words < 0):
        raise ValueError("words must be non-negative")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    rows, num_words = words.shape
    k = max(1, ceil(num_words / batch_size))
    padded = np.zeros((rows, k * batch_size), dtype=np.int64)
    padded[:, :num_words] = words
    batches = padded.reshape(rows, k, batch_size).transpose(1, 0, 2)
    deltas = batches.copy()
    deltas[1:] ^= batches[:-1]
    return deltas


def pack_rows(table, brot: int) -> list[int]:
    """One Python int per address: word ``j`` occupies bits ``j*brot .. j*brot+brot-1``."""

    rows = []
    for row in table:
        v = 0
        for j, w in enumerate(row):
            v |= int(w) << (j * brot)
        rows.append(v)
    return rows


# --------------------------------------------------------------------------------------------
# Emitters: a counting backend (no kickmix) and a kickmix backend
# --------------------------------------------------------------------------------------------


class _CountEmit:
    """Counts expected Toffoli-like gates and the peak number of live ancillas."""

    def __init__(self) -> None:
        self.alive = 0
        self.peak = 0
        self.toffoli = 0.0
        self._depth = 0
        self._ids = itertools.count()

    def alloc(self):
        self.alive += 1
        self.peak = max(self.peak, self.alive)
        return ("a", next(self._ids))

    def free(self, q) -> None:
        self.alive -= 1

    def x(self, q) -> None:
        pass

    def cx(self, c, t) -> None:
        pass

    def cz(self, a, b) -> None:
        pass

    def and_init(self, a, b, t) -> None:
        self.toffoli += 0.5 ** self._depth

    def ccz(self, a, b, c) -> None:
        self.toffoli += 0.5 ** self._depth

    def hmr(self, q):
        return object()

    def free_bit(self, bit) -> None:
        pass

    def push(self, bit) -> None:
        self._depth += 1

    def pop(self) -> None:
        self._depth -= 1

    def new_bit(self):
        return object()

    def bit_zero(self, bit) -> None:
        pass

    def bit_xor(self, src, dst) -> None:
        pass

    def z(self, q) -> None:
        pass

    def neg_if(self, bit) -> None:
        pass


class _KmEmit:
    """Emits into a ``kickmix.CircuitBuilder``."""

    def __init__(self, builder) -> None:
        self.b = builder

    def alloc(self):
        return self.b.alloc_qubits(1)[0]

    def free(self, q) -> None:
        self.b.free(q)

    def x(self, q) -> None:
        self.b.x(q)

    def cx(self, c, t) -> None:
        self.b.cx(c, t)

    def cz(self, a, b) -> None:
        self.b.cz(a, b)

    def and_init(self, a, b, t) -> None:
        self.b.init_and(a, b, t)

    def ccz(self, a, b, c) -> None:
        self.b.ccz(a, b, c)

    def hmr(self, q):
        bit = self.b.alloc_bits(1)[0]
        self.b.hmr(q, bit)
        return bit

    def free_bit(self, bit) -> None:
        self.b.free(bit)

    def push(self, bit) -> None:
        self.b.push_condition(bit)

    def pop(self) -> None:
        self.b.pop_condition()

    def new_bit(self):
        return self.b.alloc_bits(1)[0]

    def bit_zero(self, bit) -> None:
        self.b.bit_store(bit, False)

    def bit_xor(self, src, dst) -> None:
        self.b.cx(src, dst)  # classical: dst ^= src

    def z(self, q) -> None:
        self.b.z(q)

    def neg_if(self, bit) -> None:
        self.b.neg_if(bit)


# --------------------------------------------------------------------------------------------
# The tree walk
# --------------------------------------------------------------------------------------------


class _Ctl:
    """A node control: ``base`` qubit (or None) AND the pending literals ``(qubit, polarity)``."""

    __slots__ = ("base", "lits")

    def __init__(self, base=None, lits=()) -> None:
        self.base = base
        self.lits = tuple(lits)

    def controls(self):
        head = [(self.base, 1)] if self.base is not None else []
        return head + list(self.lits)

    def simple(self):
        """``(qubit, polarity)`` if the control is a single qubit/literal, else None."""

        c = self.controls()
        return c[0] if len(c) == 1 else None


class _Walker:
    def __init__(self, em, vals, num_addresses, n, sel, targets, kept) -> None:
        self.em = em
        self.vals = vals
        self.L = num_addresses
        self.n = n
        self.sel = sel
        self.targets = targets
        self.kept = frozenset(kept)
        nz = [0]
        for v in vals:
            nz.append(nz[-1] + (v != 0))
        self.nz = nz
        ch = [0, 0]
        for i in range(1, len(vals)):
            ch.append(ch[-1] + (vals[i] != vals[i - 1]))
        self.ch = ch  # ch[i] = #{1 <= j < i : vals[j] != vals[j-1]} (ch has length L+1)
        self.deferred: list = []  # (controls, HMR bit) of nodes built from selection bits only

    # -- gate helpers ------------------------------------------------------------------
    def _flip(self, lits):
        for q, p in lits:
            if not p:
                self.em.x(q)

    def _and(self, a, b, t) -> None:
        self._flip((a, b))
        self.em.and_init(a[0], b[0], t)
        self._flip((a, b))

    def _uncompute_and(self, a, b, t) -> None:
        bit = self.em.hmr(t)
        self._flip((a, b))
        self.em.push(bit)
        self.em.cz(a[0], b[0])
        self.em.pop()
        self._flip((a, b))
        self.em.free_bit(bit)

    def _cond_mcz(self, bit, ctrls) -> None:
        """Phase ``(-1)^AND(ctrls)`` on the shots where ``bit`` is set (c >= 2)."""

        em = self.em
        c = len(ctrls)
        self._flip(ctrls)
        em.push(bit)
        if c == 2:
            em.cz(ctrls[0][0], ctrls[1][0])
        elif c == 3:
            em.ccz(ctrls[0][0], ctrls[1][0], ctrls[2][0])
        else:
            temps = []
            t = em.alloc()
            em.and_init(ctrls[0][0], ctrls[1][0], t)
            temps.append(t)
            for j in range(2, c - 2):
                t2 = em.alloc()
                em.and_init(temps[-1], ctrls[j][0], t2)
                temps.append(t2)
            em.ccz(temps[-1], ctrls[c - 2][0], ctrls[c - 1][0])
            for idx in range(len(temps) - 1, -1, -1):
                bit2 = em.hmr(temps[idx])
                em.push(bit2)
                if idx == 0:
                    em.cz(ctrls[0][0], ctrls[1][0])
                else:
                    em.cz(temps[idx - 1], ctrls[idx + 1][0])
                em.pop()
                em.free_bit(bit2)
                em.free(temps[idx])
        em.pop()
        self._flip(ctrls)

    def _materialise(self, ctl, then) -> None:
        """Run ``then(single-qubit control)`` for a control of ``c >= 2`` conjuncts."""

        em = self.em
        ctrls = ctl.controls()
        c = len(ctrls)
        inter = []
        prev = em.alloc()
        self._and(ctrls[0], ctrls[1], prev)
        for j in range(2, c):
            nxt = em.alloc()
            self._and((prev, 1), ctrls[j], nxt)
            inter.append(prev)
            prev = nxt
        final = prev
        for idx in range(len(inter) - 1, -1, -1):  # clear the ladder, top first, free CZ fixes
            if idx == 0:
                self._uncompute_and(ctrls[0], ctrls[1], inter[0])
            else:
                self._uncompute_and((inter[idx - 1], 1), ctrls[idx + 1], inter[idx])
            em.free(inter[idx])
        then(_Ctl(final))
        bit = em.hmr(final)
        em.free(final)
        if ctl.base is None and 3 <= c <= DEFER_MAX_CONTROLS:
            # every control is a selection bit: the phase fix is a function of the (unchanged)
            # selection register, so it is merged with the other nodes' fixes at the very end
            self.deferred.append((ctrls, bit))
            return
        self._cond_mcz(bit, ctrls)
        em.free_bit(bit)

    def flush_deferred(self) -> None:
        """Apply the summed phase ``(-1)^(sum_n m_n AND(ctrls_n))`` of the deferred nodes.

        Expanding negated literals ``(1 + s)``, the sum is a GF(2) polynomial in the selection
        bits.  Each monomial's coefficient is the XOR (classical, free) of the HMR outcomes that
        contribute, i.e. a uniformly random bit, so a monomial of degree ``d`` costs ``d - 2``
        Toffoli-like gates on half of the shots (degree <= 2 is Clifford).
        """

        em = self.em
        key = lambda q: getattr(q, "id", q)  # noqa: E731
        poly: dict[frozenset, list] = {}
        qubit_of: dict = {}
        for ctrls, bit in self.deferred:
            pos = [q for q, p in ctrls if p]
            neg = [q for q, p in ctrls if not p]
            for q, _ in ctrls:
                qubit_of[key(q)] = q
            for r in range(len(neg) + 1):
                for sub in itertools.combinations(neg, r):
                    mono = frozenset(key(q) for q in (*pos, *sub))
                    poly.setdefault(mono, []).append(bit)
        for mono in sorted(poly, key=lambda m: (len(m), sorted(map(str, m)))):
            sources = poly[mono]
            acc = em.new_bit()
            em.bit_zero(acc)
            for src in sources:
                em.bit_xor(src, acc)
            qs = [qubit_of[k] for k in sorted(mono, key=str)]
            if not qs:
                em.neg_if(acc)
            elif len(qs) == 1:
                em.push(acc)
                em.z(qs[0])
                em.pop()
            else:
                self._cond_mcz(acc, [(q, 1) for q in qs])
            em.free_bit(acc)
        for _, bit in self.deferred:
            em.free_bit(bit)
        self.deferred = []

    # -- data --------------------------------------------------------------------------
    def _fan(self, ctl, value: int) -> None:
        if len(ctl.controls()) >= 2:
            self._materialise(ctl, lambda c: self._fan(c, value))
            return
        em = self.em
        bits = [i for i in range(len(self.targets)) if (value >> i) & 1]
        if not bits:
            return
        simple = ctl.simple()
        if simple is None:  # unconditional
            for i in bits:
                em.x(self.targets[i])
            return
        q, p = simple
        self._flip([(q, p)])
        for i in bits:
            em.cx(q, self.targets[i])
        self._flip([(q, p)])

    def _is_zero(self, lo: int, hi: int) -> bool:
        return self.nz[hi] == self.nz[lo]

    def _is_const(self, lo: int, hi: int) -> bool:
        return self.ch[hi] == self.ch[lo + 1]

    def _child(self, ctl, bq, bitval: int, level: int, lo: int) -> None:
        new = _Ctl(ctl.base, ctl.lits + ((bq, bitval),))
        if level in self.kept and len(new.controls()) >= 2:
            self._materialise(new, lambda c: self.visit(c, level, lo))
        else:
            self.visit(new, level, lo)

    def visit(self, ctl, level: int, lo: int) -> None:
        """Load the rows of the node at ``level`` starting at address ``lo``."""

        if lo >= self.L:
            return
        size = 1 << (self.n - level)
        hi = min(lo + size, self.L)
        if self._is_zero(lo, hi):
            return
        if self._is_const(lo, hi):
            self._fan(ctl, self.vals[lo])
            return
        half = size >> 1
        mid = lo + half
        if mid >= self.L:  # right half out of range: don't-care split bit
            self.visit(ctl, level + 1, lo)
            return
        m = min(half, self.L - mid)
        if self.vals[lo:lo + m] == self.vals[mid:mid + m]:  # halves equal: split bit irrelevant
            self.visit(ctl, level + 1, lo)
            return
        bq = self.sel[self.n - 1 - level]
        z0 = self._is_zero(lo, mid)
        z1 = self._is_zero(mid, hi)
        lv = level + 1
        simple = ctl.simple()
        if not z0 and not z1 and lv in self.kept and simple is not None:
            em = self.em
            x = em.alloc()
            self._and(simple, (bq, 0), x)  # x = parent AND NOT b
            self.visit(_Ctl(x), lv, lo)
            self._flip([simple])
            em.cx(simple[0], x)  # x = parent AND b
            self._flip([simple])
            self.visit(_Ctl(x), lv, mid)
            self._uncompute_and(simple, (bq, 1), x)
            em.free(x)
            return
        if not z0:
            self._child(ctl, bq, 0, lv, lo)
        if not z1:
            self._child(ctl, bq, 1, lv, mid)


def _walk(em, vals, num_addresses, n, sel, targets, kept) -> None:
    walker = _Walker(em, vals, num_addresses, n, sel, targets, kept)
    walker.visit(_Ctl(), 0, 0)
    walker.flush_deferred()


# --------------------------------------------------------------------------------------------
# Planning (which levels to keep)
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LoaderPlan:
    """The kept levels of a loader and its modelled cost."""

    kept: tuple[int, ...]
    toffoli: float  # expected Toffoli-like gates per shot
    ancilla: int  # peak workspace qubits beyond selection and word registers


def count_loader(vals, num_addresses: int, n: int, kept) -> tuple[float, int]:
    """(expected Toffolis per shot, peak ancillas) of a loader over packed rows ``vals``."""

    em = _CountEmit()
    sel = [("s", i) for i in range(n)]
    targets = [("t", i) for i in range(max(1, max((v.bit_length() for v in vals), default=1)))]
    _walk(em, vals, num_addresses, n, sel, targets, kept)
    return em.toffoli, em.peak


def plan_loader(table, brot: int, sel_bits: int, max_anc: int | None = None,
                exhaustive: bool = False) -> LoaderPlan:
    """Pick the ``kept`` levels with the fewest expected Toffolis within ``max_anc`` ancillas.

    ``max_anc=None`` keeps every level (the fewest Toffolis).  Otherwise a greedy descent drops
    the level whose removal costs least until the peak fits, followed by a re-add pass;
    ``exhaustive=True`` tries every subset (``sel_bits <= 12``; slow, for tests/offline use).
    """

    vals = pack_rows(table, brot)
    num_addresses = len(vals)
    n = sel_bits
    levels = tuple(range(2, n + 1))
    memo: dict[frozenset, tuple[float, int]] = {}

    def cost(kept: frozenset):
        if kept not in memo:
            memo[kept] = count_loader(vals, num_addresses, n, kept)
        return memo[kept]

    full = frozenset(levels)
    if exhaustive:
        best = None
        for r in range(len(levels) + 1):
            for sub in itertools.combinations(levels, r):
                t, a = cost(frozenset(sub))
                if max_anc is not None and a > max_anc:
                    continue
                if best is None or (t, a) < best[0]:
                    best = ((t, a), frozenset(sub))
        if best is None:
            raise ValueError(f"no loader fits in {max_anc} ancillas")
        (t, a), kept = best
        return LoaderPlan(tuple(sorted(kept)), t, a)

    kept = full
    if max_anc is not None:
        while cost(kept)[1] > max_anc:
            if not kept:
                raise ValueError(f"no loader fits in {max_anc} ancillas")
            cands = [(cost(kept - {lv}), lv) for lv in kept]
            fit = [c for c in cands if c[0][1] <= max_anc]
            pool = fit or [min(cands, key=lambda c: (c[0][1], c[0][0]))]
            _, lv = min(pool, key=lambda c: (c[0][0], c[0][1], -c[1]))
            kept = kept - {lv}
        improved = True
        while improved:  # re-add a level if it is now cheaper and still fits
            improved = False
            for lv in levels:
                if lv in kept:
                    continue
                t, a = cost(kept | {lv})
                if a <= max_anc and t < cost(kept)[0] - 1e-9:
                    kept = kept | {lv}
                    improved = True
    t, a = cost(kept)
    return LoaderPlan(tuple(sorted(kept)), t, a)


# --------------------------------------------------------------------------------------------
# Circuits
# --------------------------------------------------------------------------------------------


def build_angle_circuit(table, brot: int, sel_bits: int | None = None, *,
                        max_anc: int | None = None, plan: LoaderPlan | None = None):
    """The XOR oracle of ``table`` (``(L, J)`` non-negative ints below ``2**brot``)."""

    import kickmix as km
    import numpy as np

    table = np.asarray(table, dtype=np.int64)
    if table.ndim != 2 or table.shape[0] < 1:
        raise ValueError("table must have shape (L, J) with L >= 1")
    if brot < 1 or brot > 62:
        raise ValueError("brot must be between 1 and 62")
    if table.min() < 0 or table.max() >= (1 << brot):
        raise ValueError(f"table words must lie in [0, 2**{brot})")
    num_addresses, j_count = table.shape
    n = selection_bits(num_addresses) if sel_bits is None else int(sel_bits)
    if num_addresses > (1 << n):
        raise ValueError(f"{num_addresses} addresses do not fit in {n} selection bits")
    if plan is None:
        plan = plan_loader(table, brot, n, max_anc)
    builder = km.CircuitBuilder()
    selection = builder.create_quantum_register(n, SELECTION_REGISTER)
    words = [builder.create_quantum_register(brot, word_register(j)) for j in range(j_count)]
    sel = [selection[i] for i in range(n)]
    targets = [words[j][b] for j in range(j_count) for b in range(brot)]
    _walk(_KmEmit(builder), pack_rows(table, brot), num_addresses, n, sel, targets, plan.kept)
    return builder.finish_circuit()


def family_from_words(words, batch_size: int, brot: int, max_anc: int | None = None,
                      return_plans: bool = False):
    """All ``K = ceil(W / J)`` ANGLE_k circuits of an ``(L, W)`` word table.

    ``words`` is the ``(76 + R*B, 75)`` table, ``batch_size`` is ``J``.  With
    ``return_plans`` also returns the list of ``LoaderPlan``s (modelled costs).
    """

    import numpy as np

    words = np.asarray(words)
    if words.size and (words.min() < 0 or words.max() >= (1 << brot)):
        raise ValueError(f"words must lie in [0, 2**{brot})")
    n = selection_bits(words.shape[0])
    circuits, plans = [], []
    for table in delta_tables(words, batch_size):
        plan = plan_loader(table, brot, n, max_anc)
        plans.append(plan)
        circuits.append(build_angle_circuit(table, brot, n, plan=plan))
    return (circuits, plans) if return_plans else circuits


def model_family(words, batch_size: int, brot: int, max_anc: int | None = None) -> dict:
    """Pure-python cost model of a family (no kickmix): per-circuit Toffolis and ancillas."""

    n = selection_bits(len(words))
    plans = [plan_loader(t, brot, n, max_anc) for t in delta_tables(words, batch_size)]
    return {
        "circuits": len(plans),
        "toffoli_per_circuit": [p.toffoli for p in plans],
        "toffoli_one_pass": sum(p.toffoli for p in plans),
        "ancilla": max(p.ancilla for p in plans),
        "qubits": n + batch_size * brot + max(p.ancilla for p in plans),
        "kept": [p.kept for p in plans],
    }
