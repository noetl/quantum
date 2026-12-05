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

* **Kept levels.**  A node at depth ``d`` is *materialised* (one *holder* qubit holds its AND)
  only if ``d`` is in the set ``kept``; otherwise its control stays a list of pending literals
  on top of the nearest materialised ancestor.  A materialised node whose parent is a single
  qubit/literal is built with the *sibling trick* (one Toffoli per pair: the left child
  ``p AND NOT b`` is computed, the right child is ``CNOT(p, x)``).  A node whose parent is not a
  single qubit is built by an AND ladder (``c - 1`` Toffolis for ``c`` controls, intermediate
  ladder qubits are cleared at once by measurement).  Dropping a level saves one holder at the
  price of extra Toffolis, which are cheap near the root (few nodes) and expensive near the
  leaves; ``plan_loader`` picks the cheapest ``kept`` set within an ancilla budget.
* **No holder for the leaf level.**  Two constant halves ``a``, ``b`` under a control are loaded
  as ``a`` under the control and ``a XOR b`` under ``control AND b``; a fan-out under ``c >= 2``
  conjuncts costs ``c - 1`` Toffolis (an AND ladder over the first ``c - 1`` conjuncts, cleared
  with free ``CZ`` fixes, plus one ``CCX`` on one target bit, CNOT-conjugated onto every set
  bit).  With a single-qubit parent that is one Toffoli per pair, as with the sibling trick,
  but it needs no ancilla, so levels ``2 .. n-1`` are the only holder candidates.
* **Transitions.**  A holder is not cleared when its subtree is done: it lingers, and the next
  node materialised at the same level is reached by ``x ^= AND(old) XOR AND(new)`` when that is
  a single AND (one literal flipped, added or removed), ``len - 1`` Toffolis via a CCX, instead
  of a clear plus a fresh ladder.  When the walk budget leaves room for one more qubit, a
  holder whose next node has one literal more is *extended*: ``AND(holder, l)`` goes into a
  fresh qubit (one Toffoli) and the old holder is cleared as usual; when the next node has
  one literal fewer, it is *shrunk*: a fresh ladder builds the smaller AND, and the old holder
  ``= new AND l`` is cleared by ``HMR`` plus a free ``CZ(new, l)``.  With every split in
  XOR-difference form a holder two levels below its parent thus walks its three nodes
  (``+b``, ``+a+b``, ``+a``) for three Toffolis, as cheap as two holder levels, so a holder at
  every other level costs nothing extra: the deeper holders are idle (flushed) while it
  moves, which is where the extra qubit comes from.  Children are walked in reflected
  Gray-code order so that consecutive nodes differ in one literal.  The holder is cleared once
  at the end of its run by ``HMR`` plus a *conditioned* multi-controlled ``Z`` over its ``c``
  controls (``c - 2`` Toffoli-like gates on half of the shots), or, for selection-only
  controls, a deferred phase polynomial (below).
* **XOR-difference splits.**  At the split levels in ``diff`` (by default the levels that are
  not kept) the left half is loaded under the parent's control unchanged and ``left XOR right``
  under ``control AND b``: one literal fewer on the left, so the dropped region's nodes carry
  fewer conjuncts (cheaper ladders and transitions).
* **Pruning.**  Addresses ``>= L`` never occur, so they are don't-cares: a node whose right
  half is entirely out of range ignores its split bit.  A node whose rows are all equal
  (including the single-address case) fans its value out straight from its own control; an
  all-zero subtree emits nothing; a node whose two halves hold the same table ignores its
  split bit as well (zero Toffolis for that level).

The data bits are written with a CNOT fan-out from the node control into the word registers
(or a CNOT-conjugated ``CCX`` as above).  Workspace is returned to ``|0>`` only by
measurement-based uncomputation: ``HMR`` plus ``CZ``/``CCZ`` conditioned on the outcome.  No
``Z_POW``.  The selection register is never measured (it is only X-conjugated around single
gates or the final phase polynomial and restored at once).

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

    counting = True  # Clifford-only gate runs (CNOT fan-outs) may be skipped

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

    def ccx(self, a, b, t) -> None:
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

    counting = False

    def __init__(self, builder) -> None:
        self.b = builder
        self.alive = 0

    def alloc(self):
        self.alive += 1
        return self.b.alloc_qubits(1)[0]

    def free(self, q) -> None:
        self.alive -= 1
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

    def ccx(self, a, b, t) -> None:
        self.b.ccx(a, b, t)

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
    def __init__(self, em, vals, num_addresses, n, sel, targets, kept, budget=None,
                 diff=()) -> None:
        self.em = em
        self.vals = vals
        self.L = num_addresses
        self.n = n
        self.sel = sel
        self.targets = targets
        self.kept = frozenset(kept)
        self.budget = budget
        self.diff = frozenset(diff)
        self.deferred: list = []  # (controls, HMR bit) of nodes built from selection bits only
        self.linger: dict = {}  # level -> (holder qubit, controls whose AND it holds)

    # -- gate helpers ------------------------------------------------------------------
    def _room(self, extra: int) -> bool:
        return self.budget is None or self.em.alive + extra <= self.budget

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

    def _ladder(self, conj) -> list:
        """AND ladder: ``temps[i] = AND(conj[0..i+1])`` (``len(conj) - 1`` fresh qubits)."""

        temps = []
        for j in range(1, len(conj)):
            t = self.em.alloc()
            self._and(conj[0] if j == 1 else (temps[-1], 1), conj[j], t)
            temps.append(t)
        return temps

    def _unladder(self, conj, temps) -> None:
        """Clear a ladder, last rung first: every rung's phase fix is a free ``CZ``."""

        for i in range(len(temps) - 1, -1, -1):
            self._uncompute_and(conj[0] if i == 0 else (temps[i - 1], 1), conj[i + 1], temps[i])
            self.em.free(temps[i])

    def _xor_and(self, conj, t) -> None:
        """``t ^= AND(conj)`` for any qubit ``t`` (a real ``CCX``, no clean target needed).

        Costs ``len(conj) - 1`` Toffolis for two or more conjuncts; the ladder of
        ``len(conj) - 2`` temporaries is cleared with free ``CZ`` fixes.
        """

        em = self.em
        c = len(conj)
        if c == 0:
            em.x(t)
            return
        if c == 1:
            q, p = conj[0]
            em.cx(q, t)
            if not p:
                em.x(t)
            return
        head = conj[:-1]
        temps = self._ladder(head)
        a = (temps[-1], 1) if temps else head[0]
        b = conj[-1]
        self._flip((a, b))
        em.ccx(a[0], b[0], t)
        self._flip((a, b))
        self._unladder(head, temps)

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

    # -- materialised holders ------------------------------------------------------------
    def _clear(self, x, ctrls, selection_only: bool) -> None:
        """Return the holder ``x = AND(ctrls)`` to ``|0>``: ``HMR`` plus a conditioned phase fix."""

        em = self.em
        bit = em.hmr(x)
        em.free(x)
        if selection_only and 3 <= len(ctrls) <= DEFER_MAX_CONTROLS:
            # every control is a selection bit: the phase fix is a function of the (unchanged)
            # selection register, so it is merged with the other nodes' fixes at the very end
            self.deferred.append((ctrls, bit))
            return
        self._cond_mcz(bit, ctrls)
        em.free_bit(bit)

    def _flush(self, min_level: int) -> None:
        """Clear the lingering holders at ``min_level`` and deeper (deepest first)."""

        for level in sorted((lv for lv in self.linger if lv >= min_level), reverse=True):
            x, ctrls, sel_only = self.linger.pop(level)
            self._clear(x, ctrls, sel_only)

    @staticmethod
    def _delta(old, new):
        """Conjuncts ``g`` with ``AND(old) ^ AND(new) == AND(g)``, or ``None``.

        That holds when the two differ in the polarity of one literal (``g`` = the shared
        conjuncts) or when one has one extra literal ``l`` (``g`` = the smaller set plus ``NOT l``).
        """

        key = lambda q: getattr(q, "id", q)  # noqa: E731
        ko = {key(q): (q, p) for q, p in old}
        kn = {key(q): (q, p) for q, p in new}
        so, sn = set(ko), set(kn)
        if so == sn:
            diffs = [k for k in kn if bool(ko[k][1]) != bool(kn[k][1])]
            if len(diffs) != 1:
                return None
            return [kn[k] for k in kn if k != diffs[0]]
        small, big = (ko, kn) if len(so) < len(sn) else (kn, ko)
        extra = set(big) - set(small)
        if len(big) != len(small) + 1 or len(extra) != 1 or not set(small) <= set(big):
            return None
        if any(bool(small[k][1]) != bool(big[k][1]) for k in small):
            return None
        q, p = big[extra.pop()]
        return list(small.values()) + [(q, 0 if p else 1)]

    @staticmethod
    def _extra(small, big):
        """The literal ``l`` with ``big == small + [l]`` (same polarities), else ``None``."""

        key = lambda q: getattr(q, "id", q)  # noqa: E731
        ks = {key(q): bool(p) for q, p in small}
        if len(big) != len(small) + 1:
            return None
        extra = [(q, p) for q, p in big if key(q) not in ks]
        if len(extra) != 1:
            return None
        if any(ks.get(key(q)) != bool(p) for q, p in big if key(q) in ks):
            return None
        return extra[0]

    def _extend(self, hx, old, sel_only: bool, lit):
        """Holder ``hx = AND(old)`` -> a fresh holder of ``AND(old) AND lit`` (one Toffoli);
        ``hx`` is then cleared as usual (its phase fix needs ``old`` only)."""

        x = self.em.alloc()
        self._and((hx, 1), lit, x)
        self._clear(hx, old, sel_only)
        return x

    def _shrink(self, hx, new, lit):
        """Holder ``hx = AND(new) AND lit`` -> a fresh holder of ``AND(new)``; ``hx`` is cleared
        by ``HMR`` and a free ``CZ(new holder, lit)``."""

        em = self.em
        temps = self._ladder(new)
        x = temps.pop()
        self._unladder(new[:-1], temps)
        bit = em.hmr(hx)
        em.free(hx)
        self._flip([lit])
        em.push(bit)
        em.cz(x, lit[0])
        em.pop()
        self._flip([lit])
        em.free_bit(bit)
        return x

    def _materialise(self, ctl, level: int, then) -> None:
        """Run ``then(single-qubit control)`` for the node ``ctl`` (``c >= 2`` conjuncts) at a
        kept ``level``.

        The holder is not cleared afterwards: it lingers, and the next node materialised at the
        same level is reached by a *transition* ``x ^= AND(old) ^ AND(new)`` when that is one
        AND (the Gray-code walk makes consecutive nodes differ in one literal), by *extend* /
        *shrink* (a fresh holder, see the module docstring) when the budget has room for it, or
        by a clear plus a fresh ``c - 1`` ladder, whichever is priced cheapest.
        """

        ctrls = ctl.controls()
        self._flush(level + 1)
        held = self.linger.pop(level, None)
        x = None
        if held is not None:
            hx, old, sel_only = held
            g = self._delta(old, ctrls)
            # Heuristic pricing, not exact: clearing ``old`` is always priced as the
            # conditioned MCZ, (len - 2) / 2 expected Toffolis, although a selection-only holder
            # with 3 .. DEFER_MAX_CONTROLS controls is cleared through the deferred phase
            # polynomial at a different (shared) cost.  It only affects which option is picked,
            # never correctness.
            clear = max(0, len(old) - 2) / 2
            options = [(clear + len(ctrls) - 1, 3, "rebuild")]
            if g is not None:
                options.append((max(0, len(g) - 1), 0, "xor"))
            ext = self._extra(old, ctrls)
            if ext is not None and self._room(1):
                # extend: AND(hx, l) into a fresh qubit, then clear hx
                options.append((1 + clear, 1, "extend"))
            shr = self._extra(ctrls, old)
            if shr is not None and self._room(len(ctrls) - 1):
                # shrink: a fresh AND(ctrls), then hx is cleared with a free CZ
                options.append((len(ctrls) - 1, 2, "shrink"))
            _, _, how = min(options)
            if how == "xor":
                self._xor_and(g, hx)
                x = hx
            elif how == "extend":
                x = self._extend(hx, old, sel_only, ext)
            elif how == "shrink":
                x = self._shrink(hx, ctrls, shr)
            else:
                self._clear(hx, old, sel_only)
        if x is None:
            temps = self._ladder(ctrls)
            x = temps.pop()
            self._unladder(ctrls[:-1], temps)
        then(_Ctl(x))
        self._flush(level + 1)
        self.linger[level] = (x, ctrls, ctl.base is None)

    def flush_deferred(self) -> None:
        """Apply the summed phase ``(-1)^(sum_n m_n AND(ctrls_n))`` of the deferred nodes.

        Writing every selection bit as ``u = s XOR f`` (``f`` chosen greedily, applied as ``X``
        gates) and expanding the negated literals ``(1 + u)``, the sum is a GF(2) polynomial
        in ``u``.  Each monomial's coefficient is the XOR (classical, free) of the HMR outcomes
        that contribute, i.e. a uniformly random bit, so a monomial of degree ``d`` costs
        ``d - 2`` Toffoli-like gates on half of the shots (degree <= 2 is Clifford).
        """

        em = self.em
        if not self.deferred:
            return
        key = lambda q: getattr(q, "id", q)  # noqa: E731
        qubit_of: dict = {}
        terms = []
        for idx, (ctrls, _bit) in enumerate(self.deferred):
            lits = []
            for q, p in ctrls:
                qubit_of[key(q)] = q
                lits.append((key(q), p))
            terms.append(lits)

        def expand(flip):
            poly: dict = {}
            for idx, lits in enumerate(terms):
                pos = [k for k, p in lits if bool(p) != (k in flip)]
                neg = [k for k, p in lits if bool(p) == (k in flip)]
                for r in range(len(neg) + 1):
                    for sub in itertools.combinations(neg, r):
                        mono = frozenset((*pos, *sub))
                        poly[mono] = poly.get(mono, frozenset()) ^ {idx}
            return {m: s for m, s in poly.items() if s}

        def cost(poly):
            return sum(max(0, len(m) - 2) for m in poly)

        names = sorted(qubit_of, key=str)
        flip: frozenset = frozenset()
        best = cost(expand(flip))
        improved = True
        while improved:
            improved = False
            for k in names:
                cand = flip ^ {k}
                cc = cost(expand(cand))
                if cc < best:
                    flip, best, improved = cand, cc, True
        poly = expand(flip)
        flipped = [qubit_of[k] for k in sorted(flip, key=str)]
        for q in flipped:
            em.x(q)
        for mono in sorted(poly, key=lambda m: (len(m), sorted(map(str, m)))):
            acc = em.new_bit()
            em.bit_zero(acc)
            for idx in sorted(poly[mono]):
                em.bit_xor(self.deferred[idx][1], acc)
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
        for q in flipped:
            em.x(q)
        for _, bit in self.deferred:
            em.free_bit(bit)
        self.deferred = []

    # -- data --------------------------------------------------------------------------
    def _fan(self, conj, value: int) -> None:
        """XOR ``value`` into the word registers under ``AND(conj)``.

        Two or more conjuncts: one ``t0 ^= AND(conj)`` (``len(conj) - 1`` Toffolis) on one
        target bit, CNOT-conjugated so that it lands on every set bit of ``value``.
        """

        em = self.em
        if not value:
            return
        if em.counting:  # same Toffolis and ancillas, none of the Clifford fan-out
            if len(conj) >= 2:
                self._xor_and(conj, self.targets[0])
            return
        bits = [i for i in range(len(self.targets)) if (value >> i) & 1]
        if not conj:
            for i in bits:
                em.x(self.targets[i])
            return
        if len(conj) == 1:
            q, p = conj[0]
            self._flip([(q, p)])
            for i in bits:
                em.cx(q, self.targets[i])
            self._flip([(q, p)])
            return
        t0 = self.targets[bits[0]]
        rest = [self.targets[i] for i in bits[1:]]
        for t in rest:
            em.cx(t0, t)
        self._xor_and(conj, t0)
        for t in rest:
            em.cx(t0, t)

    def _fan_pair(self, ctl, bq, a: int, b: int) -> None:
        """Two constant halves: ``a`` under ``ctl`` and ``a ^ b`` under ``ctl AND b``.

        With a single-qubit control this is one Toffoli and needs no ancilla for the child
        level (the leaf level of the tree is never materialised).
        """

        conj = ctl.controls()
        c = len(conj)
        # one shared ladder for both halves (two separate ``_xor_and`` ladders would build the
        # same c - 1 temporaries, so the peak is the same, at up to c - 1 more Toffolis)
        if c >= 2:
            temps = self._ladder(conj)
            top = (temps[-1], 1)
            self._fan([top], a)
            self._fan([top, (bq, 1)], a ^ b)
            self._unladder(conj, temps)
            return
        self._fan(conj, a)
        self._fan(conj + [(bq, 1)], a ^ b)

    def _child(self, ctl, bq, bitval, level: int, data, rev: bool) -> None:
        new = ctl if bitval is None else _Ctl(ctl.base, ctl.lits + ((bq, bitval),))
        if level in self.kept and len(new.controls()) >= 2:
            self._materialise(new, level, lambda c: self.visit(c, level, data, rev))
        else:
            self.visit(new, level, data, rev)

    def visit(self, ctl, level: int, data, rev: bool = False) -> None:
        """XOR the rows ``data`` of the node at ``level`` into the words under ``ctl``.

        ``data`` lists the node's rows from its first address; rows past its end are
        don't-cares (addresses ``>= L``).  A split whose child level is in ``diff`` loads the
        left half under ``ctl`` and ``left XOR right`` under ``ctl AND b`` (one literal fewer on
        the left, no holder needed for it); otherwise left under ``ctl AND NOT b`` and right
        under ``ctl AND b``.  Children are walked in reflected Gray-code order (``rev`` swaps
        them; the second child is always walked reversed) so that consecutive nodes at a level
        differ in one literal.
        """

        if not data or not any(data):
            return
        if data.count(data[0]) == len(data):
            self._fan(ctl.controls(), data[0])
            return
        half = 1 << (self.n - level - 1)
        if len(data) <= half:  # right half out of range: don't-care split bit
            self.visit(ctl, level + 1, data, rev)
            return
        left, right = data[:half], data[half:]
        if left[:len(right)] == right:  # halves equal: split bit irrelevant
            self.visit(ctl, level + 1, left, rev)
            return
        bq = self.sel[self.n - 1 - level]
        if left.count(left[0]) == len(left) and right.count(right[0]) == len(right):
            self._fan_pair(ctl, bq, left[0], right[0])
            return
        lv = level + 1
        if lv in self.diff:
            kids = [(None, left), (1, [u ^ v for u, v in zip(left, right)])]
        else:
            kids = [(0, left), (1, right)]
        if rev:
            kids.reverse()
        kids = [(bv, d) for bv, d in kids if any(d)]
        simple = ctl.simple()
        if (len(kids) == 2 and kids[0][0] is not None and kids[1][0] is not None
                and lv in self.kept and simple is not None):
            em = self.em
            (f, fdata), (_, sdata) = kids
            self._flush(lv)
            x = em.alloc()
            self._and(simple, (bq, f), x)  # x = parent AND first literal
            self.visit(_Ctl(x), lv, fdata, False)
            self._flush(lv + 1)
            self._flip([simple])
            em.cx(simple[0], x)  # x = parent AND second literal
            self._flip([simple])
            self.visit(_Ctl(x), lv, sdata, True)
            self._flush(lv + 1)
            self._uncompute_and(simple, (bq, 1 - f), x)
            em.free(x)
            return
        for i, (bitval, d) in enumerate(kids):
            self._child(ctl, bq, bitval, lv, d, i > 0)


def default_diff(n: int, kept) -> frozenset:
    """Split levels loaded in XOR-difference form by default: the levels that are not kept."""

    kept = frozenset(kept)
    return frozenset(lv for lv in range(1, n) if lv not in kept)


def _walk(em, vals, num_addresses, n, sel, targets, kept, budget=None, diff=None) -> None:
    walker = _Walker(em, vals, num_addresses, n, sel, targets, kept, budget,
                     default_diff(n, kept) if diff is None else diff)
    walker.visit(_Ctl(), 0, list(vals[:num_addresses]))
    walker._flush(0)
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
    budget: int | None = None  # ancilla budget the walk may fill with local shortcuts
    diff: tuple[int, ...] | None = None  # XOR-difference split levels (None: default_diff)


def count_loader(vals, num_addresses: int, n: int, kept, budget: int | None = None,
                 diff=None) -> tuple[float, int]:
    """(expected Toffolis per shot, peak ancillas) of a loader over packed rows ``vals``.

    ``budget`` (``None``: unlimited) is a hint, not a cap: a holder transition that needs extra
    qubits (extend, shrink) is used only while the live ancillas plus those extra qubits stay
    within ``budget``; nothing else is limited.  The returned peak may exceed ``budget``: only
    ``plan_loader`` (its ``fits()`` check on the returned peak) enforces ``max_anc``.
    """

    em = _CountEmit()
    sel = [("s", i) for i in range(n)]
    targets = [("t", i) for i in range(max(1, max((v.bit_length() for v in vals), default=1)))]
    _walk(em, vals, num_addresses, n, sel, targets, kept, budget, diff)
    return em.toffoli, em.peak


def plan_loader(table, brot: int, sel_bits: int, max_anc: int | None = None,
                exhaustive: bool = False, search_diff: bool = True) -> LoaderPlan:
    """Pick the ``kept`` levels with the fewest expected Toffolis within ``max_anc`` ancillas.

    Candidate levels are ``2 .. sel_bits - 1`` (level 1 is a bare literal and the leaf level is
    loaded by ``_fan_pair`` without a holder).  ``max_anc=None`` keeps every level (the fewest
    Toffolis).  Otherwise a local search (add, drop or swap one level while the peak fits) runs
    from a few seeds: a cheapest-drop descent to ``max_anc`` levels, the deepest ``r`` levels
    with or without one shallow level, and holders at every second or third level counted up
    from the bottom; the local search runs from the 4 cheapest fitting seeds and stops once a
    plan reaches the unlimited-budget cost of keeping every level.  Every kept set is priced with the better (fitting first) of two
    XOR-difference sets, ``default_diff`` and "every split level"; the plan records the one
    used.  ``exhaustive=True`` tries every subset (slow, for tests/offline use) and returns at
    once, skipping the XOR-difference search whatever ``search_diff`` says.  Otherwise, with
    ``search_diff`` the XOR-difference split levels are then improved from the better of
    ``default_diff`` and "every level" by toggling one level at a time, while it fits and helps,
    for at most 4 toggles (a cap on planning time; the result need not be a local optimum).
    """

    vals = pack_rows(table, brot)
    num_addresses = len(vals)
    n = sel_bits
    levels = tuple(range(2, n))
    memo: dict[frozenset, tuple[float, int]] = {}

    all_diff = frozenset(range(1, n))
    chosen: dict[frozenset, frozenset | None] = {}  # kept -> diff its cost was priced with

    def cost(kept: frozenset):
        # each kept set is priced with the better (fitting first) of ``default_diff`` and
        # "every split level in XOR-difference form"
        if kept not in memo:
            best_d = None
            for d in ((None,) if default_diff(n, kept) == all_diff else (None, all_diff)):
                t, a = count_loader(vals, num_addresses, n, kept, max_anc, d)
                rank = (max_anc is not None and a > max_anc, t, a)
                if best_d is None or rank < best_d[0]:
                    best_d = (rank, (t, a), d)
            memo[kept], chosen[kept] = best_d[1], best_d[2]
        return memo[kept]

    def fits(kept: frozenset) -> bool:
        return max_anc is None or cost(kept)[1] <= max_anc

    full = frozenset(levels)
    if exhaustive:
        best = None
        for r in range(len(levels) + 1):
            for sub in itertools.combinations(levels, r):
                kept = frozenset(sub)
                if not fits(kept):
                    continue
                t, a = cost(kept)
                if best is None or (t, a) < best[0]:
                    best = ((t, a), kept)
        if best is None:
            raise ValueError(f"no loader fits in {max_anc} ancillas")
        (t, a), kept = best
        d = chosen[kept]
        return LoaderPlan(tuple(sorted(kept)), t, a, max_anc,
                          None if d is None else tuple(sorted(d)))

    cap = len(levels) if max_anc is None else max_anc
    seeds = [full]
    if not fits(full):
        seeds = []
        cur = full  # drop the cheapest level (ignoring the peak) down to max_anc levels
        while len(cur) > max_anc:
            cur = min((cur - {lv} for lv in cur), key=lambda k: (cost(k)[0], cost(k)[1]))
        seeds.append(cur)
        for r in range(max_anc, 0, -1):  # the deepest r levels, plus one shallow level
            bottom = frozenset(levels[len(levels) - r:])
            seeds.append(bottom)
            seeds += [bottom | {lv} for lv in levels if lv not in bottom and r < max_anc]
            if r < max_anc and any(fits(sd) for sd in seeds):
                break
        # holders at every second / third level counted up from the bottom (extend / shrink
        # transitions make a gap of two levels free when the deeper holders are idle)
        for step in (2, 3):
            for top in (n - 1, n - 2):
                spaced = [lv for lv in range(top, 1, -step)][:max_anc]
                for r in range(max_anc, 0, -1):  # shorter prefixes too, in case none fits
                    sd = frozenset(spaced[:r]) & full
                    if sd:
                        seeds.append(sd)
                    if fits(sd):
                        break
        if not any(fits(sd) for sd in seeds):
            # tight budgets: holder chains from the bottom with gaps of two or three levels
            def chains(top):
                out, stack = [], [(top,)]
                while stack:
                    ch = stack.pop()
                    out.append(ch)  # every prefix: the top end of a chain may not fit
                    if len(ch) == max_anc:
                        continue
                    stack += [ch + (ch[-1] - g,) for g in (3, 2) if ch[-1] - g >= 2]
                return out
            for top in (n - 1, n - 2):
                seeds += [frozenset(ch) & full for ch in chains(top) if frozenset(ch) & full]
    # the unlimited-budget cost of keeping every level: nothing below it is expected, so the
    # search stops once a fitting plan reaches it (a cap on planning time)
    floor = (None if fits(full) else
             min(count_loader(vals, num_addresses, n, full, None, d)[0]
                 for d in (None, all_diff)))
    best = None
    ordered = sorted((sd for sd in dict.fromkeys(seeds) if fits(sd)),
                     key=lambda k: (cost(k), sorted(k)))[:4]  # the 4 cheapest seeds
    for seed in ordered:
        if best is not None and floor is not None and cost(best)[0] <= floor + 1e-9:
            break
        cur = seed
        while floor is None or cost(cur)[0] > floor + 1e-9:  # local search: add, drop or
            # swap one level while it fits and helps
            moves = [cur | {lv} for lv in levels if lv not in cur]
            moves += [cur - {lv} for lv in cur]
            moves += [(cur - {a}) | {b} for a in cur for b in levels if b not in cur]
            nxt = min((m for m in moves if len(m) <= cap + 1 and fits(m)),
                      key=lambda m: cost(m)[0], default=None)
            if nxt is None or cost(nxt)[0] >= cost(cur)[0] - 1e-9:
                break
            cur = nxt
        if best is None or cost(cur) < cost(best):
            best = cur
    if best is None:
        raise ValueError(f"no loader fits in {max_anc} ancillas")
    kept = best
    if not search_diff:
        t, a = cost(kept)
        d = chosen[kept]
        return LoaderPlan(tuple(sorted(kept)), t, a, max_anc,
                          None if d is None else tuple(sorted(d)))
    # then the XOR-difference split levels: toggle one level while it fits and helps
    dmemo: dict[frozenset, tuple[float, int]] = {}

    def dcost(diff: frozenset):
        if diff not in dmemo:
            dmemo[diff] = count_loader(vals, num_addresses, n, kept, max_anc, diff)
        return dmemo[diff]

    starts = [default_diff(n, kept), frozenset(range(1, n))]
    diff = min((d for d in starts if max_anc is None or dcost(d)[1] <= max_anc),
               key=lambda d: dcost(d)[0], default=starts[0])
    for _ in range(4):  # at most 4 toggles (see the docstring)
        moves = [diff ^ {lv} for lv in range(1, n)]
        nxt = min((m for m in moves if max_anc is None or dcost(m)[1] <= max_anc),
                  key=lambda m: dcost(m)[0], default=None)
        if nxt is None or dcost(nxt)[0] >= dcost(diff)[0] - 1e-9:
            break
        diff = nxt
    t, a = dcost(diff)
    return LoaderPlan(tuple(sorted(kept)), t, a, max_anc, tuple(sorted(diff)))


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
    _walk(_KmEmit(builder), pack_rows(table, brot), num_addresses, n, sel, targets, plan.kept,
          plan.budget, plan.diff)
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
