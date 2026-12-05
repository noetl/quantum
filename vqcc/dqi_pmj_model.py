"""Packed moment / J-fraction ("PMJ") decoder model for dqi round 4 (pure Python + numpy).

Goal: keep the whole decoder state inside the 70 syndrome words (Q ~ 840 + small ancillas).
This module is the word-level classical model of that idea: every step is an invertible map
on the tape ``W[0..n-1]`` plus a stated small ancilla set, as a circuit would run it,
vectorised over shots (rows) so the same code is the scalar model (one row) and the batch
model used for the >= 1e6-shot measurements (``scripts/dqi_pmj_rates.py``).

Conventions (those of ``vqcc/dqi_decoder_model.py``): ``S_i = sum_j e_j alpha^((i+1) j)``,
``X_j = alpha^j``, locator ``sigma(z) = prod (1 + X_j z)``, ``Omega = sigma * S mod z^t``.

1. The J-tape ("packed continued fraction")
-------------------------------------------
Read the tape as the Laurent series ``s(x) = sum_k W[k] x^-(k+1) = sum_j e_j X_j / (x - X_j)``.
Its continued fraction is written in place as a sequence of *blocks*.  A block starting at
even position ``p`` with gap ``g >= 0`` is::

    W[p .. p+g-1] = 0          (g zero markers)
    W[p+g]        = gamma      (leading word of the active series, nonzero)
    W[p+g+1 ..]   = gamma*v_1, ..., gamma*v_d     (d = g+1 quotient words)

and occupies 2d words, so blocks start at even positions ("levels" k = p/2).  For regular
shots every block has g = 0: ``[gamma_0, gamma_0 a_0, gamma_1, gamma_1 a_1, ...]`` (Codex's
``h0, a0, b1, a1, ...`` up to scaling).  A shot of weight nu uses exactly 2 nu words; the rest
of the tape is 0 (the fraction terminates; 97% of verifier shots have nu < 35).  With the
block words read as Qt_i(x) = gamma_i x^d + sum_j gamma_i v_j x^(d-j)::

    s = gamma_0^2 / (Qt_0 + gamma_1^2 / (Qt_1 + gamma_2^2 / (Qt_2 + ...)))

2. One level (``j_level``), the only forward primitive
------------------------------------------------------
At level k (p = 2k) the suffix ``W[p..]`` is the active series, stored scaled by its leading
word: ``W[q] = c``, ``W[q+i] = c u_i`` (q = p + o, o = leading zero markers).  The level
replaces ``c u`` by ``c v`` with ``v = 1/u mod z^N`` (N = n - q), in place.  The first d = o+1
words after c are then the quotient and the rest is the next active series, already in place.

In-place series inversion with no division by data except 1/c: factor ``u = prod_k (1 + w_k
z^k)`` (ascending k, divide by each factor: ``W[q+i] ^= w_k W[q+i-k]`` for i >= 2k+1), then
rebuild ``v = prod_k (1 + w_k z^k)^-1`` (descending k: ``W[q+2k] ^= w_k W[q+k]`` and ``W[q+i] ^=
w_k W[q+i-k]`` for i >= 2k+1).  Every step is ``target ^= x*y`` with the target distinct from
both operands (the 42-AND ``ixor_mul42`` pattern); ``w_k = W[q+k] * g`` is a fresh word (one
product, MBU-deleted after its row); ``g = 1/c`` is one inverse per level (MBU-deleted).
Inversion is an involution, so the inverse of a level is the same level.  Cost ~ N^2/2
products per level (sum over levels ~ 27k): the robust but cubic part, see the costs script.

Ancillas per level: ``g`` (12), one ``w`` (12), the multiplier's AND ancilla (1), the inverse
workspace (30 + 1, streamed inverse), decision flags (few) + zero-test tree (11).

Zero pivots, termination, lookahead ``cap``:
* ``g = 1/c`` with ``1/0 := 0`` makes every ``w`` zero, so a level whose c is 0 is the
  identity.  A terminated fraction (nu < 35: the whole suffix is 0) and a suppressed level
  (inside a longer block: ``g`` masked to 0) need nothing special.
* A zero pivot with gap o <= cap: rotate ``W[p..]`` left by o (controlled swaps), run the same
  level, rotate back.  The o words rotated to the end are frozen: products whose target is one
  of the last ``cap`` positions are controlled (``ctrl_products``).
* gap > cap (or a non-terminated all-zero window): the level is the identity; the shot decodes
  wrongly but the J stage is still restored exactly.
* Decisions (``parse``) depend only on words that this level and all later levels never
  modify, so the reverse pass recomputes them from the final tape; ``j_reverse`` checks that
  they agree.  The J stage is a bijection on ALL tapes, valid or not (tested on random tapes).

3. Continuants (``continuants_inplace``): J-tape -> (sigma, Omega), tail first
-------------------------------------------------------------------------------
Monic form: Q_i = Qt_i / gamma_i, numerators c_0 = gamma_0, c_i = gamma_i / gamma_{i-1}.  Tail
pair T_i = N_i / M_i: ``M_i = Q_i M_{i+1} + N_{i+1}``, ``N_i = c_i M_{i+1}``, start (N, M) = (0, 1).
Trailing levels of a terminated fraction (all words 0: Q = x, c = 0) only multiply M by x,
which the final reversal at degree t removes.  Output ``M_0 = x^(t-nu) reverse(sigma)``,
``N_0 = x^(t-nu) reverse(Omega)``, relabelled to ``sigma_1..sigma_t, Omega_0..Omega_{t-1}``.
In place: the quotient words and the next tail's numerator slots receive M_i's coefficients
(XOR of products), M_{i+1}'s slots are scaled by c_i (in-place scaling: tmp = c*w, w ^= tmp/c
= 0, swap: 2 products).  Exact inverse by replaying the op log backwards; every scalar used by
an op is re-read from the tape at undo time (as a circuit would recompute it).

NOT used: Codex's progressive qd schedule.  ``qd_zero_events`` measures why: the qd rhombus
rules divide by every Hankel ratio e_k^(n) (and by every S_n), not only by the J pivots, and
on the verifier distribution about a quarter of all shots hit a zero divisor.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from vqcc.dqi_decoder_model import Field


class GF:
    """Vectorised GF(2^d) arithmetic with the repo's field (alpha = 2, MODULI)."""

    def __init__(self, f: Field):
        self.f = f
        self.p = f.p
        self.order = f.p.order
        self.exp = np.array(f.exp + f.exp[:2], dtype=np.int64)
        self.log = np.array(f.log, dtype=np.int64)

    def mul(self, a, b):
        a = np.asarray(a)
        b = np.asarray(b)
        return np.where((a != 0) & (b != 0), self.exp[self.log[a] + self.log[b]], 0)

    def inv(self, a):
        a = np.asarray(a)
        return np.where(a != 0, self.exp[(self.order - self.log[a]) % self.order], 0)


@dataclasses.dataclass
class Cost:
    """Static (shot-independent) gate counts of what the circuit would run."""

    products: int = 0         # target ^= x*y: 42 AND (mul42)
    ctrl_products: int = 0    # the same, controlled by one flag: 2 ANDs per term (84)
    inverses: int = 0         # streamed 66-AND inverse (deletion free)
    masked_inverses: int = 0  # inverse with the output masked by a flag (+3 AND)
    zero_tests: int = 0       # 12-bit zero test: 11 AND (deletion free)
    cswap_words: int = 0      # controlled swap of one 12-bit word: 12 AND
    ands: int = 0             # loose ANDs (flag logic)

    def add(self, o: "Cost") -> "Cost":
        for k in dataclasses.fields(self):
            setattr(self, k.name, getattr(self, k.name) + getattr(o, k.name))
        return self

    def toffoli(self, mul_t: int = 42, inv_t: int = 66) -> int:
        return (self.products * mul_t + self.ctrl_products * 2 * mul_t
                + self.inverses * inv_t + self.masked_inverses * (inv_t + 3)
                + self.zero_tests * 11 + self.cswap_words * 12 + self.ands)


# ----------------------------------------------------------------------------------------------
# decisions


@dataclasses.dataclass
class Decision:
    inside: np.ndarray   # bool [B]: level inside a longer block (suppressed, identity)
    off: np.ndarray      # int [B]: leading zero markers used (0..cap)
    null: np.ndarray     # bool [B]: active level with an all-zero window (identity, no block)


def level_decision(W: np.ndarray, k: int, nxt: np.ndarray, cap: int):
    """Decision of level k given the parse pointer ``nxt`` (next block start); returns new nxt.

    Reads only W[2k .. 2k+o] (o = offset found), which neither this level nor any later level
    modifies.  In a circuit ``nxt - 2k`` is a 2-bit coherent counter; the reverse pass
    recomputes it from the final tape (charged in ``scripts/dqi_pmj_costs.py``).
    """

    n = W.shape[1]
    p = 2 * k
    B = W.shape[0]
    inside = nxt > p
    off = np.zeros(B, dtype=np.int64)
    found = np.zeros(B, dtype=bool)
    for o in range(cap + 1):
        if p + o >= n:
            break
        hit = ~found & (W[:, p + o] != 0)
        off = np.where(hit, o, off)
        found |= hit
    act = ~inside
    null = act & ~found
    off = np.where(act & found, off, 0)
    new = np.where(inside, nxt, np.where(found, p + 2 * (off + 1), p + 2))
    return Decision(inside, off, null), new


def parse(W: np.ndarray, cap: int) -> list:
    """All level decisions of a final tape (what the reverse pass recomputes)."""

    nxt = np.zeros(W.shape[0], dtype=np.int64)
    out = []
    for k in range((W.shape[1] + 1) // 2):
        d, nxt = level_decision(W, k, nxt, cap)
        out.append(d)
    return out


# ----------------------------------------------------------------------------------------------
# the level op


def _rotate(W: np.ndarray, p: int, off: np.ndarray, sign: int) -> None:
    for o in range(1, int(off.max(initial=0)) + 1):
        m = off == o
        if m.any():
            W[m, p:] = np.roll(W[m, p:], -sign * o, axis=1)


def level_cost(N: int, cap: int) -> Cost:
    """Static cost of one level on an active suffix of N words (what ``j_level`` counts)."""

    c = Cost()
    c.zero_tests += min(cap + 1, N)
    c.masked_inverses += 1
    if cap:
        c.cswap_words += 2 * cap * max(N - 1, 0)
        c.ands += 4

    def tgt(i):
        if cap and i >= N - cap:
            c.ctrl_products += 1
        else:
            c.products += 1

    for kk in range(1, N):
        if 2 * kk + 1 > N - 1:
            break
        c.products += 1
        for i in range(2 * kk + 1, N):
            tgt(i)
    for kk in range(N - 1, 0, -1):
        if 2 * kk > N - 1:
            continue
        c.products += 1
        tgt(2 * kk)
        for i in range(2 * kk + 1, N):
            tgt(i)
    return c


def j_level(gf: GF, W: np.ndarray, k: int, d: Decision, cap: int, cost: Cost | None = None) -> None:
    """Level k in place (see module doc).  Its own inverse given the same decision."""

    n = W.shape[1]
    p = 2 * k
    if p >= n:
        return
    off = np.where(d.inside, 0, d.off)
    _rotate(W, p, off, +1)
    N = n - p
    g = np.where(d.inside, 0, gf.inv(W[:, p]))
    limit = n - off   # targets at index >= limit are frozen (rotated-in zero markers)

    def target(i: int, val: np.ndarray) -> None:
        t = p + i
        if cap and t >= n - cap:
            W[:, t] ^= np.where(t < limit, val, 0)
        else:
            W[:, t] ^= val

    for kk in range(1, N):                      # factorisation, ascending
        if 2 * kk + 1 > N - 1:
            break
        w = gf.mul(W[:, p + kk], g)
        for i in range(2 * kk + 1, N):
            target(i, gf.mul(w, W[:, p + i - kk]))
    for kk in range(N - 1, 0, -1):              # rebuild of the inverse, descending
        if 2 * kk > N - 1:
            continue
        w = gf.mul(W[:, p + kk], g)
        target(2 * kk, gf.mul(w, W[:, p + kk]))
        for i in range(2 * kk + 1, N):
            target(i, gf.mul(w, W[:, p + i - kk]))
    _rotate(W, p, off, -1)
    if cost is not None:
        cost.add(level_cost(N, cap))


def j_forward(gf: GF, S, cap: int = 1, cost: Cost | None = None):
    """S [B, n] (or [n]) -> (J-tape [B, n], decisions per level)."""

    W = np.array(S, dtype=np.int64, copy=True)
    if W.ndim == 1:
        W = W[None, :]
    nxt = np.zeros(W.shape[0], dtype=np.int64)
    decs = []
    for k in range((W.shape[1] + 1) // 2):
        d, nxt = level_decision(W, k, nxt, cap)
        j_level(gf, W, k, d, cap, cost)
        decs.append(d)
    return W, decs


def decisions_equal(a, b) -> np.ndarray:
    """Per row: do two decision lists agree (inside and offset at every level)?"""

    ok = np.ones(a[0].inside.shape[0], dtype=bool)
    for x, y in zip(a, b):
        ok &= (x.inside == y.inside) & (x.off == y.off)
    return ok


def j_reverse(gf: GF, W, cap: int = 1, cost: Cost | None = None):
    """Exact inverse of ``j_forward``: decisions recomputed from the final tape."""

    W = np.array(W, dtype=np.int64, copy=True)
    if W.ndim == 1:
        W = W[None, :]
    decs = parse(W, cap)
    for k in reversed(range(len(decs))):
        j_level(gf, W, k, decs[k], cap, cost)
    return W


# ----------------------------------------------------------------------------------------------
# blocks and reference continuants (out of place, for checking)


def blocks(W_row, cap: int) -> list:
    """[(start, gap)] of one final tape row (real blocks only; null levels skipped)."""

    W = np.asarray(W_row, dtype=np.int64)[None, :]
    out = []
    for k, d in enumerate(parse(W, cap)):
        if not d.inside[0] and not d.null[0]:
            out.append((2 * k, int(d.off[0])))
    return out


def regular_layout(W_row, cap: int) -> bool:
    """True when the real blocks are 0, 2, 4, ... with gap 0 followed only by null levels."""

    b = blocks(W_row, cap)
    return all(s == 2 * i and g == 0 for i, (s, g) in enumerate(b))


def _pmul(f, a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                if y:
                    out[i + j] ^= f.mul(x, y)
    return out


def _padd(a, b):
    m = max(len(a), len(b))
    return [(a[i] if i < len(a) else 0) ^ (b[i] if i < len(b) else 0) for i in range(m)]


def _trim(a):
    a = list(a)
    while len(a) > 1 and a[-1] == 0:
        a.pop()
    return a


def cf_from_tape(gf: GF, W_row, cap: int) -> list:
    """Monic CF data [(c_i, Q_i)] of one final tape row (Q_i coefficients low -> high in x)."""

    f = gf.f
    W = [int(x) for x in W_row]
    n = len(W)
    out = []
    prev = None
    for (s, g) in blocks(W_row, cap):
        gam = W[s + g]
        d = g + 1
        ig = f.inv(gam)
        vs = [f.mul(W[s + g + j], ig) if s + g + j < n else 0 for j in range(1, d + 1)]
        Q = [0] * (d + 1)
        Q[d] = 1
        for j in range(1, d + 1):
            Q[d - j] = vs[j - 1]
        c = gam if prev is None else f.mul(gam, f.inv(prev))
        out.append((c, Q))
        prev = gam
    return out


def sigma_omega_from_tape(gf: GF, W_row, cap: int):
    """(sigma[0..t], Omega[0..t-1]) in z-form from one final tape row (out of place)."""

    f = gf.f
    t = len(W_row) // 2
    M, N = [1], [0]
    for (c, Q) in reversed(cf_from_tape(gf, W_row, cap)):
        M, N = _padd(_pmul(f, Q, M), N), [f.mul(c, x) for x in M]
    M, N = _trim(M), _trim(N)
    nu = len(M) - 1
    sigma = [0] * (t + 1)
    for e, x in enumerate(M):
        if nu - e <= t:
            sigma[nu - e] = x
    omega = [0] * t
    for e, x in enumerate(N):
        if x and 0 <= nu - 1 - e < t:
            omega[nu - 1 - e] = x
    return sigma, omega


def sigma_batch_regular(gf: GF, W: np.ndarray) -> np.ndarray:
    """sigma [B, t+1] (z-form) for rows with a regular layout (vectorised continuants).

    Den_{i+1} = Q_i Den_i + c_i Den_{i-1} in x-form; a null level gives Q = x, c = 0 (Den only
    shifts).  Rows with gap blocks must use ``sigma_omega_from_tape``.
    """

    B, n = W.shape
    L = n // 2
    den_prev = np.zeros((B, L + 2), dtype=np.int64)
    den = np.zeros((B, L + 2), dtype=np.int64)
    den[:, 0] = 1
    gprev = None
    for i in range(L):
        gam = W[:, 2 * i]
        a = gf.mul(W[:, 2 * i + 1], gf.inv(gam))
        c = gam if gprev is None else gf.mul(gam, gf.inv(gprev))
        nxt = np.zeros_like(den)
        nxt[:, 1:] ^= den[:, :-1]
        nxt ^= gf.mul(a[:, None], den)
        nxt ^= gf.mul(c[:, None], den_prev)
        den_prev, den = den, nxt
        gprev = gam
    return den[:, :L + 1][:, ::-1]


# ----------------------------------------------------------------------------------------------
# in-place continuants (scalar, op log)


class Dirty(Exception):
    """An in-place step would leave an ancilla dirty (only outside the promised inputs)."""


class OpLog:
    """Word-level reversible ops on one tape row, with exact undo.

    Scalars are given as (slot, invert): they are re-read from the tape when the op is undone,
    exactly as the circuit recomputes them, so a wrong schedule shows up as a failed undo.
    """

    def __init__(self, gf: GF, W_row):
        self.f = gf.f
        self.W = [int(x) for x in W_row]
        self.log = []
        self.cost = Cost()

    def _scalar(self, slot, invert):
        v = self.W[slot]
        return self.f.inv(v) if invert else v

    def xor_mul(self, t, a, b):
        """W[t] ^= W[a] * W[b]."""
        assert t != a and t != b
        self.W[t] ^= self.f.mul(self.W[a], self.W[b])
        self.log.append(("xm", t, a, b))
        self.cost.products += 1

    def xor(self, t, a):
        assert t != a
        self.W[t] ^= self.W[a]
        self.log.append(("x", t, a))

    def scale(self, t, slot, invert):
        """W[t] := s W[t] in place with s = W[slot] (or its inverse), s != 0: 2 products."""
        assert t != slot
        s = self._scalar(slot, invert)
        if s == 0:
            raise Dirty(f"in-place scaling of slot {t} by 0")
        self.W[t] = self.f.mul(self.W[t], s)
        self.log.append(("sc", t, slot, invert))
        self.cost.products += 2

    def undo_all(self):
        f = self.f
        for op in reversed(self.log):
            if op[0] == "xm":
                _, t, a, b = op
                self.W[t] ^= f.mul(self.W[a], self.W[b])
            elif op[0] == "x":
                self.W[op[1]] ^= self.W[op[2]]
            else:
                _, t, slot, invert = op
                s = self._scalar(slot, invert)
                self.W[t] = f.mul(self.W[t], f.inv(s))
        self.log = []
        return list(self.W)


def continuants_inplace(gf: GF, W_row, cap: int):
    """J-tape row -> (OpLog, layout); ``[ops.W[i] for i in layout]`` = sigma_1..t, Omega_0..t-1.

    ``layout`` is a relabel (free for regular shots; a gap shot moves words, which the circuit
    does with controlled swaps, see the costs script).  Raises ``Dirty`` for tapes outside the
    promise (a null level before a real block).
    """

    n = len(W_row)
    t = n // 2
    ops = OpLog(gf, W_row)
    W = ops.W
    blk = blocks(W_row, cap)
    ends = [s + 2 * (g + 1) for (s, g) in blk]
    if any(blk[i][0] != (ends[i - 1] if i else 0) for i in range(len(blk))):
        raise Dirty("null level before a real block")
    end = ends[-1] if blk else 0
    if end > n:
        raise Dirty("last block runs past the tape")
    # ---- normalise in place: quotient words /gamma_i, then gamma_i/gamma_{i-1} (descending i)
    for (s, g) in blk:
        for j in range(1, g + 2):
            ops.scale(s + g + j, s + g, True)
        ops.cost.inverses += 1
    for i in range(len(blk) - 1, 0, -1):
        (s, g), (ps, pg) = blk[i], blk[i - 1]
        ops.scale(s + g, ps + pg, True)
        ops.cost.inverses += 1
    # ---- tail-first recurrence
    pool = list(range(end, n))       # zero words of the terminated tail
    M = []                            # M = 1: slots of the non-leading coefficients x^0..
    N = []                            # N = 0
    for _ in range(t - sum(g + 1 for (_, g) in blk)):   # trailing null levels: M := x M
        slot = pool.pop()
        if W[slot] != 0:
            raise Dirty("nonzero word in the terminated tail")
        M = [slot] + M
    for (s, g) in reversed(blk):
        d = g + 1
        cslot = s + g
        vslot = [s + g + j for j in range(1, d + 1)]   # v_1..v_d
        pool.extend(range(s, s + g))                   # zero markers are free slots
        degM = len(M)
        low = list(N) + [pool.pop() for _ in range(degM - len(N))]
        # lower coefficients e < degM of M' = Q M + N (Q = x^d + sum_j v_j x^(d-j))
        for e in range(degM):
            T = low[e]
            if e - d >= 0:
                ops.xor(T, M[e - d])
            for j in range(1, d + 1):
                idx = e - d + j
                if 0 <= idx < degM:
                    ops.xor_mul(T, vslot[j - 1], M[idx])
        # top coefficients e = degM + d - j live in v_j's slot (it already holds v_j * 1)
        for j in range(d, 0, -1):
            T = vslot[j - 1]
            e = degM + d - j
            if e - d >= 0:
                ops.xor(T, M[e - d])
            for jj in range(1, j):
                idx = degM - j + jj
                if 0 <= idx < degM:
                    ops.xor_mul(T, vslot[jj - 1], M[idx])
        newM = low + [vslot[j - 1] for j in range(d, 0, -1)]
        # N' = c M: scale M's slots by c in place, c's word is N's leading coefficient
        for sl in M:
            ops.scale(sl, cslot, False)
        N = list(M) + [cslot]
        M = newM
    # ---- canonical relabel
    layout = [M[t - j] for j in range(1, t + 1)]
    for j in range(t):
        e = t - 1 - j
        layout.append(N[e] if e < len(N) else pool.pop())
    assert len(set(layout)) == n
    return ops, layout


# ----------------------------------------------------------------------------------------------
# Codex's qd schedule: how often does it divide by zero?


def qd_zero_events(gf: GF, S: np.ndarray, weights: np.ndarray) -> dict:
    """Progressive qd table from the moments S: count fragile zero divisors per shot.

    q_1^(m) = S_{m+1}/S_m; e_k^(m) = q_k^(m+1) - q_k^(m) + e_{k-1}^(m+1);
    q_{k+1}^(m) = q_k^(m+1) e_k^(m+1) / e_k^(m).  A division by S_m (m <= n-2) or by e_k^(m)
    with k < nu is fragile (the e column k = nu vanishes identically: that is termination,
    not counted).  Returns per-shot booleans.
    """

    B, n = S.shape
    zs = (S[:, : n - 1] == 0) & (weights[:, None] > 0)
    s_zero = zs.any(axis=1)
    q = gf.mul(S[:, 1:], gf.inv(S[:, :-1]))
    e_prev = np.zeros((B, n), dtype=np.int64)
    e_zero = np.zeros(B, dtype=bool)
    for k in range(1, n // 2 + 1):
        L = q.shape[1] - 1
        if L <= 0:
            break
        e = q[:, 1:] ^ q[:, :-1] ^ e_prev[:, 1:L + 1]
        Lq = L - 1
        if Lq <= 0:
            break
        div = e[:, :Lq]
        e_zero |= ((div == 0) & (k < weights)[:, None]).any(axis=1)
        q = gf.mul(gf.mul(q[:, 1:Lq + 1], e[:, 1:Lq + 1]), gf.inv(div))
        e_prev = e
    return dict(s_zero=s_zero, e_zero=e_zero, any=s_zero | e_zero)


# ----------------------------------------------------------------------------------------------
# block-Moebius identity (design check for the unbuilt O(n^2) variant; out of place)


def block_matrix(gf: GF, Wf, k: int, m: int):
    """Composite [[P1, P2], [P3, P4]] of the regular levels k..k+m-1 of a final tape row.

    Per level A_i = gamma_i^2 / (Qt_i + A_{i+1}), i.e. the Moebius matrix [[0, g^2], [1, Qt]]
    with Qt = gamma x + beta (polynomials low -> high in x).
    """

    f = gf.f
    P = [[[1], [0]], [[0], [1]]]
    for i in range(k, k + m):
        gam, beta = int(Wf[2 * i]), int(Wf[2 * i + 1])
        L = [[[0], [f.mul(gam, gam)]], [[1], [beta, gam]]]
        P = [[_trim(_padd(_pmul(f, P[r][0], L[0][c]), _pmul(f, P[r][1], L[1][c])))
              for c in range(2)] for r in range(2)]
    return P


def block_tail(gf: GF, A, P):
    """A_{i+m} from the raw active series A (A[j-1] = coefficient of x^-j) and the block
    matrix: A_{i+m} = (Delta / Dn - P4) / P3 with Dn = P3 A - P1, Delta = det (constant).

    Returns (tail coefficients x^-1.., checks) with checks = dict of identity residues that
    must all be 0: the vanishing x^-j part of Dn for j < m, the cancelled top of
    Delta/Dn - P4, and the non-constant part of Delta.
    """

    f = gf.f
    (P1, P2), (P3, P4) = P
    N = len(A)
    m = len(P3)            # deg P3 = m - 1
    det = _trim(_padd(_pmul(f, P1, P4), _pmul(f, P2, P3)))
    chk = {"det_nonconst": int(any(det[1:]))}
    Delta = det[0]

    def Acoef(j):
        return int(A[j - 1]) if 1 <= j <= N else None

    def dn(j):  # coefficient of x^-j of P3 A (j >= 1)
        acc = 0
        for i, c in enumerate(P3):
            a = Acoef(j + i)
            if a is None:
                return None
            acc ^= f.mul(c, a)
        return acc

    chk["dn_low"] = int(any(dn(j) for j in range(1, m)))
    d = []
    j = m
    while dn(j) is not None:
        d.append(dn(j))
        j += 1
    T = len(d)               # N - 2m + 2
    inv0 = f.inv(d[0])
    e = [0] * T              # (sum d_t y^t)^-1
    e[0] = inv0
    for t in range(1, T):
        acc = 0
        for s in range(1, t + 1):
            acc ^= f.mul(d[s], e[t - s])
        e[t] = f.mul(acc, inv0)
    E = [f.mul(Delta, x) for x in e]       # coefficient of x^(m - t)
    F = list(E)
    for t in range(T):
        ex = m - t
        if 0 <= ex < len(P4):
            F[t] ^= P4[ex]
    chk["top"] = int(F[0] != 0 or (T > 1 and F[1] != 0))
    # F = sum_{t>=2} F[t] x^(m-t);  A' = F / P3, A' = sum_{s>=1} a_s x^-s
    lead = P3[m - 1]
    il = f.inv(lead)
    rem = {m - t: F[t] for t in range(2, T)}
    out = []
    for s in range(1, T - 1):
        ex = m - 1 - s            # leading exponent of the remainder to cancel
        a = f.mul(rem.get(ex, 0), il)
        out.append(a)
        if a:
            for i, c in enumerate(P3):
                key = ex - (m - 1) + i
                rem[key] = rem.get(key, 0) ^ f.mul(a, c)
    return out, chk
