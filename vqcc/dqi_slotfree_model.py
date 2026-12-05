"""Classical register-level model of the slot-free Berlekamp-Massey decoder (dqi round 4).

Pure Python; it performs exactly what ``vqcc/dqi_circuit.py`` builds with
``DqiParams(bm="slotfree")`` (same static windows, same cyclic ``Bt`` window, same stack), so the
circuit can be checked against it and every approximation can be measured on many shots
without a simulator.

Why a new BM.  The round-3 decoder keeps every discrepancy ("slot", 840 qubits) and every swap
flag (69) as garbage until the reverse pass.  Here the BM state is only ``(Lam, Bt, D, stack)``:

* ``D = r - 2L`` (signed, stored offset in ``dbits`` bits: ``Dreg = D + 2^(dbits-1)``, see :func:`dgeom`) replaces ``L``.
  Range: ``D >= -36`` and ``D <= 70 - 2*nu``.  The default 7 bits (``dbits=7``; exact: 8) wrap
  only for ``nu <= 3`` errors (verifier probability 7e-21), and only in the last rounds, where the
  discrepancies are already 0: the wrapped D looks like ``D <= -2``, so those rounds are false
  push rounds that push 0.  One fails (Dirty, value error) if it evicts a NONZERO stack entry (a
  genuine earlier push: e.g. ``{1574: 3071, 179: 3193}`` pushes at round 2 and its false push at
  round 68 evicts that alpha) or if it meets ``Bt_0 != 0`` (replace-flag erasure).
  ``scripts/dqi_dreg_wrap.py 30000``: 5 of 30,000 random 2-error inputs fail, all by eviction;
  0 for nu = 0, 1, 3, 4, 5.
* Tie -> REPLACE: a round with ``Delta != 0`` replaces (length change, ``B := Lam``) when
  ``D >= -1`` instead of the textbook ``D >= 0``.  At ``D = -1`` (``2L = r + 1``) the new length
  ``r + 1 - L`` equals ``L``, so both choices are valid BM runs; replacing keeps ``D`` in
  ``{0, -1}`` on generic shots, so almost every nonzero round is a replace.  Replace:
  ``D := -D - 1`` (= bitwise NOT of ``Dreg``); otherwise ``D := D + 1``.
* No ``b`` (old discrepancy) register.  Invariant ``Lam_0 * delta = 1`` (``delta`` = discrepancy
  of the last replace, 1 at the start): a replace multiplies the update by ``delta/Delta``, so
  ``Lam_0`` becomes ``1/Delta``.  So ``alpha = Delta * Lam_0`` is the textbook ratio
  ``Delta/delta``; the update is ``Lam += m * Bt`` with ``m = alpha`` (retain) or, after the
  swap ``Lam <-> Bt``, ``m = 1/alpha`` (replace; the result is the textbook locator times
  ``delta/Delta``, a nonzero scalar, so roots and Forney are unchanged).

Per round ``r`` (forward), with the registers the circuit uses::

    Dl  = sum_{i <= dwin(r)} Lam_i S_{r-i}         fresh; MBU-erased at once after A (bilinear)
    A   = Dl * Lam_0                               fresh (alpha)
    s   = (D <= -2)                                fresh qubit; = push flag
    f   = (A != 0) and not s                       fresh qubit; replace flag
    Y   = 1/A (readable in-place inverse);  if f: swap(A, Y)   A's qubits hold M = f ? 1/A : A
    if f: swap(Lam_i, Bt_i), i <= swin(r)
    Lam_i ^= M * Bt_i, i <= uwin(r)
    if f: swap(A, Y) back;  delete Y
    if s: rotate the stack by one; swap(A, stack[0])           (push alpha; 0 on a zero round)
    s erased (comparator again)
    G   = f ? 1/Lam_0 : 0  (masked inverse);  now A == Bt_0 * G  -> A MBU-erased
    D update;  f erased: f == (Bt_0 != 0) and (D_new <= 0)
    Bt := x * Bt                                    cyclic relabel, no gates

Why the erasures are exact (promise: syndromes of <= t errors, exact windows):

* ``A == Bt_0 * G``.  Replace: ``Bt_0`` holds the old ``Lam_0`` and the new ``Lam_0`` is
  ``m * Lam_0_old = Lam_0_old / A`` so ``Bt_0 * G = A``.  No replace: ``G = 0`` and ``A = 0``
  (zero round) or ``A`` was pushed (``s`` round).  Holds algebraically; it fails only when the
  stack overflows (the swap brings back an old nonzero entry).
* ``f == (Bt_0 != 0) and (D_new <= 0)``.  Replace: ``D_old >= -1`` so ``D_new = -D_old-1 <= 0``
  and ``Bt_0 = Lam_0_old != 0`` (``Lam_0 != 0`` always).  No replace: ``Bt_0`` is the old
  ``Bt_0``, which is 0 because ``Bt`` was shifted at the end of the previous round, unless the
  cyclic window wrapped; a wrap needs ``deg(x^k B) = r + 1 - L >= t + 1``, i.e.
  ``D_old >= t - L >= 0`` and ``D_new >= 1``.
* Reverse pass: ``f`` from the formula above, then ``D_old``, ``s``, ``G``, ``A = Bt_0 * G``
  (product), pop, ``Y``, ``M``, the update and the swap undone, ``f`` and ``s`` uncomputed from
  ``A`` and ``D_old``, ``Dl`` recomputed and ``A`` MBU-erased.  A retain round with
  ``Delta != 0`` (only possible when ``D <= -2``, i.e. after a zero discrepancy before
  convergence) loses ``alpha``; that is what the stack keeps.  A zero round with ``D <= -2``
  pushes 0.

Approximations (``SlotFreeOptions``), every one measured by ``scripts/dqi_slotfree_rates.py``:

* ``depth``: stack entries (12 qubits each).  An overflow (a push that evicts a nonzero entry)
  corrupts a shot (value error, see the A erasure above).  ``depth = t - 1`` (34) is exact for
  every promised input and no smaller depth is (:func:`exact_depth`); the default 1 is not.
* ``dslack``: d-sum window ``i <= ceil(r/2) + dslack`` instead of ``min(r, t)``; exact while
  ``L_r <= ceil(r/2) + dslack`` (``L_r > (r+1)/2`` needs ``D_r <= -2``).
* ``sslack``: swap window ``i <= ceil(r/2) + 1 + sslack`` instead of ``min(r+1, t)``; exact on
  every shot whose replace rounds have ``D_r <= 1 + 2*sslack`` (generic shots: ``D_r in {0,-1}``).
* The update window ``uwin(r) = ceil(r/2)`` is exact (replace: ``deg Lam_old <= L_r <= ceil(r/2)``
  since ``2L_r <= r + 1``; retain with ``Delta != 0``: ``2L_r >= r + 2`` so ``deg Bt <= r + 1 - L_r
  <= floor(r/2)``).
``None`` for a slack means the exact (full) window; :func:`exact_options` is the exact decoder.

What a failure looks like: an erasure identity that fails leaves an ancilla dirty, so the shot
is a VALUE error.  It usually also carries a phase fault (the MBU correction of the failed
erasure is omitted, so the HMR adds a measurement-dependent phase), but the verifier counts a
phase error only on value-clean shots, so that fault is never counted separately.  A clean wrong
locator (narrow windows only) is not a value error; its phase is that of the wrongly decoded
error (wrong with probability ~1/2).
"""

from __future__ import annotations

import dataclasses

from vqcc.dqi_decoder_model import Field, Params

@dataclasses.dataclass(frozen=True)
class SlotFreeOptions:
    depth: int = 1
    dslack: int | None = 1
    sslack: int | None = 0
    dbits: int | None = 7  # Dreg width; None = exact (no wrap for any input)


def dgeom(n: int, o: SlotFreeOptions) -> tuple[int, int, int]:
    """``(bits, off, mask)`` of the D register: ``Dreg = D + off (mod 2^bits)``, off = 2^(bits-1).

    Replace = bitwise NOT (D -> -D-1); push round ``D <= -2 <=> Dreg < off - 1``; the reverse
    replace test ``D_new <= 0 <=> Dreg < off + 1``.  Exact width: D stays in [-(n+1), n]."""

    bits = o.dbits if o.dbits is not None else (n + 1).bit_length() + 1
    return bits, 1 << (bits - 1), (1 << bits) - 1


def dwin(r: int, t: int, o: SlotFreeOptions) -> int:
    top = min(r, t)
    if o.dslack is None:
        return top
    return min(top, (r + 1) // 2 + o.dslack)


def swin(r: int, t: int, o: SlotFreeOptions) -> int:
    top = min(r + 1, t)
    if o.sslack is None:
        return top
    return min(top, (r + 1) // 2 + 1 + o.sslack)


def uwin(r: int, t: int) -> int:
    return min((r + 1) // 2, t)


class Dirty(Exception):
    """An erasure identity failed: the circuit would leave an ancilla dirty (value error)."""


@dataclasses.dataclass
class State:
    lam: list
    bt: list
    dreg: int
    stack: list


def initial_state(p: Params, o: SlotFreeOptions) -> State:
    W = p.t + 1
    lam = [0] * W
    lam[0] = 1
    bt = [0] * W
    bt[1 % W] = 1
    return State(lam, bt, dgeom(p.n, o)[1], [0] * o.depth)


def _disc(f: Field, lam, S, r, top):
    d = 0
    for i in range(top + 1):
        d ^= f.mul(lam[i], S[r - i])
    return d


def forward_round(f: Field, st: State, S, r: int, o: SlotFreeOptions, info=None) -> None:
    p = f.p
    t, W = p.t, p.t + 1
    lam, bt = st.lam, st.bt
    _, DOFF, DMASK = dgeom(p.n, o)
    dl = _disc(f, lam, S, r, dwin(r, t, o))
    A = f.mul(dl, lam[0])
    s = st.dreg < DOFF - 1
    fl = (A != 0) and not s
    M = f.inv(A) if fl else A
    if fl:
        for i in range(swin(r, t, o) + 1):
            lam[i], bt[i] = bt[i], lam[i]
    for i in range(uwin(r, t) + 1):
        lam[i] ^= f.mul(M, bt[i])
    if s:
        st.stack = [st.stack[-1]] + st.stack[:-1]
        A, st.stack[0] = st.stack[0], A
    G = f.inv(lam[0]) if fl else 0
    if A != f.mul(bt[0], G):
        raise Dirty(f"round {r}: A erasure (stack overflow?)")
    st.dreg = (~st.dreg & DMASK) if fl else (st.dreg + 1) & DMASK
    if fl != (bt[0] != 0 and st.dreg < DOFF + 1):
        raise Dirty(f"round {r}: replace-flag erasure")
    st.bt = [bt[(k - 1) % W] for k in range(W)]
    if info is not None:
        info.append((r, dl, fl, s))


def reverse_round(f: Field, st: State, S, r: int, o: SlotFreeOptions) -> None:
    p = f.p
    t, W = p.t, p.t + 1
    st.bt = [st.bt[(k + 1) % W] for k in range(W)]
    lam, bt = st.lam, st.bt
    _, DOFF, DMASK = dgeom(p.n, o)
    fl = bt[0] != 0 and st.dreg < DOFF + 1
    st.dreg = (~st.dreg & DMASK) if fl else (st.dreg - 1) & DMASK
    s = st.dreg < DOFF - 1
    G = f.inv(lam[0]) if fl else 0
    A = f.mul(bt[0], G)
    if s:
        A, st.stack[0] = st.stack[0], A
        st.stack = st.stack[1:] + [st.stack[0]]
    M = f.inv(A) if fl else A
    for i in range(uwin(r, t) + 1):
        lam[i] ^= f.mul(M, bt[i])
    if fl:
        for i in range(swin(r, t, o) + 1):
            lam[i], bt[i] = bt[i], lam[i]
    if fl != ((A != 0) and not s):
        raise Dirty(f"reverse round {r}: flag uncompute")
    dl = _disc(f, lam, S, r, dwin(r, t, o))
    if A != f.mul(dl, lam[0]):
        raise Dirty(f"reverse round {r}: A erasure")


def exact_depth(t: int) -> int:
    """The smallest stack depth that is exact for EVERY promised input (<= t errors): ``t - 1``.

    Proof.  Exact windows and width make every round a valid BM step, so ``L`` runs through the
    linear complexities of the syndrome prefixes; ``L`` never decreases and ends at
    ``nu <= t`` (n = 2t syndromes of nu <= t errors).  Push rounds are the rounds with
    ``D = r - 2L <= -2``.  A replace at round r with ``D_old = r - 2L`` jumps the length by
    ``dL = r + 1 - 2L = D_old + 1`` and leaves ``D = -D_old - 1 = -dL`` at round r + 1; a push
    round never replaces (``f = A != 0 and not s``) and adds 1 to ``D``, so the jump is followed
    by exactly ``dL - 1`` push rounds (fewer if the rounds run out) and a tie replace (dL = 0)
    by none.  Total push rounds <= sum over positive jumps of (dL - 1) <= nu - 1 <= t - 1.  The
    stack never pops in the forward pass, so push k evicts push k - depth; depth t - 1 never
    evicts.  Tight: :func:`max_jump_error` (S_0 .. S_{t-2} = 0) jumps 0 -> t at round t - 1 and
    then pushes in all t - 1 rounds t .. 2t - 2; whenever its first pushed alpha is nonzero (the
    generic case) depth t - 2 evicts it (``tests/test_dqi_slotfree_model.py``,
    ``scripts/dqi_stack_bound.py``).  n = 70: 34."""

    return max(1, t - 1)


def exact_options(t: int) -> SlotFreeOptions:
    """The exact slot-free decoder: depth ``t - 1``, full windows, exact D width."""

    return SlotFreeOptions(depth=exact_depth(t), dslack=None, sslack=None, dbits=None)


def push_trace(f: Field, S) -> list:
    """``[(r, alpha != 0)]`` for every push round of the exact decoder (no overflow possible)."""

    info = []
    bm_forward(f, S, exact_options(f.p.t), info)
    return [(r, dl != 0) for r, dl, _, s in info if s]


def required_depth(f: Field, S) -> int:
    """Smallest depth whose forward pass evicts only zero entries (exact windows and width).

    Push k evicts push k - depth, so every push before the last ``depth`` ones must carry
    ``alpha = 0``: the answer is the number of push rounds from the first nonzero one on
    (0 if none; the circuit needs depth >= 1 anyway)."""

    tr = push_trace(f, S)
    first = next((k for k, (_, nz) in enumerate(tr) if nz), len(tr))
    return len(tr) - first


def max_jump_error(f: Field, positions) -> dict:
    """An error on ``w = len(positions)`` positions with ``S_0 = ... = S_{w-2} = 0``.

    ``S_i = sum_j v_j X_j^(i+1)``; with ``u_j = v_j X_j = 1 / prod_{k != j} (X_j + X_k)`` (the
    Vandermonde kernel) ``sum_j u_j X_j^i = 0`` for ``i < w - 1`` and ``= 1`` for ``i = w - 1``.
    BM sees w - 1 zero discrepancies, jumps 0 -> w at round w - 1 and then has w - 1 push rounds."""

    xs = [f.exp[j % f.p.order] for j in positions]
    out = {}
    for j, x in zip(positions, xs):
        den = 1
        for y in xs:
            if y != x:
                den = f.mul(den, x ^ y)
        out[j] = f.inv(f.mul(den, x))
    return out


def bm_forward(f: Field, S, o: SlotFreeOptions = SlotFreeOptions(), info=None) -> State:
    st = initial_state(f.p, o)
    for r in range(f.p.n):
        forward_round(f, st, S, r, o, info)
    return st


def bm_reverse(f: Field, st: State, S, o: SlotFreeOptions = SlotFreeOptions()) -> State:
    for r in reversed(range(f.p.n)):
        reverse_round(f, st, S, r, o)
    return st


def is_initial(p: Params, o: SlotFreeOptions, st: State) -> bool:
    ini = initial_state(p, o)
    return (st.lam, st.bt, st.dreg, st.stack) == (ini.lam, ini.bt, ini.dreg, ini.stack)


def locator(f: Field, error: dict) -> list:
    """Textbook locator prod_j (1 + X_j x), X_j = alpha^j, coefficients 0..t."""

    poly = [1]
    for j in error:
        x = f.exp[j % f.p.order]
        nxt = poly + [0]
        for i in range(len(poly)):
            nxt[i + 1] ^= f.mul(poly[i], x)
        poly = nxt
    return (poly + [0] * (f.p.t + 1))[: f.p.t + 1]


def proportional(f: Field, a, b) -> bool:
    """a == c * b for some nonzero c (both with a nonzero constant term)."""

    if a[0] == 0 or b[0] == 0:
        return False
    return all(f.mul(x, b[0]) == f.mul(y, a[0]) for x, y in zip(a, b))
