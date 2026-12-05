"""A 42-AND multiplier for kickmix's polynomial-basis ``GF(2^12)`` (own design).

``ixor_mul42(builder, x, y, target)`` performs ``target ^= x * y`` with 42 ``init_and`` (the
only Toffoli-class gates), CNOTs, and 42 ``del_and`` (X-basis ``HMR`` + a classically
conditioned ``CZ``: measurement-based uncomputation, 0 Toffoli).  kickmix's own
``ixor_gf2_mul`` / ``init_gf2_mul`` cost 63 Toffoli.

Construction (a bilinear algorithm of rank 42; derivation reproduced by the tests):

* kickmix's ``GF(4096) = GF(2)[X] / (X^12 + X^6 + X^4 + X + 1)`` (modulus 4179) is mapped
  GF(2)-linearly onto ``K = GF(8)[z] / (z^4 + z^3 + 1)`` with ``GF(8) = GF(2)[r] / (r^3+r+1)``
  (``X -> theta``, a root of the modulus in K).  Each operand becomes a degree < 4 polynomial
  ``A(z)`` over GF(8).
* The degree <= 6 product polynomial is determined by its values at the 7 points
  ``0, 1, r, r+1, r^2, r^2+1, infinity`` of GF(8) (Toom-Cook / CRT over GF(8)).  At each point
  the value of A is three GF(2)-linear forms of the 12 operand bits.
* Each pointwise GF(8) product is the 6-AND Karatsuba formula over the forms
  ``a0, a1, a2, a0+a1, a0+a2, a1+a2``.
* Interpolation, reduction mod ``z^4 + z^3 + 1`` and the map back are linear.

Altogether ``x * y = XOR_k <f_k, x> <f_k, y> out_k`` for the 42 triples in
:data:`MUL42_TRIPLES` (a 12-bit linear form ``f_k`` used on both operands, and a 12-bit output
mask ``out_k``).  Both sides are bilinear, so equality on the 144 pairs of basis vectors proves it
for all 2^24 pairs (``tests/test_gf4096_mul.py``).

Circuit: for each product, a few in-place CNOTs on ``x`` (and identically on ``y``) make one of
its qubits hold ``<f_k, x>``; ``init_and`` of the two exposed qubits into one clean ancilla; CNOT
the ancilla into the bits ``out_k`` of ``target``; ``del_and`` with the same two exposed qubits
(they are untouched in between).  The CNOT schedule is precomputed (greedy with a one-step
rollout), and after the last product a single linear network restores ``x`` and ``y`` to the
polynomial basis.  ``x`` and ``y`` are therefore unchanged afterwards and stay in kickmix's
polynomial basis (``gf2_phase_by_product``, ``gf2_imul`` keep working on them).

Physical validity: the only measurements are the ``HMR`` inside ``del_and`` on the AND ancilla
(an MBU); its outcome only conditions a ``CZ`` phase fix-up.  No data qubit is measured.

For other field degrees the same engine runs with the schoolbook ``degree^2``-AND table
(:func:`schoolbook_triples`), which only exists so that small-field circuit tests exercise the
same code path.
"""

from __future__ import annotations

import functools
from typing import Sequence

import kickmix as km


MUL42_TOFFOLI = 42

# (form on x, form on y, output mask), all 12-bit masks over kickmix polynomial-basis bits.
# Grouped by evaluation point 0, 1, r, r+1, r^2, r^2+1, inf; inside a point the Karatsuba forms
# a0, a1, a2, a0+a1, a0+a2, a1+a2 of that point's three value bits.
MUL42_TRIPLES: tuple[tuple[int, int, int], ...] = (
    (3469, 3469, 1049), (2764, 2764, 2246), (980, 980, 3578),
    (1857, 1857, 3295), (3673, 3673, 1340), (2328, 2328, 293),
    (1421, 1421, 945), (2370, 2370, 3538), (518, 518, 3586),
    (3279, 3279, 3683), (1931, 1931, 976), (2884, 2884, 97),
    (1389, 1389, 2124), (1446, 1446, 3343), (2560, 2560, 1108),
    (203, 203, 1347), (3949, 3949, 2395), (4006, 4006, 279),
    (1159, 1159, 3738), (2698, 2698, 3174), (1894, 1894, 1180),
    (3597, 3597, 764), (993, 993, 2298), (3564, 3564, 1632),
    (3669, 3669, 1214), (580, 580, 3243), (884, 884, 1382),
    (3089, 3089, 2069), (3361, 3361, 2509), (304, 304, 3443),
    (1603, 1603, 1640), (1154, 1154, 4048), (2906, 2906, 1623),
    (705, 705, 2488), (3353, 3353, 2439), (4056, 4056, 4079),
    (1374, 1374, 3763), (2556, 2556, 2581), (22, 22, 2244),
    (3234, 3234, 1190), (1352, 1352, 721), (2538, 2538, 3170),
)


def poly_mul_int(left: int, right: int, degree: int, modulus: int) -> int:
    """Reference product in ``GF(2)[X] / modulus`` (pure Python)."""

    product = 0
    for bit in range(degree):
        if (right >> bit) & 1:
            product ^= left << bit
    for bit in range(2 * degree - 2, degree - 1, -1):
        if (product >> bit) & 1:
            product ^= modulus << (bit - degree)
    return product


def schoolbook_triples(degree: int, modulus: int) -> tuple[tuple[int, int, int], ...]:
    """``x_i y_j -> X^(i+j) mod modulus``: a rank-``degree^2`` table (small-field tests only)."""

    return tuple(
        (1 << i, 1 << j, poly_mul_int(1 << i, 1 << j, degree, modulus))
        for i in range(degree) for j in range(degree)
    )


def triples_for(field: km.GF2Field) -> tuple[tuple[int, int, int], ...]:
    if field.degree == 12 and field.modulus == 4179:
        return MUL42_TRIPLES
    return schoolbook_triples(field.degree, field.modulus)


def toffoli_count(field: km.GF2Field) -> int:
    return len(triples_for(field))


# -- precomputed in-place CNOT schedule --------------------------------------------------------


def _decompose(rows: Sequence[int], form: int) -> list[int]:
    """Indices ``I`` with ``XOR_{i in I} rows[i] == form`` (rows invertible)."""

    pivots: dict[int, tuple[int, int]] = {}
    for i, row in enumerate(rows):
        tag = 1 << i
        while row:
            top = row.bit_length() - 1
            if top in pivots:
                row ^= pivots[top][0]
                tag ^= pivots[top][1]
            else:
                pivots[top] = (row, tag)
                break
    if len(pivots) != len(rows):
        raise AssertionError("singular operand state")
    acc = 0
    while form:
        top = form.bit_length() - 1
        if top not in pivots:
            raise ValueError("form outside the operand span")
        form ^= pivots[top][0]
        acc ^= pivots[top][1]
    return [i for i in range(len(rows)) if (acc >> i) & 1]


def _restore_sequence(rows: Sequence[int]) -> tuple[tuple[int, int], ...]:
    """CNOTs (control, target) taking qubit states ``rows`` back to the identity."""

    from vqcc.gf4096_inverse import _matrix_cx_sequence

    size = len(rows)
    # current v = S x; we need x = S^-1 v: invert S over GF(2).
    work = [(rows[i], 1 << i) for i in range(size)]
    for col in range(size):
        piv = next(r for r in range(col, size) if (work[r][0] >> col) & 1)
        work[col], work[piv] = work[piv], work[col]
        for r in range(size):
            if r != col and (work[r][0] >> col) & 1:
                work[r] = (work[r][0] ^ work[col][0], work[r][1] ^ work[col][1])
    inverse_rows = [work[i][1] for i in range(size)]
    return _matrix_cx_sequence(inverse_rows)


def _apply(rows: list[int], cxs: Sequence[tuple[int, int]]) -> None:
    for control, target in cxs:
        rows[target] ^= rows[control]


@functools.lru_cache(maxsize=None)
def operand_schedule(forms: tuple[int, ...], size: int):
    """Return ``(steps, restore)``: ``steps[k] = (cnots, qubit)`` exposes ``forms[k]`` on
    ``qubit`` after applying ``cnots`` (cumulative state), ``restore`` returns to identity."""

    def expose(rows, form, pivot_choice):
        idx = _decompose(rows, form)
        q = pivot_choice(rows, idx)
        return [(i, q) for i in idx if i != q], q

    def greedy_tail(rows, rest):
        rows = list(rows)
        cost = 0
        for form in rest:
            cx, _ = expose(rows, form, lambda r, idx: idx[0])
            _apply(rows, cx)
            cost += len(cx)
        return cost + len(_restore_sequence(rows))

    rows = [1 << i for i in range(size)]
    steps = []
    for k, form in enumerate(forms):
        idx = _decompose(rows, form)
        best = None
        for q in idx:
            cx = [(i, q) for i in idx if i != q]
            trial = list(rows)
            _apply(trial, cx)
            cost = len(cx) + greedy_tail(trial, forms[k + 1:])
            if best is None or cost < best[0]:
                best = (cost, q, cx)
        _, q, cx = best
        _apply(rows, cx)
        if rows[q] != form:
            raise AssertionError("schedule failed to expose a form")
        steps.append((tuple(cx), q))
    restore = _restore_sequence(rows)
    _apply(rows, restore)
    if rows != [1 << i for i in range(size)]:
        raise AssertionError("schedule does not restore the operand")
    return tuple(steps), restore


def cnot_count(field: km.GF2Field) -> int:
    """CNOTs emitted by one ``ixor_mul42`` (operands + target fan-out)."""

    triples = triples_for(field)
    total = 0
    for side in (0, 1):
        steps, restore = operand_schedule(tuple(t[side] for t in triples), field.degree)
        total += sum(len(cx) for cx, _ in steps) + len(restore)
    return total + sum(bin(t[2]).count("1") for t in triples)


# -- circuit ---------------------------------------------------------------------------------


def _qubit_ids(reg) -> list:
    return [q for q in reg]


def ixor_mul42(
    builder: km.CircuitBuilder,
    x: km.array,
    y: km.array,
    target: km.array,
    field: km.GF2Field | None = None,
    ancillas: Sequence[object] | None = None,
) -> None:
    """``target ^= x * y`` in kickmix's polynomial basis; ``x`` and ``y`` are restored.

    ``ancillas``: optional caller-owned qubits, the first of which must be |0>; it is |0>
    again afterwards (``del_and`` resets it).  Default: allocate one fresh qubit and free it.
    ``x``, ``y``, ``target`` (and the ancilla) must be pairwise distinct qubits.
    """

    field = field or km.GF2Field(len(x))
    d = field.degree
    xs, ys, ts = _qubit_ids(x), _qubit_ids(y), _qubit_ids(target)
    if not (len(xs) == len(ys) == len(ts) == d):
        raise ValueError("operands and target must have the field degree")
    own = ancillas is None
    anc = builder.alloc_qubits(1)[0] if own else ancillas[0]
    everything = xs + ys + ts + [anc]
    if len(set(everything)) != len(everything):
        raise ValueError("ixor_mul42 needs distinct x, y, target and ancilla qubits")

    triples = triples_for(field)
    x_steps, x_restore = operand_schedule(tuple(t[0] for t in triples), d)
    y_steps, y_restore = operand_schedule(tuple(t[1] for t in triples), d)
    for k, (_, _, out) in enumerate(triples):
        cx_x, qx = x_steps[k]
        cx_y, qy = y_steps[k]
        for c, t in cx_x:
            builder.cx(xs[c], xs[t])
        for c, t in cx_y:
            builder.cx(ys[c], ys[t])
        builder.init_and(xs[qx], ys[qy], anc)
        for bit in range(d):
            if (out >> bit) & 1:
                builder.cx(anc, ts[bit])
        builder.del_and(xs[qx], ys[qy], anc)
    for c, t in x_restore:
        builder.cx(xs[c], xs[t])
    for c, t in y_restore:
        builder.cx(ys[c], ys[t])
    if own:
        builder.free(anc)


# -- controlled product without a held 12-qubit product (dqi round 6) ------------------------

CMUL63_TOFFOLI = 63
"""``ixor_cmul63``: 21 masked base forms + the 42 product ANDs."""


@functools.lru_cache(maxsize=None)
def ctrl_groups(triples: tuple[tuple[int, int, int], ...]):
    """Split the triples into consecutive groups whose x-forms span a small space: per group
    (basis x-forms, [(basis subset, y-form, out) per triple]).  For ``MUL42_TRIPLES`` these are
    the 7 evaluation points: basis a0, a1, a2, terms a0, a1, a2, a0+a1, a0+a2, a1+a2."""

    def span_coeffs(basis, f):
        # brute force over subsets (basis has <= 3 forms)
        for sub in range(1 << len(basis)):
            acc = 0
            for i in range(len(basis)):
                if (sub >> i) & 1:
                    acc ^= basis[i]
            if acc == f:
                return [i for i in range(len(basis)) if (sub >> i) & 1]
        return None

    out = []
    basis: list[int] = []
    terms: list = []
    for fx, fy, o in triples:
        c = span_coeffs(basis, fx) if basis else None
        if c is None and len(basis) == 3:
            out.append((tuple(basis), tuple(terms)))
            basis, terms = [], []
            c = None
        if c is None:
            basis.append(fx)
            c = [len(basis) - 1]
        terms.append((tuple(c), fy, o))
    if terms:
        out.append((tuple(basis), tuple(terms)))
    return tuple(out)


def _expose_bits(builder, reg, form):
    bits = [i for i in range(len(reg)) if (form >> i) & 1]
    pivot, rest = bits[0], bits[1:]
    for i in rest:
        builder.cx(reg[i], reg[pivot])
    return pivot, rest


def _unexpose_bits(builder, reg, pivot, rest):
    for i in reversed(rest):
        builder.cx(reg[i], reg[pivot])


def ixor_cmul63(
    builder: km.CircuitBuilder,
    ctrl: object,
    x: km.array,
    y: km.array,
    target: km.array,
    field: km.GF2Field | None = None,
) -> None:
    """``target ^= ctrl * x * y`` (``ctrl`` one qubit); ``x``, ``y`` restored.

    Low-qubit controlled product: per group of triples (an evaluation point of the 42-AND
    algorithm) the control is ANDed into the group's basis x-forms (3 ``init_and`` into 3
    clean qubits ``m``); each triple's x-form is a sum of basis forms, so it is exposed on one
    ``m`` wire by CNOTs among ``m`` and ANDed with its y-form into one rolling ancilla (CNOTed
    into the output bits, ``del_and`` at once).  The ``m`` qubits are then deleted by
    ``del_and`` with the same exposed x-forms (measurement-based: HMR + conditioned CZ).
    63 Toffoli (21 + 42) and at most 4 extra qubits, instead of the 42 + 12 Toffoli and 13
    qubits of a fresh product copied under control."""

    field = field or km.GF2Field(len(x))
    d = field.degree
    xs, ys, ts = _qubit_ids(x), _qubit_ids(y), _qubit_ids(target)
    if not (len(xs) == len(ys) == len(ts) == d):
        raise ValueError("operands and target must have the field degree")
    everything = xs + ys + ts + [ctrl]
    if len(set(everything)) != len(everything):
        raise ValueError("ixor_cmul63 needs distinct ctrl, x, y and target qubits")
    triples = triples_for(field)
    groups = ctrl_groups(tuple(triples))
    y_steps, y_restore = operand_schedule(tuple(t[1] for t in triples), d)
    anc = builder.alloc_qubits(1)[0]
    k = 0
    for basis, terms in groups:
        m = list(builder.alloc_qubits(len(basis)))
        for i, f in enumerate(basis):
            p, rest = _expose_bits(builder, xs, f)
            builder.init_and(ctrl, xs[p], m[i])
            _unexpose_bits(builder, xs, p, rest)
        for coeffs, _fy, out in terms:
            cx_y, qy = y_steps[k]
            k += 1
            for c, t in cx_y:
                builder.cx(ys[c], ys[t])
            pm, rest = coeffs[0], coeffs[1:]
            for i in rest:
                builder.cx(m[i], m[pm])
            builder.init_and(m[pm], ys[qy], anc)
            for bit in range(d):
                if (out >> bit) & 1:
                    builder.cx(anc, ts[bit])
            builder.del_and(m[pm], ys[qy], anc)
            for i in reversed(rest):
                builder.cx(m[i], m[pm])
        for i in reversed(range(len(basis))):
            p, rest = _expose_bits(builder, xs, basis[i])
            builder.del_and(ctrl, xs[p], m[i])
            _unexpose_bits(builder, xs, p, rest)
        builder.free(km.array(m))
    for c, t in y_restore:
        builder.cx(ys[c], ys[t])
    builder.free(km.array([anc]))
