"""A 66-Toffoli (round 3b; 75 with the old Karatsuba GF(64) product) inverse for kickmix's
polynomial-basis ``GF(2^12)``.

The arithmetic is performed in the tower

``GF(8)[v, w] / (v^2 + v + 1, w^2 + w + v)``,

where ``GF(8) = GF(2)[r] / (r^3 + r + 1)``.  A fixed GF(2)-linear
isomorphism maps kickmix's polynomial basis (modulus 4179) into that tower.
For ``a + b*w``, inversion uses

``(a + b*w)^-1 = ((a + b) + b*w) / (a^2 + a*b + v*b^2)``.

The six-AND GF(8) multiplier temporarily changes each operand between two
invertible bases.  Its output, and every larger-tower output, is kept in an
invertible linear combination of the AND targets themselves.  Consequently
no separate product-output registers are needed.  The final GF(8) inverse is
the three-AND quadratic map ``x -> x^6``.

The three GF(64) products use, by default (``gf64="rank15"``), a symmetric rank-15 bilinear
formula (15 ANDs; GF(64) regrouped as GF(4)[r]/(r^3+r+1), five projective GF(4) evaluation
points x a rank-3 GF(4) product, interpolation and reduction folded into the output masks; see
``_F64_RANK15``).  ``gf64="karatsuba"`` keeps the previous 18-AND Karatsuba product (75-AND
inverse, round 2 / round 3a).  Inverse cost: 15 + 6 + 3 + 6 + 6 + 15 + 15 = 66 ANDs.

All nonlinear work is emitted with :meth:`kickmix.CircuitBuilder.init_and`.
The handle retains its 66 (75) AND targets (``streamed``: only the 30 semantic tower-node qubits,
+3 with ``mask``; every AND is cleared during init) and (unless ``in_place``) a 12-qubit linear
copy of the input; ``del_gf_inverse`` reverses the Clifford network and clears every AND with
``del_and``.  Thus deletion contains only X-basis ``HMR`` measurements and
their Clifford/classically-controlled phase corrections--never a Z-basis
measurement of data.  Kickmix's computational-basis simulator cannot prepare
or validate a genuine superposition, so the tests additionally inspect this
structural property and check that no phase flip survives deletion.
"""

from __future__ import annotations

import dataclasses
from typing import Iterable, Sequence

import kickmix as km


INVERSE_TOFFOLI = 66
"""Measured Toffoli-like count of ``init_gf_inverse`` plus deletion (default ``gf64="rank15"``;
69 with ``mask``, see :data:`MASK_EXTRA` and :func:`inverse_cost`)."""

PEAK_EXTRA_QUBITS = 78
"""Live qubits added by one inverse, including its 12-qubit result."""

PEAK_EXTRA_QUBITS_IN_PLACE = 66
"""Same, for ``in_place=True`` (the input itself is rewritten into tower coordinates)."""

GF64_VARIANTS = {"rank15": 15, "karatsuba": 18}
"""ANDs (= retained qubits) of one GF(64) product per ``gf64`` variant."""


def inverse_cost(gf64: str = "rank15", in_place: bool = True, mask: bool = False,
                 streamed: bool = False) -> tuple[int, int]:
    """(Toffoli, extra qubits owned by the handle) of one inverse: 3 GF(64) products + 21 (GF(8)
    part).  ``streamed`` (rank15 only): 30 semantic qubits (+3 mask) instead of one per AND; the
    rolling AND ancilla adds 1 qubit at the peak during init/delete."""

    ands = 3 * GF64_VARIANTS[gf64] + 21 + (MASK_EXTRA if mask else 0)
    if streamed:
        if gf64 != "rank15":
            raise ValueError("streamed needs gf64='rank15'")
        held = STREAMED_EXTRA_QUBITS_IN_PLACE + (MASK_EXTRA if mask else 0)
    else:
        held = ands
    return ands, held + (0 if in_place else 12)

MASK_EXTRA = 3
"""Extra Toffoli and qubits of ``mask=``: the 3-bit GF(8) inverse is ANDed with the mask qubit."""


# Rows of the linear map from kickmix polynomial coordinates to tower coordinates.
# Bit j of a row says that polynomial-basis input bit j contributes to that output.
_TOWER_FROM_POLY_ROWS = (
    211, 528, 686, 3422, 452, 2998, 1568, 1288, 3180, 2048, 466, 604,
)

# The inverse linear map.  These constants come from mapping the polynomial-basis
# generator to tower element 1069, a root of x^12+x^6+x^4+x+1.
_POLY_FROM_TOWER_ROWS = (
    2787, 1612, 2332, 1926, 2880, 742, 1688, 374, 3810, 2882, 2532, 512,
)

_F8_SQUARE_ROWS = (0b001, 0b100, 0b110)
_F64_SQUARE_ROWS = (0b001001, 0b100100, 0b110110, 0b001000, 0b100000, 0b110000)
_F64_MUL_V_ROWS = (0b001000, 0b010000, 0b100000, 0b001001, 0b010010, 0b100100)

# The six rank-one products use forms
#   x0, x1, x2, x0+x1, x0+x2, x1+x2.
# Each triple below is a basis, permitting an in-place change of coordinates.
_F8_PRODUCT_BASIS_1 = (0b001, 0b010, 0b101)  # product indices 0, 1, 4
_F8_PRODUCT_BASIS_2 = (0b100, 0b011, 0b110)  # product indices 2, 3, 5

# Symmetric rank-15 GF(64) multiplier (Codex design memo, round 3; exhaustively checked in
# tests/test_gf4096_inverse.py).  Six-bit masks over the wires (p0, p1, p2, q0, q1, q2) of
# p + q*v: product k is <fx_k, left> AND <fy_k, right>, and it is XORed into the output bits of
# out_k.  Derivation: p + q*v regrouped as sum_i (p_i + q_i v) r^i, a degree-2 polynomial over
# GF(4) = {0, 1, v, v+1}; evaluate both operands at 0, 1, v, v+1, inf, multiply each pair with
# the rank-3 GF(4) product (a0 b0, a1 b1, (a0+a1)(b0+b1)), interpolate the degree-4 product
# and reduce modulo r^3 + r + 1.  The interpolation and reduction are linear and are folded
# into the ``out`` masks.
_F64_RANK15 = (
    (1, 1, 18), (8, 8, 2), (9, 9, 16), (7, 7, 45), (56, 56, 5),
    (63, 63, 40), (53, 53, 15), (30, 30, 49), (43, 43, 62),
    (51, 51, 57), (46, 46, 55), (29, 29, 14), (4, 4, 36),
    (32, 32, 4), (36, 36, 32),
)


@dataclasses.dataclass
class GFInverseHandle:
    """Opaque state retained between :func:`init_gf_inverse` and deletion."""

    y: km.array
    _builder: object = dataclasses.field(repr=False)
    _x: tuple[object, ...] = dataclasses.field(repr=False)
    _actions: tuple[tuple[object, ...], ...] = dataclasses.field(repr=False)
    _qubits: tuple[object, ...] = dataclasses.field(repr=False)
    _active: bool = dataclasses.field(default=True, repr=False)

    @property
    def extra_qubits(self) -> int:
        """Number of live qubits owned by this handle, including ``y``."""

        return len(self._qubits)


class _Tape:
    """Record a clean-allocation/CNOT/AND program so it can be measurement-undone."""

    def __init__(self, builder: km.CircuitBuilder):
        self.builder = builder
        self.actions: list[tuple[object, ...]] = []
        self.qubits: list[object] = []

    def alloc(self, count: int) -> list[object]:
        qs = list(self.builder.alloc_qubits(count))
        self.actions.append(("alloc", *qs))
        self.qubits.extend(qs)
        return qs

    def cx(self, control: object, target: object) -> None:
        self.builder.cx(control, target)
        self.actions.append(("cx", control, target))

    def init_and(self, control1: object, control2: object, target: object) -> None:
        self.builder.init_and(control1, control2, target)
        self.actions.append(("and", control1, control2, target))


def _gf2_rank(rows: Iterable[int]) -> int:
    basis: dict[int, int] = {}
    for value in rows:
        value = int(value)
        while value:
            pivot = value.bit_length() - 1
            if pivot not in basis:
                basis[pivot] = value
                break
            value ^= basis[pivot]
    return len(basis)


def _extend_rows(required: Sequence[int], size: int) -> tuple[int, ...]:
    """Extend independent output forms to an invertible square linear map."""

    rows = list(required)
    if _gf2_rank(rows) != len(rows):
        raise ValueError("required linear forms are dependent")
    for bit in range(size):
        candidate = 1 << bit
        if _gf2_rank((*rows, candidate)) > len(rows):
            rows.append(candidate)
    if len(rows) != size:
        raise ValueError("could not complete linear basis")
    return tuple(rows)


def _matrix_cx_sequence(rows: Sequence[int]) -> tuple[tuple[int, int], ...]:
    """Return CNOTs that transform an input vector to the given row matrix."""

    size = len(rows)
    work = list(rows)
    reduction: list[tuple[str, int, int]] = []
    for col in range(size):
        pivot = next((row for row in range(col, size) if (work[row] >> col) & 1), None)
        if pivot is None:
            raise ValueError("singular GF(2) matrix")
        if pivot != col:
            work[col], work[pivot] = work[pivot], work[col]
            reduction.append(("swap", col, pivot))
        for row in range(size):
            if row != col and ((work[row] >> col) & 1):
                work[row] ^= work[col]
                reduction.append(("cx", col, row))
    if work != [1 << k for k in range(size)]:
        raise AssertionError("GF(2) row reduction failed")

    result: list[tuple[int, int]] = []
    for kind, left, right in reversed(reduction):
        if kind == "swap":
            result.extend(((left, right), (right, left), (left, right)))
        else:
            result.append((left, right))
    return tuple(result)


def _apply_matrix_in_place(
    tape: _Tape, register: Sequence[object], rows: Sequence[int]
) -> tuple[tuple[int, int], ...]:
    sequence = _matrix_cx_sequence(rows)
    for control, target in sequence:
        tape.cx(register[control], register[target])
    return sequence


def _undo_cx_sequence(
    tape: _Tape, register: Sequence[object], sequence: Sequence[tuple[int, int]]
) -> None:
    for control, target in reversed(sequence):
        tape.cx(register[control], register[target])


def _xor_linear_map(
    tape: _Tape,
    source: Sequence[object],
    target: Sequence[object],
    rows: Sequence[int],
) -> None:
    if len(target) != len(rows):
        raise ValueError("linear-map target has the wrong width")
    for out_bit, mask in enumerate(rows):
        for in_bit in range(len(source)):
            if (mask >> in_bit) & 1:
                tape.cx(source[in_bit], target[out_bit])


def _compose_rows(outer: Sequence[int], inner: Sequence[int]) -> tuple[int, ...]:
    """Rows for ``outer(inner(x))``."""

    result = []
    for mask in outer:
        row = 0
        for bit, inner_row in enumerate(inner):
            if (mask >> bit) & 1:
                row ^= inner_row
        result.append(row)
    return tuple(result)


_F64_V_SQUARE_ROWS = _compose_rows(_F64_MUL_V_ROWS, _F64_SQUARE_ROWS)

_F8_OUTPUT_ROWS = _extend_rows(
    (
        0b100111,  # m0 + m1 + m2 + m5
        0b101001,  # m0 + m3 + m5
        0b010011,  # m0 + m1 + m4
    ),
    6,
)

_F64_OUTPUT_ROWS = _extend_rows(
    tuple(
        (1 << bit) ^ (1 << (6 + bit)) for bit in range(3)
    )
    + tuple(
        (1 << bit) ^ (1 << (12 + bit)) for bit in range(3)
    ),
    18,
)


def _f8_mul(tape: _Tape, left: Sequence[object], right: Sequence[object]) -> list[object]:
    """Multiply two tower GF(8) values with six retained AND targets."""

    if len(left) != 3 or len(right) != 3 or set(left) & set(right):
        raise ValueError("GF(8) multiplication needs disjoint three-qubit operands")
    products = tape.alloc(6)

    seq_l = _apply_matrix_in_place(tape, left, _F8_PRODUCT_BASIS_1)
    seq_r = _apply_matrix_in_place(tape, right, _F8_PRODUCT_BASIS_1)
    for wire, product_index in enumerate((0, 1, 4)):
        tape.init_and(left[wire], right[wire], products[product_index])
    _undo_cx_sequence(tape, right, seq_r)
    _undo_cx_sequence(tape, left, seq_l)

    seq_l = _apply_matrix_in_place(tape, left, _F8_PRODUCT_BASIS_2)
    seq_r = _apply_matrix_in_place(tape, right, _F8_PRODUCT_BASIS_2)
    for wire, product_index in enumerate((2, 3, 5)):
        tape.init_and(left[wire], right[wire], products[product_index])
    _undo_cx_sequence(tape, right, seq_r)
    _undo_cx_sequence(tape, left, seq_l)

    _apply_matrix_in_place(tape, products, _F8_OUTPUT_ROWS)
    return products[:3]


def _f64_mul(tape: _Tape, left: Sequence[object], right: Sequence[object]) -> list[object]:
    """Karatsuba multiplication modulo ``v^2 + v + 1`` (18 ANDs)."""

    if len(left) != 6 or len(right) != 6 or set(left) & set(right):
        raise ValueError("GF(64) multiplication needs disjoint six-qubit operands")
    p = _f8_mul(tape, left[:3], right[:3])
    q = _f8_mul(tape, left[3:], right[3:])

    # Temporarily replace the low halves by low+high for the third Karatsuba product.
    for bit in range(3):
        tape.cx(left[3 + bit], left[bit])
        tape.cx(right[3 + bit], right[bit])
    r = _f8_mul(tape, left[:3], right[:3])
    for bit in reversed(range(3)):
        tape.cx(right[3 + bit], right[bit])
        tape.cx(left[3 + bit], left[bit])

    # Each subproduct occupies the first three wires of its own six-wire AND pool.
    # Find those complete pools from the allocation order and combine all 18 wires.
    p_pool = list(tape.qubits[-18:-12])
    q_pool = list(tape.qubits[-12:-6])
    r_pool = list(tape.qubits[-6:])
    if p_pool[:3] != p or q_pool[:3] != q or r_pool[:3] != r:
        raise AssertionError("unexpected GF(8) product-pool layout")
    pool = p_pool + q_pool + r_pool
    _apply_matrix_in_place(tape, pool, _F64_OUTPUT_ROWS)
    return pool[:6]


_F64_RANK15_OUTPUT_ROWS = _extend_rows(
    tuple(
        sum(1 << k for k, (_, _, out) in enumerate(_F64_RANK15) if (out >> bit) & 1)
        for bit in range(6)
    ),
    15,
)


def _form_to_wire(tape: _Tape, register: Sequence[object], mask: int) -> tuple[int, list]:
    """Put the parity of ``mask`` on one wire of ``register`` in place; return (wire, undo)."""

    bits = [i for i in range(len(register)) if (mask >> i) & 1]
    pivot, rest = bits[0], bits[1:]
    for i in rest:
        tape.cx(register[i], register[pivot])
    return pivot, rest


def _f64_mul_rank15(tape: _Tape, left: Sequence[object], right: Sequence[object]) -> list[object]:
    """GF(64) product with 15 retained AND targets (symmetric rank-15 formula)."""

    if len(left) != 6 or len(right) != 6 or set(left) & set(right):
        raise ValueError("GF(64) multiplication needs disjoint six-qubit operands")
    products = tape.alloc(15)
    for k, (fx, fy, _) in enumerate(_F64_RANK15):
        lw, lrest = _form_to_wire(tape, left, fx)
        rw, rrest = _form_to_wire(tape, right, fy)
        tape.init_and(left[lw], right[rw], products[k])
        for i in reversed(rrest):
            tape.cx(right[i], right[rw])
        for i in reversed(lrest):
            tape.cx(left[i], left[lw])
    _apply_matrix_in_place(tape, products, _F64_RANK15_OUTPUT_ROWS)
    return products[:6]


def _f8_inverse(tape: _Tape, value: Sequence[object], mask: object = None) -> list[object]:
    """The quadratic map x^6 in GF(8), with 0 mapping to 0 (three ANDs).

    With ``mask`` (a qubit), return ``mask AND x^6`` instead (three more ANDs into fresh qubits).
    """

    if len(value) != 3:
        raise ValueError("GF(8) inversion needs three qubits")
    # Nonlinear terms of the three outputs are x1*x2, x0*x1, and x0*x2.
    result = tape.alloc(3)
    tape.init_and(value[1], value[2], result[0])
    tape.init_and(value[0], value[1], result[1])
    tape.init_and(value[0], value[2], result[2])

    # inv(x) = (x0+x1+x2+x1*x2, x2+x0*x1, x1+x2+x0*x2).
    for bit in (0, 1, 2):
        tape.cx(value[bit], result[0])
    tape.cx(value[2], result[1])
    tape.cx(value[1], result[2])
    tape.cx(value[2], result[2])
    if mask is None:
        return result
    masked = tape.alloc(3)
    for bit in range(3):
        tape.init_and(mask, result[bit], masked[bit])
    return masked


def _linear_copy(tape: _Tape, source: Sequence[object], rows: Sequence[int]) -> list[object]:
    target = tape.alloc(len(rows))
    _xor_linear_map(tape, source, target, rows)
    return target


def _validate(field: km.GF2Field, x: Sequence[object]) -> None:
    if len(x) != 12:
        raise ValueError("GF(2^12) inversion requires a 12-qubit input")
    if (
        field.degree != 12
        or field.modulus != 4179
        or field.primitive_element != 2
    ):
        raise ValueError("field must be kickmix GF2Field(12) in its default polynomial basis")


# --------------------------------------------------------------------------------------
# Streamed variant (round 3b, B4): only the semantic tower nodes are kept.
#
# Every node is a register ``z = N + Lin`` with the nonlinear part
# ``N_o = sum_k [o in out_k] <lmask_k, L> * <rmask_k, R>`` and linear terms ``Lin`` over live
# registers L, R.  Computation streams each rank-one term through
# ONE rolling AND ancilla: expose the two forms on one wire each (CNOTs), ``init_and`` into the
# ancilla, CNOT it into the output bits ``out_k``, ``del_and`` it at once (the ancilla still
# equals the AND, so its HMR phase fix-up is the usual CZ), restore the forms.  Deletion (reverse
# topological order, so L and R are still live and unchanged): undo the linear terms (CNOTs), so
# the register now holds N = z + Lin, HMR every node bit (X basis, outcome m_o), then cancel the
# phase (-1)^(sum_o m_o N_o) = prod_k (-1)^(c_k <l_k, L><r_k, R>) (of N, not z: the linear terms
# are already gone) with the classical parity c_k = XOR_{o in out_k} m_o: one
# CZ per term between the two exposed form wires, classically controlled by c_k.  0 Toffoli.
# Classical control uses only these HMR outcomes; no data qubit is measured in the Z basis.


_F8_FORMS = (0b001, 0b010, 0b100, 0b011, 0b101, 0b110)  # product indices 0..5 of _f8_mul
_F8_TRIPLES = tuple(
    (_F8_FORMS[k], _F8_FORMS[k], sum(((row >> k) & 1) << o for o, row in enumerate(_F8_OUTPUT_ROWS[:3])))
    for k in range(6)
)

# x^6 in GF(8): (x0+x1+x2+x1*x2, x2+x0*x1, x1+x2+x0*x2); quadratic part as same-register terms.
_F8_INV_TERMS = ((0b010, 0b100, 0b001), (0b001, 0b010, 0b010), (0b001, 0b100, 0b100))
_F8_INV_LINEAR_ROWS = (0b111, 0b100, 0b110)

STREAMED_EXTRA_QUBITS_IN_PLACE = 30
"""Persistent qubits of a streamed in-place inverse (norm 6, GF(8) norm 3, its inverse 3, inverse
norm 6, output 12); the rolling AND ancilla adds 1 at the peak (and ``mask`` 3 more)."""


def _expose(builder, reg: Sequence[object], mask: int) -> tuple[int, list[int]]:
    bits = [i for i in range(len(reg)) if (mask >> i) & 1]
    if not bits:
        raise ValueError("empty linear form")
    pivot, rest = bits[0], bits[1:]
    for i in rest:
        builder.cx(reg[i], reg[pivot])
    return pivot, rest


def _unexpose(builder, reg: Sequence[object], pivot: int, rest: Sequence[int]) -> None:
    for i in reversed(rest):
        builder.cx(reg[i], reg[pivot])


def _check_term_wires(lreg, lmask, rreg, rmask) -> None:
    lbits = {lreg[i] for i in range(len(lreg)) if (lmask >> i) & 1}
    rbits = {rreg[i] for i in range(len(rreg)) if (rmask >> i) & 1}
    if lbits & rbits:
        raise ValueError("streamed term: the two forms share a qubit")
    if lreg is not rreg and set(lreg) & set(rreg):
        raise ValueError("streamed term: overlapping operand registers")
    if lreg is rreg and (len(lbits) != 1 or len(rbits) != 1):
        raise ValueError("same-register terms must be single-bit forms")


def _node_compute(builder, out, terms, linear) -> None:
    for lreg, lmask, rreg, rmask, omask in terms:
        _check_term_wires(lreg, lmask, rreg, rmask)
        lw, lrest = _expose(builder, lreg, lmask)
        rw, rrest = _expose(builder, rreg, rmask)
        anc = builder.alloc_qubits(1)[0]
        builder.init_and(lreg[lw], rreg[rw], anc)
        for o in range(len(out)):
            if (omask >> o) & 1:
                builder.cx(anc, out[o])
        builder.del_and(lreg[lw], rreg[rw], anc)
        builder.free(km.array([anc]))
        _unexpose(builder, rreg, rw, rrest)
        _unexpose(builder, lreg, lw, lrest)
    for src, o in linear:
        builder.cx(src, out[o])


def _node_delete(builder, out, terms, linear) -> None:
    for src, o in reversed(linear):
        builder.cx(src, out[o])
    bits = builder.alloc_bits(len(out))
    for o in range(len(out)):
        builder.hmr(out[o], bits[o])
    for lreg, lmask, rreg, rmask, omask in terms:
        par = builder.alloc_bits(1)[0]
        builder.bit_store(par, False)
        for o in range(len(out)):
            if (omask >> o) & 1:
                builder.cx(bits[o], par)
        lw, lrest = _expose(builder, lreg, lmask)
        rw, rrest = _expose(builder, rreg, rmask)
        builder.push_condition(par)
        builder.cz(lreg[lw], rreg[rw])
        builder.pop_condition()
        _unexpose(builder, rreg, rw, rrest)
        _unexpose(builder, lreg, lw, lrest)
        builder.free(par)
    builder.free(bits)


def _linear_terms(src: Sequence[object], rows: Sequence[int]) -> list[tuple[object, int]]:
    return [(src[i], o) for o, row in enumerate(rows) for i in range(len(src)) if (row >> i) & 1]


def _stream_node(tape: _Tape, width: int, terms, linear=()) -> list[object]:
    out = tape.alloc(width)
    terms, linear = tuple(terms), tuple(linear)
    _node_compute(tape.builder, out, terms, linear)
    tape.actions.append(("node", tuple(out), terms, linear))
    return out


def _norm_terms(tower_x):
    """n = a*b + a^2 + v b^2 over the tower wires (a, b) of x."""
    a, b = list(tower_x[:6]), list(tower_x[6:])
    return ([(a, fx, b, fy, out) for fx, fy, out in _F64_RANK15],
            _linear_terms(a, _F64_SQUARE_ROWS) + _linear_terms(b, _F64_V_SQUARE_ROWS))


def _small_terms(norm):
    """s = p*q + p^2 + q^2 in GF(8), n = (p, q)."""
    p, q = norm[:3], norm[3:]
    return ([(p, fx, q, fy, out) for fx, fy, out in _F8_TRIPLES],
            _linear_terms(p, _F8_SQUARE_ROWS) + _linear_terms(q, _F8_SQUARE_ROWS))


def _t_terms(small):
    """t = s^6 = s^-1 in GF(8)."""
    return ([(small, l, small, r, o) for l, r, o in _F8_INV_TERMS],
            _linear_terms(small, _F8_INV_LINEAR_ROWS))


def _mask_terms(mask, t):
    m = [mask]
    return [(m, 1, t, 1 << i, 1 << i) for i in range(3)], ()


def _inv_norm_terms(norm, t):
    """n^-1 = ((p+q) t, q t): forms over the six wires of n."""
    return ([(norm, fx | (fx << 3), t, fy, out) for fx, fy, out in _F8_TRIPLES]
            + [(norm, fx << 3, t, fy, out << 3) for fx, fy, out in _F8_TRIPLES]), ()


def _streamed_inv_norm(tape: _Tape, tower_x: Sequence[object], mask: object) -> list[object]:
    """Streamed nodes norm, small, t (masked: + mask AND t) and n^-1 (36 ANDs, +3 masked);
    returns the n^-1 node (6 qubits; 18 held, 21 masked)."""

    norm = _stream_node(tape, 6, *_norm_terms(tower_x))
    small = _stream_node(tape, 3, *_small_terms(norm))
    t = _stream_node(tape, 3, *_t_terms(small))
    if mask is not None:
        t = _stream_node(tape, 3, *_mask_terms(mask, t))
    return _stream_node(tape, 6, *_inv_norm_terms(norm, t))


def _y_terms(tower_x: Sequence[object], inv_norm: Sequence[object], out_map=None) -> list:
    """y = ((a+b) n^-1, b n^-1): rank-one terms over the twelve tower wires of x and n^-1.
    ``out_map`` (optional) rewrites each 12-bit tower output mask (e.g. into the polynomial
    basis: the map is linear, so each term's mask maps on its own)."""

    x12 = list(tower_x)
    R15 = _F64_RANK15
    terms = ([(x12, fx | (fx << 6), inv_norm, fy, out) for fx, fy, out in R15]
             + [(x12, fx << 6, inv_norm, fy, out << 6) for fx, fy, out in R15])
    if out_map is not None:
        terms = [(l, lm, r, rm, out_map(o)) for l, lm, r, rm, o in terms]
    return terms


def _streamed_core(tape: _Tape, tower_x: Sequence[object], mask: object) -> list[object]:
    """The 66-AND tower inverse on tower coordinates, as streamed semantic nodes."""

    inv_norm = _streamed_inv_norm(tape, tower_x, mask)
    return _stream_node(tape, 12, _y_terms(tower_x, inv_norm))


def init_gf_inverse(
    builder: km.CircuitBuilder,
    x: km.array,
    field: km.GF2Field,
    in_place: bool = False,
    *,
    readable: bool = False,
    mask: object = None,
    gf64: str = "rank15",
    streamed: bool = False,
) -> GFInverseHandle:
    """Allocate and return ``y = x^-1`` (``y = mask ? x^-1 : 0`` with ``mask``).

    With ``in_place=True`` the 12-qubit linear copy of ``x`` is dropped: ``x`` itself is
    rewritten into tower coordinates (a CNOT network) while the handle lives and is restored
    by :func:`del_gf_inverse`.  The caller must not read or write ``x`` in between.  This
    saves 12 qubits and no Toffoli.  Otherwise ``x`` is left unchanged throughout.

    ``readable=True`` (requires ``in_place``): after the computation the CNOT network that moved
    ``x`` into tower coordinates is undone, so ``x`` holds its original polynomial-basis value
    again and may be READ (used as a control, or transformed temporarily and restored) while the
    handle lives, but must not be changed.  Deletion first re-applies the network (it is
    recorded on the tape).  Same extra qubits and Toffoli as ``in_place``, plus CNOTs.

    ``mask`` (a qubit outside ``x``, unchanged until deletion): the three-bit GF(8) inverse at
    the bottom of the tower is ANDed with ``mask`` (3 more Toffoli and qubits).  Every later
    stage is a product with that value, so ``y = x^-1`` where ``mask = 1`` and ``y = 0``
    where ``mask = 0``.

    ``gf64``: "rank15" (default, 66 ANDs) or "karatsuba" (the previous 75-AND inverse).

    ``streamed=True`` (rank15 only): keep only the semantic tower nodes (30 qubits, +3 with
    ``mask``) and stream every AND through one rolling ancilla that is measurement-uncomputed at
    once; deletion HMRs each node with classically controlled CZ phase fix-ups (see
    ``_node_delete``).  Same Toffoli count.

    Zero maps to zero.  The returned handle owns the extra qubits: retained rank15 78 (66 when
    ``in_place``), streamed rank15 42 (30 when ``in_place``; the rolling AND ancilla is only
    transient), ``gf64="karatsuba"`` 87 / 75; plus 3 with ``mask`` in every case.  It must
    eventually be passed to :func:`del_gf_inverse` with the same builder and input register.
    """

    _validate(field, x)
    if readable and not in_place:
        raise ValueError("readable=True requires in_place=True")
    if mask is not None and mask in set(x):
        raise ValueError("mask must not be a qubit of x")
    if gf64 not in GF64_VARIANTS:
        raise ValueError(f"unknown gf64 variant {gf64!r}")
    if streamed and gf64 != "rank15":
        raise ValueError("streamed=True needs gf64='rank15'")
    f64_mul = _f64_mul_rank15 if gf64 == "rank15" else _f64_mul
    tape = _Tape(builder)

    # Polynomial basis -> a + b*w, with a,b in GF(64).
    if in_place:
        tower_x = list(x)
        to_tower = _apply_matrix_in_place(tape, tower_x, _TOWER_FROM_POLY_ROWS)
    else:
        tower_x = _linear_copy(tape, list(x), _TOWER_FROM_POLY_ROWS)
    a, b = tower_x[:6], tower_x[6:]
    if streamed:
        y_qubits = _streamed_core(tape, tower_x, mask)
        _apply_matrix_in_place(tape, y_qubits, _POLY_FROM_TOWER_ROWS)
        return _finish(builder, x, tape, y_qubits, to_tower if in_place else None, readable,
                       inverse_cost(gf64, in_place, mask is not None, True)[1])

    # n = a^2 + a*b + v*b^2 in GF(64).  The a*b product pool itself stores n.
    norm = f64_mul(tape, a, b)
    _xor_linear_map(tape, a, norm, _F64_SQUARE_ROWS)
    _xor_linear_map(tape, b, norm, _F64_V_SQUARE_ROWS)

    # Invert n = p + q*v in GF(64):
    # t = (p^2 + p*q + q^2)^-1 in GF(8), n^-1 = (p+q)*t + q*t*v.
    p, q = norm[:3], norm[3:]
    small_norm = _f8_mul(tape, p, q)
    _xor_linear_map(tape, p, small_norm, _F8_SQUARE_ROWS)
    _xor_linear_map(tape, q, small_norm, _F8_SQUARE_ROWS)
    inv_small_norm = _f8_inverse(tape, small_norm, mask)

    for bit in range(3):
        tape.cx(q[bit], p[bit])
    inv_low = _f8_mul(tape, p, inv_small_norm)
    for bit in reversed(range(3)):
        tape.cx(q[bit], p[bit])
    inv_high = _f8_mul(tape, q, inv_small_norm)
    inv_norm = inv_low + inv_high

    # Multiply the top conjugate ((a+b) + b*w) by n^-1.
    for bit in range(6):
        tape.cx(b[bit], a[bit])
    out_low = f64_mul(tape, a, inv_norm)
    for bit in reversed(range(6)):
        tape.cx(b[bit], a[bit])
    out_high = f64_mul(tape, b, inv_norm)

    # Tower basis -> kickmix polynomial basis, in place on twelve AND targets.
    y_qubits = out_low + out_high
    _apply_matrix_in_place(tape, y_qubits, _POLY_FROM_TOWER_ROWS)
    return _finish(builder, x, tape, y_qubits, to_tower if in_place else None, readable,
                   inverse_cost(gf64, in_place, mask is not None)[1])


def _finish(builder, x, tape: _Tape, y_qubits, to_tower, readable: bool,
            expected: int) -> GFInverseHandle:
    y = km.array(y_qubits)
    if readable:
        # Every AND is done and the tower coordinates of x are intact; move x back to the
        # polynomial basis.  Recorded, so deletion re-applies the forward map first.
        _undo_cx_sequence(tape, list(x), to_tower)
    if len(tape.qubits) != expected:
        raise AssertionError(f"inverse allocation drift: {len(tape.qubits)} != {expected}")
    return GFInverseHandle(
        y=y,
        _builder=builder,
        _x=tuple(x),
        _actions=tuple(tape.actions),
        _qubits=tuple(tape.qubits),
    )


def del_gf_inverse(
    builder: km.CircuitBuilder,
    x: km.array,
    handle: GFInverseHandle,
    field: km.GF2Field,
) -> None:
    """Measurement-uncompute ``handle.y`` and all workspace, then free it."""

    _validate(field, x)
    if not isinstance(handle, GFInverseHandle):
        raise TypeError("handle must come from init_gf_inverse")
    if not handle._active:
        raise ValueError("GF inverse handle has already been deleted")
    if builder is not handle._builder:
        raise ValueError("GF inverse handle must be deleted with its original builder")
    if tuple(x) != handle._x:
        raise ValueError("GF inverse handle must be deleted with its original input")

    _undo_actions(builder, handle._actions)
    handle._active = False


def _undo_actions(builder, actions) -> None:
    for action in reversed(actions):
        kind = action[0]
        if kind == "cx":
            builder.cx(action[1], action[2])
        elif kind == "and":
            builder.del_and(action[1], action[2], action[3])
        elif kind == "alloc":
            builder.free(km.array(list(action[1:])))
        elif kind == "node":
            _node_delete(builder, action[1], action[2], action[3])
        else:  # pragma: no cover - internal corruption guard
            raise AssertionError(f"unknown inverse-tape action {kind!r}")


FUSED_EXTRA_QUBITS = 18
"""Qubits :func:`xor_gf_inverse` holds on its tape besides ``x`` and ``target``: the streamed
nodes norm 6, small 3, t 3, n^-1 6 (+ ``MASK_EXTRA`` = 3 with ``mask``).  The peak is one more:
the rolling AND ancilla of the node products is not on the tape, so the emitted transient is
19 (masked 22; ``vqcc.dqi_pmjb_model.cost``), and callers add 1."""


def xor_gf_inverse(builder: km.CircuitBuilder, x: km.array, target: km.array,
                   field: km.GF2Field, mask: object = None, lean: bool = False) -> None:
    """``target ^= x^-1`` (``mask ? x^-1 : 0``); ``x`` is restored (dqi round 6).

    The streamed in-place inverse (``init_gf_inverse(in_place=True, streamed=True)``) without
    its 12-qubit output node: the 30 rank-one terms of ``y`` are streamed straight into
    ``target`` (their tower output masks mapped to the polynomial basis, a linear map), so the
    inverse never holds ``y``.  Then the inner nodes (n^-1, the mask node, t, small, norm) are
    measurement-uncomputed in reverse order and ``x`` returns to the polynomial basis.  Same
    66 ANDs (69 with ``mask``) as ``init`` + copy + ``del``; peak extra qubits 19 (22 masked)
    instead of 31 (34).  ``lean=True``: at most 16 extra qubits (masked too) for 72 (78)
    ANDs (``_lean_core``).  ``target`` must not share a qubit with ``x`` or ``mask``."""

    _validate(field, x)
    ts = list(target)
    if len(ts) != len(x):
        raise ValueError("target must have the field degree")
    if set(ts) & set(x):
        raise ValueError("target must not overlap x")
    if mask is not None and (mask in set(x) or mask in set(ts)):
        raise ValueError("mask must not be a qubit of x or target")
    tape = _Tape(builder)
    tower_x = list(x)
    _apply_matrix_in_place(tape, tower_x, _TOWER_FROM_POLY_ROWS)
    if lean:
        _lean_core(builder, tower_x, ts, mask)
        _undo_actions(builder, tape.actions)
        return
    inv_norm = _streamed_inv_norm(tape, tower_x, mask)
    _node_compute(builder, ts, _y_terms(tower_x, inv_norm, _tower_to_poly_int), ())
    if len(tape.qubits) != FUSED_EXTRA_QUBITS + (MASK_EXTRA if mask is not None else 0):
        raise AssertionError("fused inverse allocation drift")
    _undo_actions(builder, tape.actions)


LEAN_EXTRA_QUBITS = 16
"""Peak qubits of ``xor_gf_inverse(lean=True)`` besides ``x`` and ``target`` (masked or not)."""


def _lean_core(builder, tower_x, target, mask) -> None:
    """Lean schedule: s is deleted once t is made (masked: t too, once mask AND t is made), so
    n^-1 and the y stream run with only n, t (or mask AND t) and n^-1 held; s (and t) are
    recomputed to delete them at the end.  +6 ANDs (+9 masked), at most 16 extra qubits."""

    def make(width, terms_linear):
        out = list(builder.alloc_qubits(width))
        _node_compute(builder, out, *terms_linear)
        return out

    def drop(node, terms_linear):
        _node_delete(builder, node, *terms_linear)
        builder.free(km.array(node))

    norm = make(6, _norm_terms(tower_x))
    small = make(3, _small_terms(norm))
    t = make(3, _t_terms(small))
    tt = t
    if mask is not None:
        tt = make(3, _mask_terms(mask, t))
        drop(t, _t_terms(small))
    drop(small, _small_terms(norm))
    inv = make(6, _inv_norm_terms(norm, tt))
    _node_compute(builder, list(target), _y_terms(tower_x, inv, _tower_to_poly_int), ())
    drop(inv, _inv_norm_terms(norm, tt))
    small = make(3, _small_terms(norm))
    if mask is not None:
        t = make(3, _t_terms(small))
        drop(tt, _mask_terms(mask, t))
    drop(t, _t_terms(small))
    drop(small, _small_terms(norm))
    drop(norm, _norm_terms(tower_x))


# --------------------------------------------------------------------------------------
# Small pure-Python model used by the exhaustive isomorphism test.


def _gf8_mul_int(left: int, right: int) -> int:
    product = 0
    for bit in range(3):
        if (right >> bit) & 1:
            product ^= left << bit
    for bit in range(4, 2, -1):
        if (product >> bit) & 1:
            product ^= 0b1011 << (bit - 3)
    return product


def _gf64_mul_int(left: int, right: int) -> int:
    a, b = left & 7, left >> 3
    c, d = right & 7, right >> 3
    p = _gf8_mul_int(a, c)
    q = _gf8_mul_int(b, d)
    r = _gf8_mul_int(a ^ b, c ^ d)
    return (p ^ q) | ((r ^ p) << 3)


def _gf64_mul_v_int(value: int) -> int:
    low, high = value & 7, value >> 3
    return high | ((low ^ high) << 3)


def _tower_mul_int(left: int, right: int) -> int:
    a, b = left & 63, left >> 6
    c, d = right & 63, right >> 6
    p = _gf64_mul_int(a, c)
    q = _gf64_mul_int(b, d)
    r = _gf64_mul_int(a ^ b, c ^ d)
    return (p ^ _gf64_mul_v_int(q)) | ((r ^ p) << 6)


def _apply_rows_int(value: int, rows: Sequence[int]) -> int:
    result = 0
    for bit, row in enumerate(rows):
        if (value & row).bit_count() & 1:
            result |= 1 << bit
    return result


def _poly_to_tower_int(value: int) -> int:
    return _apply_rows_int(value, _TOWER_FROM_POLY_ROWS)


def _tower_to_poly_int(value: int) -> int:
    return _apply_rows_int(value, _POLY_FROM_TOWER_ROWS)


def _poly_mul_int(left: int, right: int) -> int:
    product = 0
    for bit in range(12):
        if (right >> bit) & 1:
            product ^= left << bit
    for bit in range(22, 11, -1):
        if (product >> bit) & 1:
            product ^= 4179 << (bit - 12)
    return product

