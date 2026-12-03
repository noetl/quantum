"""An original circuit for the phase exp(2 pi i / sqrt(x)) (competition task invsqrt).

Design (all of it this repository's own; see tasks/invsqrt/README.md):

1. Normalise ``x`` in place by whole bit-pairs, ``X = x * 4**s`` in [2**20, 2**22),
   with a logarithmic shifter (flags for 16/8/4/2-bit shifts, ``s`` kept in 4 qubits).
2. ``A`` = the top ``k`` bits of ``X`` selects one of 3*2**(k-2) intervals of M = X/2**20.
   ``V`` = the complement of the remaining ``w = 22-k`` bits is the position inside the
   interval, counted down from its upper end.  Only Clifford ``X`` gates are needed.
3. One ``init_lookup`` loads the quantised minimax coefficients ``b_0..b_d`` of a degree-d
   polynomial in ``t = V / 2**w``.  The fit is non-negative, so everything is unsigned.
4. Horner evaluation by add-rows: ``r_j = b_j + sum_i V_i * (r_{j+1} >> sh_ij)`` with
   truncated fixed point and per-level fractional widths; ``y = r_0 ~ 1/sqrt(M)``.
5. ``Theta = y << s`` (log shifter, controlled by the stored flags) is the phase in
   units of ``2**-F`` turns; one ``z_pow`` per bit of Theta.
6. Everything is undone in reverse (``del_lookup`` / ``del_and`` for the cheap parts).

No qubit is ever measured in the Z basis to branch on data.  The only measurements are the
measurement-based uncomputations performed by ``del_and`` / ``del_lookup`` / ``multi_controlled_x``
(X-basis measurement of a qubit that holds a known function of the others, followed by the
phase fix-up).  The classical bit-exact model below simulates only the computational basis.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from fractions import Fraction

import numpy as np

from .invsqrt_fit import centre_constant, remez_relative

WIDTH = 22
MAX_X = 3 * (2**10 - 2) ** 2
PAIR_STAGES = (16, 8, 4, 2)  # bit shifts of the normaliser; flag j <-> s bit (3 - j)
REFERENCE_SCORE = 2076774.233715282
PRECISION_BITS = 24


@dataclasses.dataclass(frozen=True)
class InvSqrtParams:
    """Tunable parameters; defaults are the tuned values (see scripts/tune_invsqrt.py)."""

    k: int = 9                              # address bits (intervals: 3 * 2**(k-2))
    degree: int = 2                         # polynomial degree d
    f: tuple[int, ...] = (28, 31, 31)       # fractional bits of r_0 .. r_d
    drop: tuple[int, ...] = (0, 3)          # lowest row index kept, per level j = 0..d-1
    phase_bits: int = 36                    # F: resolution of the applied phase, 2**-F turns
    offsets: int = 4                        # search +-offsets around the b_0 trim estimate

    def __post_init__(self):
        if len(self.f) != self.degree + 1 or len(self.drop) != self.degree:
            raise ValueError("f needs degree+1 entries and drop needs degree entries")

    @property
    def w(self) -> int:
        return WIDTH - self.k

    @property
    def F(self) -> int:
        return self.phase_bits

    @property
    def guard(self) -> int:
        """Low bits of y << s that are never rotated (y keeps guard bits)."""
        return self.f[0] + 10 - self.phase_bits


# ----------------------------------------------------------------------------------------
# Classical, bit-exact model.


def _bitlen(a: np.ndarray) -> np.ndarray:
    out = np.zeros(a.shape, dtype=np.int64)
    for i in range(40):
        out += (a >> i) > 0
    return out


def normalise(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (s, X) with X = x * 4**s in [2**20, 2**22) as the shifter computes them."""

    x = x.astype(np.int64)
    s = np.zeros_like(x)
    cur = x.copy()
    for sh in PAIR_STAGES:
        zero = (cur >> (WIDTH - sh)) == 0
        cur = np.where(zero, cur << sh, cur)
        s += zero.astype(np.int64) * (sh // 2)
    return s, cur


def evaluate_levels(params: InvSqrtParams, tables: list[np.ndarray], x: np.ndarray):
    """Run the fixed-point pipeline; returns (s, X, [R_0..R_d]) as int64 arrays."""

    k, d, w, f = params.k, params.degree, params.w, params.f
    s, X = normalise(x)
    A = X >> w
    V = (1 << w) - 1 - (X & ((1 << w) - 1))
    R = [None] * (d + 1)
    R[d] = tables[d][A].copy()
    for j in range(d - 1, -1, -1):
        r = tables[j][A].copy()
        for i in range(params.drop[j], w):
            sh = w + f[j + 1] - f[j] - i
            add = (R[j + 1] >> min(sh, 62)) if sh >= 0 else (R[j + 1] << -sh)
            r += ((V >> i) & 1) * add
        R[j] = r
    return s, X, R


def theta_of(params: InvSqrtParams, s: np.ndarray, y: np.ndarray) -> np.ndarray:
    return ((y << s) >> params.guard) & ((1 << params.F) - 1)


def error_ratio(params: InvSqrtParams, x: np.ndarray, theta: np.ndarray):
    """(signed error in turns, tolerance in turns) for integer phase ``theta`` in 2**-F turns."""

    target = 1.0 / np.sqrt(x.astype(np.float64))
    err = theta.astype(np.float64) / 2.0**params.F - target
    err = (err + 0.5) % 1.0 - 0.5
    return err, 2.0**-PRECISION_BITS * target


@dataclasses.dataclass
class Design:
    params: InvSqrtParams
    tables: list            # d+1 int64 arrays of length 2**k
    widths: list            # register width of r_0..r_d
    worst_ratio: float
    min_margin_turns: float
    stats: dict


def _fit_tables(params: InvSqrtParams) -> list[np.ndarray]:
    k, d, w, f = params.k, params.degree, params.w, params.f
    tables = [np.zeros(1 << k, dtype=np.int64) for _ in range(d + 1)]
    tmax = 1.0 - 2.0**-w
    ts = np.linspace(0.0, tmax, 2049)
    width_m = 2.0 ** (w - 20)
    for A in range(1 << (k - 2), 1 << k):
        m_top = (A + 1) * width_m

        def g(t, m_top=m_top):
            return (m_top - width_m * (t + 2.0**-w)) ** -0.5

        b = remez_relative(g, d, 0.0, tmax)
        q = [0] * (d + 1)
        for j in range(1, d + 1):
            q[j] = max(0, int(round(b[j] * 2.0 ** f[j])))
        gt = g(ts)
        resid = gt - sum(q[j] / 2.0 ** f[j] * ts**j for j in range(1, d + 1))
        b0 = centre_constant(resid, 1.0 / gt)
        q[0] = max(0, int(round(b0 * 2.0 ** f[0])))
        for j in range(d + 1):
            tables[j][A] = q[j]
    return tables


@functools.lru_cache(maxsize=32)
def make_design(params: InvSqrtParams) -> Design:
    """Fit, trim b_0 per interval against the exact model, and report exhaustive error."""

    k, d = params.k, params.degree
    tables = _fit_tables(params)
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    s, X, R = evaluate_levels(params, tables, x)
    A = X >> params.w
    M = X / 2.0**20
    gy = M**-0.5
    dy0 = R[0] / 2.0 ** params.f[0] - gy
    order = np.argsort(A, kind="stable")
    As = A[order]
    starts = np.flatnonzero(np.r_[True, As[1:] != As[:-1]])
    keys = As[starts]
    hi_ = np.maximum.reduceat(dy0[order], starts)
    lo_ = np.minimum.reduceat(dy0[order], starts)
    centre = np.zeros(1 << k, dtype=np.int64)
    centre[keys] = np.round(-(hi_ + lo_) / 2.0 * 2.0**params.f[0]).astype(np.int64)
    best_ratio = None
    best_off = np.zeros(1 << k, dtype=np.int64)
    scale = 2.0**PRECISION_BITS / gy
    for delta in range(-params.offsets, params.offsets + 1):
        off = centre[A] + delta
        ratio = np.abs(dy0 + off * 2.0 ** -params.f[0]) * scale
        per = np.maximum.reduceat(ratio[order], starts)
        if best_ratio is None:
            best_ratio = per.copy()
            best_off[keys] = centre[keys] + delta
        else:
            better = per < best_ratio
            best_ratio = np.where(better, per, best_ratio)
            best_off[keys[better]] = centre[keys[better]] + delta
    tables[0] = np.maximum(tables[0] + best_off, 0)
    s, X, R = evaluate_levels(params, tables, x)
    theta = theta_of(params, s, R[0] << 0)
    err, tol = error_ratio(params, x, theta)
    ratio = np.abs(err) / tol
    widths = [int(R[j].max()).bit_length() for j in range(d + 1)]
    stats = {"worst_x": int(x[np.argmax(ratio)]), "mean_ratio": float(ratio.mean())}
    return Design(params, tables, widths, float(ratio.max()),
                  float(np.min(tol - np.abs(err))), stats)


def rotation_count(params: InvSqrtParams) -> int:
    """z_pow gates that are neither Clifford nor T (bits F-3 and above are free or one T)."""

    return max(0, params.F - 3)


def predicted_cost(design: Design, toffoli: float, qubits: int) -> dict:
    """Predicted verifier cost from static counts and the model's exhaustive error."""

    n_rot = rotation_count(design.params)
    margin = design.min_margin_turns
    eps = math.pi * margin / n_rot if margin > 0 else 0.0
    if eps <= 0:
        return {"score": math.inf, "eps": 0.0, "t_total": math.inf, "C": math.inf}
    t_total = 1 + n_rot * (0.56 * math.log2(1 / eps) + 5.3)
    c = toffoli + t_total / 4
    return {"score": qubits * c, "C": c, "eps": eps, "t_total": t_total,
            "rotations": n_rot, "ratio_vs_reference": REFERENCE_SCORE / (qubits * c)}


# ----------------------------------------------------------------------------------------
# Circuit.


def _stage_slices(w0: int):
    """(shift, slice width) of the denormaliser stages 8, 4, 2, 1 (s <= 10)."""

    out = []
    cum = 0
    for sh in (8, 4, 2, 1):
        cum = min(10, cum + sh)
        out.append((sh, w0 + cum))
    return out


def build_invsqrt_circuit(params: InvSqrtParams | None = None, _stop: str | None = None):
    """Return the kickmix circuit for ``params`` (defaults: the tuned parameters)."""

    import kickmix as km

    params = params or InvSqrtParams()
    design = make_design(params)
    k, d, w, f = params.k, params.degree, params.w, params.f
    widths = design.widths
    F = params.F

    b = km.CircuitBuilder()
    x = b.create_quantum_register(WIDTH, name="x")
    flags = b.alloc_qubits(len(PAIR_STAGES))
    b.reset(flags) if hasattr(b, "reset") else None

    def normalise_stage(j: int, inverse: bool):
        sh = PAIR_STAGES[j]
        top = x[WIDTH - sh:]
        if inverse:
            b.right_rotate(x, sh, control=flags[j])
        else:
            pass
        b.x(top)
        if len(top) == 1:
            b.cx(top[0], flags[j])
        else:
            b.multi_controlled_x(top, flags[j])
        b.x(top)
        if not inverse:
            b.left_rotate(x, sh, control=flags[j])

    # --- forward
    for j in range(len(PAIR_STAGES)):
        normalise_stage(j, False)

    if _stop == 'norm':
        return b.finish_circuit()
    addr = x[w:]
    low = x[:w]
    b.x(low)  # V = complement of the low bits

    regs = [b.alloc_qubits(widths[j]) for j in range(d + 1)]
    offs = []
    pos = 0
    for j in range(d + 1):
        offs.append(pos)
        pos += widths[j]
    table_words = [
        sum(int(design.tables[j][a]) << offs[j] for j in range(d + 1))
        for a in range(1 << k)
    ]
    target = km.array([q for j in range(d + 1) for q in regs[j]])
    b.init_lookup(table=table_words, address=addr, target=target)

    if _stop == 'lookup':
        return b.finish_circuit()
    tmp_len = 0
    plan = []  # (level, row, src_slice, dst_offset)
    for j in range(d - 1, -1, -1):
        for i in range(params.drop[j], w):
            sh = w + f[j + 1] - f[j] - i
            m = widths[j + 1]
            if sh >= m:
                continue
            if sh >= 0:
                lo, off = sh, 0
            else:
                lo, off = 0, -sh
            length = m - lo
            plan.append((j, i, lo, off, length))
            tmp_len = max(tmp_len, length)
    tmp = b.alloc_qubits(tmp_len) if tmp_len else None

    def row(item, inverse):
        j, i, lo, off, length = item
        src = regs[j + 1][lo:lo + length]
        t = tmp[:length]
        b.init_and(x[i], src, t)
        if inverse:
            b.isub(t, target=regs[j][off:])
        else:
            b.iadd(t, target=regs[j][off:])
        b.del_and(x[i], src, t)

    for item in plan:
        row(item, False)
    if tmp is not None:
        b.free(tmp)

    if _stop == 'rows':
        return b.finish_circuit()
    # --- denormalise: Theta = y << s ; register Theta has w0 + 10 qubits
    w0 = widths[0]
    extra = b.alloc_qubits(10)
    theta_reg = km.array(list(regs[0]) + list(extra))
    # s bit for shift 8 is flags[0] (16-bit normaliser stage), 4 -> flags[1], 2 -> flags[2], 1 -> flags[3]
    slices = _stage_slices(w0)
    for idx, (sh, width) in enumerate(slices):
        b.left_rotate(theta_reg[:width], sh, control=flags[idx])

    if _stop == 'denorm':
        return b.finish_circuit()
    # --- phase
    top = f[0] + 10  # bit j has weight 2**(j - top) turns; bit `top` is a whole turn
    for jbit in range(params.guard, top):
        b.z_pow(theta_reg[jbit], Fraction(1, 2 ** (top - jbit - 1)))

    # --- undo
    for idx, (sh, width) in reversed(list(enumerate(slices))):
        b.right_rotate(theta_reg[:width], sh, control=flags[idx])
    b.free(extra)

    tmp = b.alloc_qubits(tmp_len) if tmp_len else None
    for item in reversed(plan):
        row(item, True)
    if tmp is not None:
        b.free(tmp)
    b.del_lookup(table=table_words, address=addr, target=target)
    for j in range(d + 1):
        b.free(regs[j])
    b.x(low)
    for j in reversed(range(len(PAIR_STAGES))):
        normalise_stage(j, True)
    b.free(flags)
    return b.finish_circuit()
