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
import hashlib
import json
import math
import re
import tempfile
from fractions import Fraction
from pathlib import Path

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
    f: tuple[int, ...] = (28, 28, 26)       # fractional bits of r_0 .. r_d
    drop: tuple[int, ...] = (0, 4)          # lowest row index kept, per level j = 0..d-1
    phase_bits: int = 37                    # F: resolution of the applied phase, 2**-F turns
    offsets: int = 4                        # search +-offsets around the b_0 trim estimate
    booth: bool = False                     # radix-4 Booth digits instead of one row per bit of V
    balanced: bool = False                  # balanced digits +-1 (no AND, no tmp): u = 2V - (2^w - 1)

    def __post_init__(self):
        if len(self.f) != self.degree + 1 or len(self.drop) != self.degree:
            raise ValueError("f needs degree+1 entries and drop needs degree entries")
        if self.booth and self.balanced:
            raise ValueError("booth and balanced are alternative row schemes")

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


def unit(R: np.ndarray, sh: int) -> np.ndarray:
    """``R >> sh`` (``R << -sh`` for a negative shift): the add-row of one bit of V."""

    return (R >> min(sh, 62)) if sh >= 0 else (R << -sh)


def unit_round(R: np.ndarray, sh: int) -> np.ndarray:
    """``R / 2**sh`` rounded half up (``R << -sh`` for a negative shift): the balanced add-row."""

    return ((R + (1 << (sh - 1))) >> sh) if sh >= 1 else (R << -sh)


def booth_digits(params: InvSqrtParams, j: int) -> int:
    """Radix-4 Booth digits of level ``j``: bits drop..w-1 plus a virtual zero above them."""

    return (params.w - params.drop[j] + 2) // 2


def booth_digit(V: np.ndarray, lo: int, w: int, i: int) -> np.ndarray:
    """Booth digit -2*v[i+1] + v[i] + v[i-1] of the bits of V in [lo, w) (others are 0)."""

    def bit(t: int):
        return ((V >> t) & 1) if lo <= t < w else 0

    return -2 * bit(i + 1) + bit(i) + bit(i - 1)


def evaluate_levels(params: InvSqrtParams, tables: list[np.ndarray], x: np.ndarray,
                    collect: dict | None = None):
    """Run the fixed-point pipeline; returns (s, X, [R_0..R_d]) as int64 arrays.

    ``collect``, if given, receives the largest value of every add-row (key (j, i)) and the
    largest sum of the rows of every level (key j), which size the circuit's registers.
    """

    k, d, w, f = params.k, params.degree, params.w, params.f
    s, X = normalise(x)
    A = X >> w
    V = (1 << w) - 1 - (X & ((1 << w) - 1))
    R = [None] * (d + 1)
    R[d] = tables[d][A].copy()
    for j in range(d - 1, -1, -1):
        total = np.zeros_like(A)
        if params.balanced:
            for i in range(params.drop[j], w):
                sh = w + f[j + 1] - f[j] - i
                sgn = 2 * ((V >> i) & 1) - 1
                total += sgn * unit_round(R[j + 1], sh)
        elif params.booth:
            lo = params.drop[j]
            for m in range(booth_digits(params, j)):
                i = lo + 2 * m
                dig = booth_digit(V, lo, w, i)
                sh = w + f[j + 1] - f[j] - i
                mag = np.where(np.abs(dig) == 1, unit(R[j + 1], sh),
                               np.where(np.abs(dig) == 2, unit(R[j + 1], sh - 1), 0))
                total += np.sign(dig) * mag
                if collect is not None:
                    collect[(j, m)] = max(collect.get((j, m), 0), int(mag.max()))
        else:
            for i in range(params.drop[j], w):
                sh = w + f[j + 1] - f[j] - i
                add = unit(R[j + 1], sh)
                add = ((V >> i) & 1) * add
                total += add
                if collect is not None:
                    collect[(j, i)] = int(add.max())
        R[j] = tables[j][A] + total
        if collect is not None:
            collect[j] = int(np.abs(total).max()) if params.balanced else int(total.max())
            if params.booth or params.balanced:
                collect[("min", j)] = int(total.min())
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
    win: list               # bits of the row sum of level j (window = win + 1 carry bit)
    row_bits: dict          # (j, i) -> bit length of the largest add-row
    worst_ratio: float
    min_margin_turns: float
    stats: dict


def _fit_tables(params: InvSqrtParams) -> list[np.ndarray]:
    k, d, w, f = params.k, params.degree, params.w, params.f
    tables = [np.zeros(1 << k, dtype=np.int64) for _ in range(d + 1)]
    tmax = 1.0 - 2.0**-w
    width_m = 2.0 ** (w - 20)
    # variable of the polynomial: t = V / 2**w (rows) or u = 2 t - tmax (balanced +-1 digits)
    lo_v, hi_v = (-tmax, tmax) if params.balanced else (0.0, tmax)
    ts = np.linspace(lo_v, hi_v, 2049)
    for A in range(1 << (k - 2), 1 << k):
        m_top = (A + 1) * width_m

        def g(v, m_top=m_top):
            t = (v + tmax) / 2.0 if params.balanced else v
            return (m_top - width_m * (t + 2.0**-w)) ** -0.5

        b = remez_relative(g, d, lo_v, hi_v)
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


def _trim_b0(params: InvSqrtParams, tables: list[np.ndarray]) -> list[np.ndarray]:
    """Trim b_0 per interval against the exact model (float64; only used when refitting)."""

    k = params.k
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
    tables = [t.copy() for t in tables]
    tables[0] = np.maximum(tables[0] + best_off, 0)
    return tables


def refit_tables(params: InvSqrtParams) -> list[np.ndarray]:
    """Fit and trim the quantised coefficient tables from scratch (float64 Remez fit)."""

    return _trim_b0(params, _fit_tables(params))


# ----------------------------------------------------------------------------------------
# Frozen coefficient tables.  The fitter above uses float64 libm / LAPACK, whose last bits
# differ between platforms; a one-ulp difference in a rounded coefficient changes the circuit.
# The tables of the shipped parameters are therefore committed (our own fitter's output, not
# dataset content) and the build uses them verbatim, with integer arithmetic from there on.

DATA_DIR = Path(__file__).resolve().parent / "data"


def params_key(params: InvSqrtParams) -> dict:
    key = {"k": params.k, "degree": params.degree, "f": list(params.f),
           "drop": list(params.drop), "phase_bits": params.phase_bits,
           "offsets": params.offsets}
    if params.balanced:
        key["balanced"] = True  # signed +-1 digits: another polynomial variable and rounding
    if params.booth:
        key["booth"] = True  # the model (rounding of the add terms) differs from the plain rows
    return key


def frozen_path(params: InvSqrtParams) -> Path:
    return DATA_DIR / f"invsqrt_coeffs_k{params.k}_d{params.degree}.json"


def tables_sha256(params_dict: dict, tables: list[list[int]]) -> str:
    """sha256 of the canonical JSON of {params, tables} (sorted keys, no whitespace)."""

    canon = json.dumps({"params": params_dict, "tables": tables}, sort_keys=True,
                       separators=(",", ":"))
    return hashlib.sha256(canon.encode("ascii")).hexdigest()


def freeze_tables(params: InvSqrtParams, path: Path | None = None) -> Path:
    """Refit and write the frozen table file for ``params`` (run by scripts/freeze_invsqrt_coeffs.py)."""

    tables = [[int(v) for v in t] for t in refit_tables(params)]
    pk = params_key(params)
    doc = {"schema": 1,
           "description": "quantised minimax coefficients b_0..b_d per interval, output of "
                          "vqcc/invsqrt_fit.py + trim; index = interval address A (unused "
                          "addresses below 2**(k-2) are 0)",
           "params": pk, "tables": tables, "sha256": tables_sha256(pk, tables)}
    path = path or frozen_path(params)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="ascii")
    return path


def load_frozen_tables(params: InvSqrtParams) -> list[np.ndarray] | None:
    """The committed tables for ``params``, or None if no file matches these parameters.

    Raises ValueError if a matching file exists but its sha256 does not verify."""

    path = frozen_path(params)
    if not path.is_file():
        return None
    doc = json.loads(path.read_text(encoding="ascii"))
    if doc["params"] != params_key(params):
        return None
    if tables_sha256(doc["params"], doc["tables"]) != doc["sha256"]:
        raise ValueError(f"{path}: sha256 does not match its content")
    return [np.array(t, dtype=np.int64) for t in doc["tables"]]


@functools.lru_cache(maxsize=32)
def make_design(params: InvSqrtParams, refit: bool = False) -> Design:
    """Frozen tables (default, when they exist for ``params``) or a refit; exhaustive error."""

    d = params.degree
    tables = None if refit else load_frozen_tables(params)
    if tables is None:
        tables = refit_tables(params)
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    collect: dict = {}
    s, X, R = evaluate_levels(params, tables, x, collect)
    theta = theta_of(params, s, R[0])
    err, tol = error_ratio(params, x, theta)
    ratio = np.abs(err) / tol
    widths = [int(R[j].max()).bit_length() for j in range(d + 1)]
    stats = {"worst_x": int(x[np.argmax(ratio)]), "mean_ratio": float(ratio.mean())}
    win = [int(collect[j]).bit_length() for j in range(d)]
    row_bits = {key: int(v).bit_length() for key, v in collect.items()
                if isinstance(key, tuple) and isinstance(key[0], int)}
    stats["min_total"] = [collect.get(("min", j), 0) for j in range(d)]
    return Design(params, tables, widths, win, row_bits, float(ratio.max()),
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


def _shift_left(b, reg, sh: int, control, length: int):
    """Controlled ``reg[:length] <<= sh`` for data whose top ``sh`` qubits (of the slice that
    the caller guarantees, ``length + sh`` qubits) are zero: a chain of controlled swaps."""

    for p in range(length - 1, -1, -1):
        b.cswap(control, reg[p], reg[p + sh])


def _shift_right(b, reg, sh: int, control, length: int):
    for p in range(length):
        b.cswap(control, reg[p], reg[p + sh])


def _denorm_chain_lengths(w0: int) -> list[tuple[int, int, int]]:
    """(flag index, shift, chain length) of the denormaliser stages in the order they are
    applied, for s in 0..10.  Small shifts first: a stage only has to swap the bits that
    can be occupied so far, i.e. ``w0`` plus the largest shift already applied for any
    s that needs this stage (smallest-first needs 118 swaps for w0 = 28, largest-first 128)."""

    out = []
    for sh in (1, 2, 4, 8):
        before = max(s & (sh - 1) for s in range(11) if s & sh)
        out.append((3 - (sh.bit_length() - 1), sh, w0 + before))  # flag j <-> s bit 3 - j
    return out


def _gidney_add(b, a, t, cin, inverse: bool) -> None:
    """``t += a + cin`` (``t -= a + cin`` if ``inverse``) modulo ``2**len(t)``: Gidney's ripple
    adder (one AND per bit, carries cleared by measurement-based uncomputation) written out so
    that (i) the carry-in is an existing qubit and (ii) ``a`` may list the SAME qubit several
    times (a sign-extension bit): every use toggles it by the carry and restores it at once.
    ``a[p]`` and ``t[p]`` are the addend and target bits of weight 2**p.  The only measurements
    are the X-basis measurements of the carry qubits inside ``del_and`` (known AND of two
    qubits, followed by the CZ phase fix-up)."""

    n = len(t)
    if inverse:  # t - (a + cin) = ~(~t + a + cin)
        for q in t:
            b.x(q)
    ws = b.alloc_qubits(n - 1) if n > 1 else []
    c = [cin] + list(ws)
    same = [a[p] == c[p] for p in range(n - 1)]  # addend bit is the carry qubit itself
    for p in range(n - 1):
        if same[p]:  # a_p ^ c_p = 0, so c_{p+1} = c_p
            b.cx(c[p], c[p + 1])
            continue
        b.cx(c[p], a[p])
        b.cx(c[p], t[p])
        b.init_and(a[p], t[p], c[p + 1])
        b.cx(c[p], c[p + 1])
        b.cx(c[p], a[p])
    top = n - 1
    if a[top] != c[top]:
        b.cx(a[top], t[top])
        b.cx(c[top], t[top])
    for p in reversed(range(n - 1)):
        b.cx(c[p], c[p + 1])
        if not same[p]:
            b.cx(c[p], a[p])
            b.del_and(a[p], t[p], c[p + 1])
            b.cx(c[p], a[p])
            b.cx(a[p], t[p])
    if n > 1:
        b.free(ws)
    if inverse:
        for q in t:
            b.x(q)


def build_invsqrt_circuit(params: InvSqrtParams | None = None, _stop: str | None = None,
                          refit: bool = False):
    """Return the kickmix circuit for ``params`` (defaults: the tuned parameters).

    Uses the frozen coefficient table when one matches ``params``; ``refit=True`` (the tuner)
    fits from scratch instead."""

    import kickmix as km

    params = params or InvSqrtParams()
    design = make_design(params, refit)
    k, d, w, f = params.k, params.degree, params.w, params.f
    widths, win = design.widths, design.win

    b = km.CircuitBuilder()
    x = b.create_quantum_register(WIDTH, name="x")
    flags = b.alloc_qubits(len(PAIR_STAGES))

    def normalise_stage(j: int, inverse: bool):
        sh = PAIR_STAGES[j]
        top = x[WIDTH - sh:]
        if inverse:
            _shift_right(b, x, sh, flags[j], WIDTH - sh)
        b.x(top)
        if len(top) == 1:
            b.cx(top[0], flags[j])
        else:
            b.multi_controlled_x(top, flags[j])
        b.x(top)
        if not inverse:
            _shift_left(b, x, sh, flags[j], WIDTH - sh)

    for j in range(len(PAIR_STAGES)):
        normalise_stage(j, False)
    if _stop == "norm":
        return b.finish_circuit()

    addr = x[w:]
    low = x[:w]
    b.x(low)  # V = complement of the low bits

    # Level registers.  A level whose rows sum to < 2**win is added into a window of
    # win + 1 qubits (the top one starts at 0 and catches the carry); the bits above the
    # window form H and receive that carry once, with a controlled increment.
    lr, tg, carry = [], [], []
    for j in range(d + 1):
        n = widths[j]
        junk = 2 if params.balanced else 1  # window carry qubits (balanced: carry and sign)
        if j < d and win[j] + junk < n:
            c = win[j]
            low_q = b.alloc_qubits(c)
            cy = b.alloc_qubits(junk)
            high_q = b.alloc_qubits(n - c)
            lr.append(list(low_q) + list(high_q))
            tg.append(list(low_q) + list(cy))
            carry.append((list(cy), list(high_q)) if params.balanced else (cy[0], list(high_q)))
        else:
            q = b.alloc_qubits(n)
            lr.append(list(q))
            tg.append(list(q))
            carry.append(None)

    table_words = [0] * (1 << k)
    for a in range(1 << k):
        word = 0
        pos = 0
        for j in range(d + 1):
            word |= int(design.tables[j][a]) << pos
            pos += widths[j]
        table_words[a] = word
    target = km.array([q for j in range(d + 1) for q in lr[j]])
    nbits = len(target)
    # Own QROM over the 3/4 of the address space that occurs (A >= 2**(k-2)).  Its inverse
    # is the library's del_lookup, which uses measurement-based uncomputation.
    with b.unary_iteration(addr, range(1 << (k - 2), 1 << k)) as it:
        for value, match in it:
            word = table_words[value]
            for bit in range(nbits):
                if (word >> bit) & 1:
                    b.cx(match, target[bit])
    if _stop == "lookup":
        return b.finish_circuit()

    tmp_len = 0
    plan = []  # plain: (level, row index, source low bit, target offset, AND length)
    if params.balanced:
        for j in range(d - 1, -1, -1):
            for i in range(params.drop[j], w):
                sh = w + f[j + 1] - f[j] - i
                plan.append((j, i))
                pass  # no addend register
    elif params.booth:
        for j in range(d - 1, -1, -1):
            for m in range(booth_digits(params, j)):
                plan.append((j, m))
                tmp_len = max(tmp_len, len(tg[j]))
    else:
        for j in range(d - 1, -1, -1):
            for i in range(params.drop[j], w):
                sh = w + f[j + 1] - f[j] - i
                length = design.row_bits.get((j, i), 0)
                if length == 0:
                    continue
                lo, off = (sh, 0) if sh >= 0 else (0, -sh)
                length = min(length, len(lr[j + 1]) - lo)
                plan.append((j, i, lo, off, length))
                tmp_len = max(tmp_len, len(tg[j]) - off)
    tmp = b.alloc_qubits(tmp_len) if tmp_len else None
    if params.booth:
        aux = b.alloc_qubits(2)  # aux[0]: constant |1> (carry-in of a negated digit); aux[1]: sel2
        dummy, sel2_q = aux[0], aux[1]
        b.x(dummy)

    def row_balanced(item, inverse):
        """Row i of level j with the balanced digit s_i = +1 if V_i else -1:
        target += s_i * (R >> sh_i).  For s_i = -1 the addend is the ones' complement of the
        shifted source over the whole window (sign extension), taken IN PLACE on the source
        register by CX gates from neg = ~V_i, and the +1 of the two's complement is the
        carry-in of the adder, which is the qubit neg itself.  The sign-extension positions
        use the single qubit neg as addend bit (see ``_gidney_add``), so there is no addend
        register at all: no AND and no measurement here, only Clifford gates around one
        adder."""
        j, i = item
        sh = w + f[j + 1] - f[j] - i
        src = lr[j + 1]
        wr = len(src)
        nt = len(tg[j])
        nq = x[i]
        b.x(nq)  # nq = neg
        # Rounding to nearest: R / 2**sh = (R >> sh) + R[sh-1] (half up).  s_i * round(.) for
        # s_i = -1 is ~(R >> sh) + (1 - R[sh-1]): the carry-in is R[sh-1] ^ neg, i.e. the
        # source bit below the cut complemented in place with the others.
        cin = nq
        addend, srcs = [], []
        if 1 <= sh <= wr:
            cin = src[sh - 1]
            srcs.append(cin)
        for p_ in range(nt):
            q_ = p_ + sh
            if 0 <= q_ < wr:
                addend.append(src[q_])
                srcs.append(src[q_])
            else:
                addend.append(nq)
        for q_ in srcs:
            b.cx(nq, q_)
        _gidney_add(b, addend, list(tg[j]), cin, inverse)
        for q_ in srcs:
            b.cx(nq, q_)
        b.x(nq)

    def row_booth(item, inverse):
        """One radix-4 Booth digit of level j: target += d * (R >> sh_i), d in -2..2, where
        d = -2 v[i+1] + v[i] + v[i-1].  sel1 = v[i] ^ v[i-1] (kept in x[i] while the digit is
        active), sel2 = (v[i+1] ^ v[i-1]) & ~sel1 (one AND into aux[1]), neg = v[i+1].  The
        addend is tmp = sel1*S1 ^ sel2*S2, ones'-complemented over the whole window when neg;
        the missing +1 of the two's complement enters through the dummy |1> in front of the
        adder, whose carry out is exactly neg.  tmp is cleared by measurement-based
        uncomputation (X-basis measurement of a qubit that is a known AND/XOR of other qubits,
        then the phase fix-up); nothing is ever measured in the Z basis."""
        j, m = item
        lo = params.drop[j]
        i = lo + 2 * m
        sh1 = w + f[j + 1] - f[j] - i
        a_q = x[i - 1] if i - 1 >= lo else None
        b_q = x[i] if i < w else None
        c_q = x[i + 1] if i + 1 < w else None
        src = lr[j + 1]
        wr = len(src)
        nt = len(tg[j])
        if b_q is not None and a_q is not None:
            b.cx(a_q, b_q)  # b_q now holds sel1
        sel1 = b_q if b_q is not None else a_q
        ctl2 = None
        if b_q is not None:
            ctl2 = c_q if a_q is None else (a_q if c_q is None else c_q)
            if a_q is None and c_q is None:
                ctl2 = None
        has2 = ctl2 is not None

        def dance(fn):  # make (~sel1, v[i+1]^v[i-1]) available as plain qubits, then restore
            b.x(sel1)
            if a_q is not None and c_q is not None:
                b.cx(a_q, c_q)
            fn()
            if a_q is not None and c_q is not None:
                b.cx(a_q, c_q)
            b.x(sel1)

        if has2:
            dance(lambda: b.init_and(sel1, ctl2, sel2_q))
        terms = []  # per target position p: [(select qubit, source qubit), ...]
        for p in range(nt):
            t = []
            if 0 <= p + sh1 < wr:
                t.append((sel1, src[p + sh1]))
            if has2 and 0 <= p + sh1 - 1 < wr:
                t.append((sel2_q, src[p + sh1 - 1]))
            terms.append(t)
        neg = c_q
        addend = [neg] + list(tmp[:nt]) if neg is not None else list(tmp[:nt])
        target_q = ([dummy] + list(tg[j])) if neg is not None else list(tg[j])

        def load():
            for p, t in enumerate(terms):
                if len(t) >= 1:
                    b.init_and(t[0][0], t[0][1], tmp[p])
                if len(t) == 2:
                    b.ccx(t[1][0], t[1][1], tmp[p])
            if neg is not None:
                for p in range(nt):
                    b.cx(neg, tmp[p])

        def unload():
            if neg is not None:
                for p in range(nt):
                    b.cx(neg, tmp[p])
            for p, t in enumerate(terms):
                if len(t) == 1:
                    b.del_and(t[0][0], t[0][1], tmp[p])
                elif len(t) == 2:
                    bit = b.alloc_bits(1)[0]
                    b.hmr(tmp[p], bit)
                    b.push_condition(bit)
                    b.cz(t[0][0], t[0][1])
                    b.cz(t[1][0], t[1][1])
                    b.pop_condition()

        load()
        if inverse:
            if neg is not None:
                b.cx(neg, dummy)
            b.isub(km.array(addend), target=km.array(target_q))
        else:
            b.iadd(km.array(addend), target=km.array(target_q))
            if neg is not None:
                b.cx(neg, dummy)
        unload()
        if has2:
            dance(lambda: b.del_and(sel1, ctl2, sel2_q))
        if b_q is not None and a_q is not None:
            b.cx(a_q, b_q)

    def row(item, inverse):
        if params.balanced:
            return row_balanced(item, inverse)
        if params.booth:
            return row_booth(item, inverse)
        j, i, lo, off, length = item
        src = lr[j + 1][lo:lo + length]
        t = tmp[:length]
        b.init_and(x[i], km.array(src), t)
        # The adder is cheaper when the (always zero) upper part of the offset is explicit.
        full = tmp[:len(tg[j]) - off]
        target_j = km.array(tg[j][off:])
        if inverse:
            b.isub(full, target=target_j)
        else:
            b.iadd(full, target=target_j)
        b.del_and(x[i], km.array(src), t)

    def settle(j, inverse):
        if carry[j] is None:
            return
        if params.balanced:
            # window = two's complement of win + 2 bits: A = low + total in (-2**win, 2**(win+1));
            # H += (bit win & ~sign) - sign   (A < 0 borrows from H, A >= 2**win carries into it)
            (bw, sg), high_q = carry[j]
            up = b.alloc_qubits(1)[0]
            b.x(sg)
            b.init_and(bw, sg, up)
            b.x(sg)
            if inverse:
                b.iadd(1, target=km.array(high_q), control=sg)
                b.isub(1, target=km.array(high_q), control=up)
            else:
                b.isub(1, target=km.array(high_q), control=sg)
                b.iadd(1, target=km.array(high_q), control=up)
            b.x(sg)
            b.del_and(bw, sg, up)
            b.x(sg)
            b.free(up)
            return
        cy, high_q = carry[j]
        if inverse:
            b.isub(1, target=km.array(high_q), control=cy)
        else:
            b.iadd(1, target=km.array(high_q), control=cy)

    last = None
    for item in plan:
        if last is not None and item[0] != last:
            settle(last, False)
        row(item, False)
        last = item[0]
    if last is not None:
        settle(last, False)
    if params.booth:
        b.x(dummy)
        b.free(aux)
    if tmp is not None:
        b.free(tmp)
    if _stop == "rows":
        return b.finish_circuit()

    # --- denormalise: Theta = y << s ; the register has w0 + 10 qubits
    w0 = widths[0]
    extra = b.alloc_qubits(10)  # y <= 1 and s <= 10: y << s has at most f0 + 11 bits
    theta_reg = km.array(lr[0] + list(extra))
    # s bit of weight 8 is flags[0] (the 16-bit normaliser stage), 4 -> flags[1], ...
    chains = _denorm_chain_lengths(w0)
    for idx, sh, length in chains:
        _shift_left(b, theta_reg, sh, flags[idx], length)
    if _stop == "denorm":
        return b.finish_circuit()

    # --- phase: bit j of Theta has weight 2**(j - top) turns; bit `top` is a whole turn
    top = f[0] + 10
    for jbit in range(params.guard, top):
        b.z_pow(theta_reg[jbit], Fraction(1, 2 ** (top - jbit - 1)))

    # --- undo
    for idx, sh, length in reversed(chains):
        _shift_right(b, theta_reg, sh, flags[idx], length)
    b.free(extra)

    tmp = b.alloc_qubits(tmp_len) if tmp_len else None
    if params.booth:
        aux = b.alloc_qubits(2)
        dummy, sel2_q = aux[0], aux[1]
        b.x(dummy)
    last = None
    for item in reversed(plan):
        if item[0] != last:
            settle(item[0], True)  # undo this level's carry increment before its rows
        row(item, True)
        last = item[0]
    if params.booth:
        b.x(dummy)
        b.free(aux)
    if tmp is not None:
        b.free(tmp)
    b.del_lookup(table=table_words, address=addr, target=target)
    for j in range(d + 1):
        if carry[j] is not None:
            b.free(km.array(carry[j][0] if params.balanced else [carry[j][0]]))
        b.free(km.array(lr[j]))
    b.x(low)
    for j in reversed(range(len(PAIR_STAGES))):
        normalise_stage(j, True)
    b.free(flags)
    return b.finish_circuit()


_BIT_NAME = re.compile(r"b(\d+)\Z")
_TOKEN = re.compile(r"\S+")

#: Classical-bit writers and the operand signature (after the opcode, before ``if``):
#: ``HMR q b``: qubit, written bit.  ``BIT_STORE0/1 b``: written bit.  ``BIT_INVERT b``: toggles
#: the bit in place (read-modify-write).  Any of them may carry a trailing ``if bM`` (M is read).
_WRITER_SIGNATURES = {
    "HMR": ("q", "w"),
    "BIT_STORE0": ("w",),
    "BIT_STORE1": ("w",),
    "BIT_INVERT": ("m",),
}


def canonical_kmx_text(kmx: str) -> str:
    """``kmx`` rewritten SSA-style: every instruction that WRITES a classical bit gets a fresh
    canonical id ``b0, b1, ...`` (in program order); every read uses the id most recently
    assigned to that physical bit.  Operands are parsed structurally, by opcode signature
    (never "the last token"):

    * ``HMR q b``: ``b`` is written (fresh id); ``BIT_STORE0 b`` / ``BIT_STORE1 b``: ``b`` is
      written (fresh id); ``BIT_INVERT b`` toggles ``b`` in place and keeps its current id (the
      instruction itself stays in the text, so the toggle is still part of the fingerprint).
    * ``<anything> if bM``: ``bM`` is READ (never the written bit), also for the writers above.
    * ``PUSH_CONDITION if bM`` opens a scope that reads ``bM``; ``POP_CONDITION`` closes it.

    CONDITIONAL definitions, i.e. an ``HMR`` / ``BIT_STORE0`` / ``BIT_STORE1`` with its own
    ``if bM`` or inside one or more PUSH_CONDITION scopes, only change the bit when the
    condition holds, so the new value depends on the previous one and on every condition: the
    written bit gets a fresh id and the line is suffixed with
    `` ; keep <old id> cond <condition ids, outermost first, own ``if`` last>`` (a phi node).
    Two circuits that differ only in such a condition therefore fingerprint differently.
    ``BIT_INVERT`` stays an in-place toggle that keeps the bit's id even when conditional (the
    current circuit has ~10k of them inside PUSH_CONDITION scopes and its pinned fingerprint
    must not change): the bit's id, the enclosing ``PUSH_CONDITION if bM`` line and any own
    ``if bM`` are all visible in the canonical text, so a different condition still gives a
    different text.  Unconditional lines keep the exact earlier text, so circuits without
    conditional HMR/BIT_STORE fingerprint exactly as before.  A bit read before any write gets a fresh id at its first
    appearance.

    The kickmix builder reuses freed classical bits in a platform-dependent order, so physical
    bit numbers differ between builds while the data flow is identical; SSA ids erase that.

    Fails closed (ValueError) on anything not understood: unbalanced scopes, a writer with the
    wrong operand shape, or a bare classical-bit operand (not after ``if``) on an unknown
    opcode, which might be a writer."""
    scopes: list[str] = []  # canonical ids of the open PUSH_CONDITION conditions
    cur: dict[str, str] = {}
    counter = 0

    def fresh(phys: str) -> str:
        nonlocal counter
        cur[phys] = "b%d" % counter
        counter += 1
        return cur[phys]

    def read(phys: str) -> str:
        return cur[phys] if phys in cur else fresh(phys)

    def bad(line: str, why: str) -> ValueError:
        return ValueError(f"canonical_kmx_text: {why}: {line.strip()}")

    out = []
    for line in kmx.splitlines(keepends=True):
        toks = list(_TOKEN.finditer(line))
        if not toks:
            out.append(line)
            continue
        words = [t.group() for t in toks]
        op = words[0]
        cond_idx = words.index("if") if "if" in words else None
        if cond_idx is not None:
            if cond_idx + 2 != len(words) or not _BIT_NAME.match(words[cond_idx + 1]):
                raise bad(line, "malformed 'if' clause")
            operands = list(range(1, cond_idx))
            cond_phys = words[cond_idx + 1]
        else:
            operands = list(range(1, len(words)))
            cond_phys = None
        repl: dict[int, str] = {}  # token index -> replacement text
        suffix = ""
        if op == "POP_CONDITION":
            if not scopes or len(words) != 1:
                raise bad(line, "unbalanced or malformed POP_CONDITION")
            scopes.pop()
        elif op == "PUSH_CONDITION":
            if cond_idx != 1 or operands:
                raise bad(line, "malformed PUSH_CONDITION")
            repl[cond_idx + 1] = read(cond_phys)
            scopes.append(repl[cond_idx + 1])
        elif op in _WRITER_SIGNATURES:
            sig = _WRITER_SIGNATURES[op]
            if len(operands) != len(sig):
                raise bad(line, f"{op} expects {len(sig)} operand(s)")
            conds = list(scopes)
            if cond_phys is not None:
                repl[cond_idx + 1] = read(cond_phys)  # the condition is read BEFORE the write
                conds.append(repl[cond_idx + 1])
            for i, kind in zip(operands, sig):
                if kind == "q":
                    continue
                if not _BIT_NAME.match(words[i]):
                    raise bad(line, "classical bit operand expected")
                phys = words[i]
                if kind == "m":
                    repl[i] = read(phys)  # in-place toggle keeps its id, conditional or not
                elif conds:
                    old = read(phys)
                    repl[i] = fresh(phys)
                    suffix = " ; keep %s cond %s" % (old, " ".join(conds))
                else:
                    repl[i] = fresh(phys)
        else:
            for i in operands:
                if _BIT_NAME.match(words[i]):
                    raise bad(line, "classical bit operand on an opcode with no known signature")
            if cond_phys is not None:
                repl[cond_idx + 1] = read(cond_phys)
        pieces, pos = [], 0
        for i in sorted(repl):
            st, en = toks[i].span()
            pieces += [line[pos:st], repl[i]]
            pos = en
        pieces.append(line[pos:])
        text = "".join(pieces)
        if suffix:
            text = text.rstrip("\r\n") + suffix + line[len(line.rstrip("\r\n")):]
        out.append(text)
    if scopes:
        raise ValueError("canonical_kmx_text: PUSH_CONDITION never closed")
    return "".join(out)


def canonical_fingerprint(circuit) -> str:
    """Platform-independent build fingerprint: sha256 of the circuit's kmx text rewritten
    SSA-style (see ``canonical_kmx_text``: every classical-bit write gets a fresh id).

    The raw ``.kmb`` bytes depend on how the installed kickmix build numbers classical bits
    in the measurement-based uncomputation (it differs between the macOS and Linux wheels);
    the quantum operations do not.  This fingerprint is identical on every machine."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "c.kmx"
        circuit.to_file(str(path), format="kmx")
        text = path.read_text(encoding="utf-8")
    return hashlib.sha256(canonical_kmx_text(text).encode("utf-8")).hexdigest()
