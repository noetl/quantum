"""An original circuit for the phase exp(2 pi i / sqrt(x)) (competition task invsqrt).

Design (all of it this repository's own; see tasks/invsqrt/README.md):

1. Normalise ``x`` in place by whole bit-pairs, ``X = x * 4**s`` in [2**20, 2**22),
   with a logarithmic shifter (flags for 16/8/4/2-bit shifts, ``s`` kept in 4 qubits).
2. ``A`` = the top ``k`` bits of ``X`` selects one of 3*2**(k-2) intervals of M = X/2**20.
   ``V`` = the complement of the remaining ``w = 22-k`` bits is the position inside the
   interval, counted down from its upper end.  Only Clifford ``X`` gates are needed.
3. One unary-iteration QROM loads the quantised coefficients ``b_0..b_d`` of a degree-d
   polynomial in ``t = V / 2**w`` (stored values are non-negative; the circuit asserts
   ``R[j] >= 0`` for the table it is built from).
4. Horner evaluation by balanced-digit add-rows: ``r_j = b_j + sum_i s_i * round(r_{j+1} / 2**sh_ij)``
   with ``s_i = +-1`` from the bits of ``V`` (add or subtract, round half up) and per-level
   fractional widths; the row sum is added into a two's-complement window; ``y = r_0 ~ 1/sqrt(M)``.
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
import platform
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
    f: tuple[int, ...] = (28, 27, 24)       # fractional bits of r_0 .. r_d
    drop: tuple[int, ...] = (0, 6)          # lowest row index kept, per level j = 0..d-1
    phase_bits: int = 37                    # F: resolution of the applied phase, 2**-F turns
    offsets: int = 4                        # search +-offsets around the b_0 trim estimate
    joint: int = 1                          # refit only: also try b_1, b_2 +-joint ulp per interval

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


def unit_round(R: np.ndarray, sh: int) -> np.ndarray:
    """``R / 2**sh`` rounded half up (``R << -sh`` for a negative shift): one add-row."""

    return ((R + (1 << (sh - 1))) >> sh) if sh >= 1 else (R << -sh)


def evaluate_levels(params: InvSqrtParams, tables: list[np.ndarray], x: np.ndarray,
                    collect: dict | None = None):
    """Run the fixed-point pipeline; returns (s, X, [R_0..R_d]) as int64 arrays.

    ``collect``, if given, receives the largest |sum of the rows| of every level (key j) and the
    smallest signed sum (key ("min", j)), which size the circuit's windows.
    """

    k, d, w, f = params.k, params.degree, params.w, params.f
    s, X = normalise(x)
    A = X >> w
    V = (1 << w) - 1 - (X & ((1 << w) - 1))
    R = [None] * (d + 1)
    R[d] = tables[d][A].copy()
    for j in range(d - 1, -1, -1):
        total = np.zeros_like(A)
        for i in range(params.drop[j], w):
            sh = w + f[j + 1] - f[j] - i
            sgn = 2 * ((V >> i) & 1) - 1  # balanced digit +-1
            total += sgn * unit_round(R[j + 1], sh)
        R[j] = tables[j][A] + total
        if collect is not None:
            collect[j] = int(np.abs(total).max())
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
    win: list               # bits of max|row sum| of level j (window = win + 2 two's-complement bits)
    worst_ratio: float
    min_margin_turns: float
    stats: dict


def _fit_tables(params: InvSqrtParams) -> list[np.ndarray]:
    k, d, w, f = params.k, params.degree, params.w, params.f
    tables = [np.zeros(1 << k, dtype=np.int64) for _ in range(d + 1)]
    tmax = 1.0 - 2.0**-w
    width_m = 2.0 ** (w - 20)
    # variable of the polynomial: u = 2 V / 2**w - tmax in [-tmax, tmax] (balanced +-1 digits)
    lo_v, hi_v = -tmax, tmax
    ts = np.linspace(lo_v, hi_v, 2049)
    for A in range(1 << (k - 2), 1 << k):
        m_top = (A + 1) * width_m

        def g(v, m_top=m_top):
            t = (v + tmax) / 2.0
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


REFIT_STATS: dict = {}   # filled by the refit: edge hits of the b_0 trim window


def _trim_b0(params: InvSqrtParams, tables: list[np.ndarray], with_ratio: bool = False):
    """Trim b_0 per interval against the exact model (float64; only used when refitting).

    With ``with_ratio`` also returns the per-interval worst (phase error / tolerance)
    (inf for addresses that never occur).  The b_0 choice minimises the worst phase error ratio
    exactly (including the truncation of theta)."""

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
    best_delta = np.zeros(1 << k, dtype=np.int64)
    for delta in range(-params.offsets, params.offsets + 1):
        off = centre[A] + delta
        # exact objective: the phase error (with the truncation of y << s to F bits) / tolerance
        err_t, tol_t = error_ratio(params, x, theta_of(params, s, R[0] + off))
        ratio = np.abs(err_t) / tol_t
        per = np.maximum.reduceat(ratio[order], starts)
        if best_ratio is None:
            best_ratio = per.copy()
            best_off[keys] = centre[keys] + delta
            best_delta[keys] = delta
        else:
            better = per < best_ratio
            best_ratio = np.where(better, per, best_ratio)
            best_off[keys[better]] = centre[keys[better]] + delta
            best_delta[keys[better]] = delta
    # L4: intervals whose chosen delta sits at the edge of the search window (widen
    # ``offsets`` if this is non-zero).  ``_EDGE_FLAGS`` is the per-interval flag of this call;
    # the callers turn it into REFIT_STATS["trim_edge_hits"] for the SELECTED candidates.
    edge = np.zeros(1 << k, dtype=bool)
    edge[keys] = np.abs(best_delta[keys]) == params.offsets
    tables = [t.copy() for t in tables]
    tables[0] = np.maximum(tables[0] + best_off, 0)
    if not with_ratio:
        REFIT_STATS["trim_edge_hits"] = int(edge.sum())
        return tables
    ratio_full = np.full(1 << k, np.inf)
    ratio_full[keys] = best_ratio
    return tables, ratio_full, edge


def _joint_round(params: InvSqrtParams, tables: list[np.ndarray]) -> list[np.ndarray]:
    """Per interval, pick the (b_1, b_2) integers within +-joint ulp of the independently rounded
    ones (b_0 re-trimmed for each choice) that minimise the worst error of the exact model."""

    r = params.joint
    best = None
    for d1 in range(-r, r + 1):
        for d2 in range(-r, r + 1):
            cand = [t.copy() for t in tables]
            cand[1] = np.maximum(cand[1] + d1, 0)
            if params.degree >= 2:
                cand[2] = np.maximum(cand[2] + d2, 0)
            elif d2:
                continue
            cand, ratio, edge = _trim_b0(params, cand, True)
            if best is None:
                best = [cand, ratio, edge]
            else:
                better = ratio < best[1]
                for j in range(len(cand)):
                    best[0][j] = np.where(better, cand[j], best[0][j])
                best[1] = np.where(better, ratio, best[1])
                best[2] = np.where(better, edge, best[2])
    # edge hits of the candidate SELECTED per interval (not of the last one tried)
    REFIT_STATS["trim_edge_hits"] = int(best[2].sum())
    return best[0]


def refit_tables(params: InvSqrtParams) -> list[np.ndarray]:
    """Fit and trim the quantised coefficient tables from scratch (float64 Remez fit)."""

    tables = _fit_tables(params)
    if params.joint > 0 and params.degree >= 1:   # degree 0 has no b_1 to round jointly
        return _joint_round(params, tables)
    return _trim_b0(params, tables)


# ----------------------------------------------------------------------------------------
# Frozen coefficient tables.  The fitter above uses float64 libm / LAPACK, whose last bits
# differ between platforms; a one-ulp difference in a rounded coefficient changes the circuit.
# The tables of the shipped parameters are therefore committed (our own fitter's output, not
# dataset content) and the build uses them verbatim, with integer arithmetic from there on.

DATA_DIR = Path(__file__).resolve().parent / "data"


def params_key(params: InvSqrtParams) -> dict:
    key = {"k": params.k, "degree": params.degree, "f": list(params.f),
           "drop": list(params.drop), "phase_bits": params.phase_bits,
           "offsets": params.offsets,
           # the row scheme changes the model (variable, rounding), so it is part of the key
           "rows": "balanced-round",
           # objective of the b_0 trim / joint rounding: the exact phase error ratio
           "trim": "phase-exact"}
    if params.joint:
        key["joint"] = params.joint
    return key


def freeze_env() -> dict:
    """Environment in which the float64 fit is bit-reproducible with the frozen file: the
    last bit of a fitted coefficient depends on libm / LAPACK, i.e. on numpy build, python and
    libc (the frozen file is only compared bit-for-bit where this dict is equal)."""

    return {"python": platform.python_version(), "numpy": np.__version__,
            "host": f"{platform.system()}-{platform.machine()}-"
                    + "".join(platform.libc_ver()).replace(" ", "")}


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
           "frozen_env": freeze_env(),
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
    stats["min_total"] = [collect.get(("min", j), 0) for j in range(d)]
    # the circuit treats every level register as unsigned and the window as win+2 bits
    for j in range(d + 1):
        assert int(R[j].min()) >= 0, f"level {j} register goes negative"
    for j in range(d):
        assert stats["min_total"][j] > -(1 << win[j]), f"level {j} sum leaves the window"
    return Design(params, tables, widths, win, float(ratio.max()),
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

    # Level registers.  A level whose signed row sum has |total| < 2**win is added into a
    # two's-complement window of win + 2 qubits (low win bits, bit win and the sign bit);
    # the bits above the window form H and receive the borrow / carry once (see settle).
    lr, tg, carry = [], [], []
    for j in range(d + 1):
        n = widths[j]
        if j < d and win[j] + 2 < n:
            c = win[j]
            low_q = b.alloc_qubits(c)
            cy = b.alloc_qubits(2)  # bit win and the sign of the two's complement window
            high_q = b.alloc_qubits(n - c)
            lr.append(list(low_q) + list(high_q))
            tg.append(list(low_q) + list(cy))
            carry.append((list(cy), list(high_q)))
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

    plan = [(j, i) for j in range(d - 1, -1, -1) for i in range(params.drop[j], w)]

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

    row = row_balanced

    def settle(j, inverse):
        """Fold the window's top two bits into H.  The window is the two's complement of
        win + 2 bits holding A = low + total in (-2**win, 2**(win+1)); H += (bit win & ~sign)
        - sign (A < 0 borrows from H, A >= 2**win carries into it).  The two top qubits stay
        as junk until the undo."""
        if carry[j] is None:
            return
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

    last = None
    for item in plan:
        if last is not None and item[0] != last:
            settle(last, False)
        row(item, False)
        last = item[0]
    if last is not None:
        settle(last, False)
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

    last = None
    for item in reversed(plan):
        if item[0] != last:
            settle(item[0], True)  # undo this level's carry increment before its rows
        row(item, True)
        last = item[0]
    b.del_lookup(table=table_words, address=addr, target=target)
    for j in range(d + 1):
        if carry[j] is not None:
            b.free(km.array(carry[j][0]))
        b.free(km.array(lr[j]))
    b.x(low)
    for j in reversed(range(len(PAIR_STAGES))):
        normalise_stage(j, True)
    b.free(flags)
    return b.finish_circuit()


_BIT_NAME = re.compile(r"b(\d+)\Z")
_QUBIT_NAME = re.compile(r"q(\d+)\Z")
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
                    if not _QUBIT_NAME.match(words[i]):
                        raise bad(line, "qubit operand expected")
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
