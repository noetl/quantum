"""Exact-where-possible Toffoli / qubit cost model of a Gu-style dqi decoder on our code.

Design: ``docs/dqi-gu-design.md`` (original; only prose/math of arXiv:2610.22367 SI I.1 used).
Functional prototype + failure rates: ``vqcc/dqi_gu_proto.py``, ``scripts/dqi_gu_rates.py``.

Every stage cost is a sum of *measured* primitive costs (``scripts/dqi_gu_probe.py`` on kickmix,
see ``PRIM``) times a count derived here.  Each stage carries a ``basis`` tag:

- ``measured``   the stage itself was built and counted (round-4 slot-free BM forward/reverse);
- ``exact``      exact count of measured primitives for a fully specified gate sequence;
- ``estimate``   the gate sequence is specified, but one step's count is a design estimate
                 (named in ``note``).

Qubits: a register-liveness timeline (``timeline``); peak Q is the max over phases of
(live registers + the phase's measured primitive transient).
"""

from __future__ import annotations

import dataclasses
import math

from vqcc.dqi_slotfree_model import SlotFreeOptions, dwin, swin, uwin

W = 12                 # bits per GF(2^12) word
NSYN = 70              # syndrome words
T_ERR = 35             # max errors
HALF = 18              # words of E, O
NPOS = 4095            # code length
SKIP = 70              # positions the chien-skip fold removes (mask-independent)

# measured on kickmix (scripts/dqi_gu_probe.py): (Toffoli-like, extra qubits)
PRIM = {
    "mul": (42, 1),
    "inv": (66, 31),            # readable streamed inverse, in place
    "minv": (69, 34),           # masked (controlled) streamed inverse
    "xinv": (66, 19),
    "zt": (11, 11),             # zero test of a word
    "cmp6": (5, 5), "cmp6c": (6, 6), "cinc6": (7, 5),
    "cmp7": (6, 6), "cmp7c": (7, 7), "cinc7": (8, 6),
    "cswap": (12, 0),           # controlled swap of a 12-bit word
}
BM_FWD_MEASURED = 146_372      # round-4 sf_round, 70 rounds, kickmix count (== formula below)
BM_REV_MEASURED = 146_302
BM_TRANSIENT = 47
BM_FIXED = 263                 # fixed part of a forward BM round (see bm_round)

CURRENT = dict(Q=1048, T=1_598_949, R=1.19673)
NUM = 24_439_466_758_900.453   # ratio = NUM / (R Q^2 T)
OTHER_RATIOS = (11.0899, 5.0008)
PAPER = {"BM": 141_071, "normalize": 1_583, "evaluator": 15_246, "euclid": 44_470,
         "scan": 92_552, "euclid_rev": 44_470, "evaluator_rev": 15_246, "normalize_rev": 1_583,
         "BM_rev": 86_176, "total": 442_397, "Q": 1_837}


def mul(n=1):
    return n * PRIM["mul"][0]


def cs(n=1):
    return n * PRIM["cswap"][0]


@dataclasses.dataclass(frozen=True)
class GuOptions:
    bm: SlotFreeOptions = SlotFreeOptions()
    bm_rev_trick: bool = True        # inverse(Lam0)+mul+MBU instead of re-convolving the discrepancy
    eu_rounds: int = 35              # termination is at round 2m+1 <= 35 (measured, 4e5 shots)
    eu_slack: int = 1                # static window slack (slack 0: 4.7e-4 window failures)
    eu_depth: int = 1                # push stack entries (depth 1: 1 overflow / 4e5; depth 2: 0)
    eu_dbits: int = 6                # signed delta (max |delta| 17 measured)
    eu_rev_extra: int = 42           # estimate: reverse round recomputes alpha (1 mul)
    ring_words: int = 20             # words per (remainder | cofactor) ring, measured max 20
    product_muls: int = 171          # truncated (mod z^18) product T*G: schoolbook; Karatsuba ~100
    scan_per_pos: int = 23           # zero test 11 + 12 CCZ (flag x bilinear trace form)
    scan_positions: int = NPOS - SKIP   # 4,025 (the paper's 71 skips need a fixed mask)


def triangular_muls(n: int) -> int:
    """R(n): muls of an in-place unit-triangular Toeplitz multiply/solve by recursive
    evaluation-interpolation: R(n) = R(ceil n/2) + R(floor n/2) + (n - 1), R(1) = 0."""

    if n <= 1:
        return 0
    a, b = (n + 1) // 2, n // 2
    return triangular_muls(a) + triangular_muls(b) + (n - 1)


# ---------------------------------------------------------------- stages

def bm_round(r: int, o: SlotFreeOptions) -> int:
    return mul(dwin(r, T_ERR, o) + 1) + BM_FIXED + cs(swin(r, T_ERR, o) + 1) + mul(uwin(r, T_ERR) + 1)


def bm_forward(o: GuOptions) -> int:
    t = sum(bm_round(r, o.bm) for r in range(NSYN))
    assert o.bm != SlotFreeOptions() or t == BM_FWD_MEASURED
    return t


def bm_reverse(o: GuOptions) -> int:
    """Reverse round = forward - 1 (measured).  With the trick the discrepancy re-convolution
    (dwin+1 muls) is replaced by h = inv(Lam0) (66), Dl = A*h (42), MBU of A and Dl
    (bilinear / convolution fix-ups, Clifford).  Estimate: the swap of A/Dl order is free."""

    t = 0
    for r in range(NSYN):
        c = bm_round(r, o.bm) - 1
        if o.bm_rev_trick:
            conv = mul(dwin(r, T_ERR, o.bm) + 1)
            c += min(conv, PRIM["inv"][0] + mul()) - conv
        t += c
    return t


def normalize() -> int:
    """sigma = Lam / Lam0 in place: readable inverse of Lam0 into a temp (66), then per word
    tmp = g*x (42) and x erased by MBU (x == Lam0*tmp, bilinear fix-up): 35 words."""

    return PRIM["inv"][0] + mul(T_ERR)


def evaluator() -> int:
    """In place over the 70 syndrome words: S <- (sigma * S) mod z^70 as two in-place triangular
    Toeplitz blocks (R(35) each) plus the 35x35 cross block done as 69 point products."""

    return mul(2 * triangular_muls(T_ERR) + (2 * T_ERR - 1))


def euclid_windows(r: int, slack: int) -> dict:
    return {"f": min(17, 17 - (r + 1) // 2 + slack), "vf": min(HALF + 1, r // 2 + slack),
            "rem": min(17, 17 - r // 2 + slack), "cof": min(HALF + 1, r // 2 + 1 + slack)}


def euclid_fixed(o: GuOptions) -> int:
    """alpha = g0*vg0 (1 mul; invariant f0*vg0 = 1); zero test of alpha (11) and w = nz & ~s
    (1 Toffoli; s is the sign bit of delta, free); M = w ? 1/alpha : alpha (masked inverse 69);
    after the update M back to alpha (masked inverse 69), pushed on retain rounds (cswap per
    stack entry) or erased by MBU (alpha == f0*vf0, bilinear); delta: controlled negate (cinc6)
    and +1 (cinc6, conservative); w erased against (vf0 != 0) (zero test 11)."""

    return (mul() + PRIM["zt"][0] + 1 + 2 * PRIM["minv"][0] + 2 * PRIM["cinc6"][0]
            + PRIM["zt"][0] + cs(o.eu_depth))


def euclid_round(r: int, o: GuOptions) -> int:
    w = euclid_windows(r, o.eu_slack)
    var = cs(w["rem"] + 1) + cs(w["cof"] + 1) + mul(w["f"]) + mul(w["vf"] + 1)
    return euclid_fixed(o) + var


def euclid_rounds(o: GuOptions, reverse=False) -> int:
    return sum(euclid_round(r, o) + (o.eu_rev_extra if reverse else 0) for r in range(o.eu_rounds))


def barrel(words: int) -> int:
    """Data-dependent cyclic rotation of a `words`-word ring by a 5-bit amount: 5 stages of
    (words - 1) controlled word swaps."""

    return 5 * cs(words - 1)


def euclid_prep() -> int:
    """m, parity from BM's length (small adder, 10 est.); E, O by CNOT from sigma (free); parity
    cswap into F/G (18 cswaps); static reversal (free) + rotation by 17-m (2 x barrel(18));
    normalise fh by 1/lead: inverse 66 + 17 muls (MBU trick)."""

    return 10 + cs(HALF) + 2 * barrel(HALF) + PRIM["inv"][0] + mul(HALF - 1)


def euclid_finalize(o: GuOptions) -> int:
    """(1) erase garbage vg == vg0 * fh (verified on 4e5 shots): rotate back (barrel(19)),
    lambda' = vg0 / lead (inv 66 + mul), parity cswap of sigma words (18) on and off, MBU of the
    other 18 words with Clifford fix-ups;  (2) rotate the tracked cofactor back (barrel(19));
    (3) other cofactor = (c - T*G) / F mod z^18: truncated product (product_muls) + in-place
    triangular solve by F (R(18)); F0 = 0 (odd nu, prob 1e-4) handled by a conditional
    z-shift (cswaps 19 + zero test);  (4) parity cswap of A/B (18);  (5) scale A, B by 1/c:
    inverse 66 + 37 muls (MBU trick)."""

    vg_erase = barrel(HALF + 1) + PRIM["inv"][0] + mul() + 2 * cs(HALF)
    tracked = barrel(HALF + 1)
    other = mul(o.product_muls) + mul(triangular_muls(HALF)) + cs(HALF + 1) + PRIM["zt"][0]
    place = cs(HALF)
    scale = PRIM["inv"][0] + mul(2 * HALF + 1)
    return vg_erase + tracked + other + place + scale


def scan(o: GuOptions) -> int:
    return o.scan_positions * o.scan_per_pos


def stages(o: GuOptions = GuOptions()) -> list[dict]:
    rows = [
        ("BM", bm_forward(o), "measured", "round-4 sf_round x70, unchanged"),
        ("normalize", normalize(), "exact", "inv + 35 muls (MBU in-place scaling)"),
        ("evaluator", evaluator(), "exact", "363 muls: 2 R(35) + 69"),
        ("euclid_prep", euclid_prep(), "estimate", "10-Toffoli m/parity adder est."),
        ("euclid", euclid_rounds(o), "exact", "35 rounds, static windows (slack %d)" % o.eu_slack),
        ("euclid_final", euclid_finalize(o), "estimate", "product %d muls (schoolbook)" % o.product_muls),
        ("scan", scan(o), "exact", "%d positions x %d" % (o.scan_positions, o.scan_per_pos)),
        ("euclid_final_rev", euclid_finalize(o), "estimate", "mirror of euclid_final"),
        ("euclid_rev", euclid_rounds(o, True), "estimate", "+%d per round (alpha recompute)" % o.eu_rev_extra),
        ("euclid_prep_rev", euclid_prep(), "estimate", "mirror"),
        ("evaluator_rev", evaluator(), "exact", "inverse circuit"),
        ("normalize_rev", normalize(), "exact", "inverse circuit"),
        ("BM_rev", bm_reverse(o), "exact" if o.bm_rev_trick else "measured",
         "measured rounds with discrepancy recompute -> inv+mul" if o.bm_rev_trick else "round-4"),
    ]
    return [dict(stage=s, T=t, basis=b, note=n) for s, t, b, n in rows]


# ---------------------------------------------------------------- qubits

def base_registers(o: GuOptions) -> dict:
    """Registers live through the whole decode (round-4 layout)."""

    return {"S": NSYN * W, "lam/sigma": (T_ERR + 1) * W, "Bt": (T_ERR + 1) * W,
            "bm_stack": o.bm.depth * W, "bm_D": o.bm.dbits or 7}


def timeline(o: GuOptions = GuOptions()) -> list[dict]:
    """Peak qubits per phase: base + phase registers + the largest simultaneous transient."""

    base = sum(base_registers(o).values())
    ring_extra = max(0, 2 * o.ring_words - T_ERR) * W     # rings live in S_hi (35 free words)
    eu_regs = o.eu_depth * W + o.eu_dbits + 5 + 1          # stack, delta, m, parity
    # Euclid round transient: M (12) + w (1) + masked inverse workspace (34) + mul ancilla (1)
    eu_trans = W + 1 + PRIM["minv"][1] + PRIM["mul"][1]
    phases = [
        ("BM", base, BM_TRANSIENT),
        ("BM_rev (trick)", base, 12 + PRIM["inv"][1] + 12 + 1 if o.bm_rev_trick else BM_TRANSIENT),
        ("normalize", base, W + PRIM["inv"][1] + PRIM["mul"][1]),
        ("evaluator", base, 1 + PRIM["mul"][1]),
        ("euclid_prep", base + ring_extra + eu_regs, W + PRIM["inv"][1] + PRIM["mul"][1]),
        ("euclid", base + ring_extra + eu_regs, eu_trans),
        ("euclid_final", base + ring_extra + eu_regs, W + PRIM["inv"][1] + PRIM["mul"][1]),
        ("scan", base + ring_extra + eu_regs, 2 * W + PRIM["zt"][1] + 1),
    ]
    return [dict(phase=p, live=l, transient=t, peak=l + t) for p, l, t in phases]


# ---------------------------------------------------------------- score

def rate_R(failures: int, shots: int = 102_400) -> float:
    """R = ln2 / -ln(1/2 + 2 sqrt(eps+)), eps+ = Clopper-Pearson upper bound at 1 - 2^-128."""

    from scipy.stats import beta

    alpha = 2.0 ** -128
    eps = 1.0 if failures >= shots else float(beta.isf(alpha, failures + 1, shots - failures))
    return math.log(2) / -math.log(0.5 + 2 * math.sqrt(eps))


R_TABLE = {0: 1.19126, 1: 1.19673, 2: 1.20139, 5: 1.21311, 7: 1.21985, 10: 1.2290}


def ratio(Q: int, T: float, R: float) -> float:
    return NUM / (R * Q * Q * T)


def geomean(r: float) -> float:
    return (OTHER_RATIOS[0] * r * OTHER_RATIOS[1]) ** (1 / 3)


def summary(o: GuOptions = GuOptions(), R: float = R_TABLE[1]) -> dict:
    st = stages(o)
    T = sum(s["T"] for s in st)
    Q = max(p["peak"] for p in timeline(o))
    r = ratio(Q, T, R)
    return dict(Q=Q, T=T, R=R, ratio=r, geomean=geomean(r), stages=st, timeline=timeline(o),
                breakeven_T_at_Q=NUM / (CURRENT["R"] * CURRENT["Q"] ** 2 * CURRENT["T"]))
