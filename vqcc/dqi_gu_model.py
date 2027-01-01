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
    # gu2 (tests/test_dqi_gu2.py, kickmix): controlled / plain increment of the 4-bit delta
    "cinc4": (5, 3), "inc4": (2, 3),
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
    bm_rev_carry: bool = False       # DQI-4 (with the trick): off here, the gu1 figures predate it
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


def bm_rev_trick_pays(r: int, o: SlotFreeOptions) -> bool:
    """The rule of ``_Builder.sf_rev_trick_pays``: round r uses the trick when its discrepancy
    convolution costs more than inverse + multiply."""

    return mul(dwin(r, T_ERR, o) + 1) > PRIM["inv"][0] + mul()


def bm_rev_carries(o: SlotFreeOptions) -> int:
    """DQI-4: number of 1/Lam_0 handles passed from reverse round r to r - 1.  Every round r > 0
    that uses the trick (and so holds 1/Lam_0 at its end) carries it; round 0 has no successor."""

    return sum(bm_rev_trick_pays(r, o) for r in range(1, NSYN))


def bm_rev_carry_saving() -> int:
    """The round receiving a carry replaces its masked inverse of Lam_0 (``minv``; its deletion is
    measurement-based, 0 Toffoli) by g = f ? h : 0, one AND per bit (``del_and``: 0 Toffoli)."""

    return PRIM["minv"][0] - W


def bm_rev_transient(trick: bool, carry: bool) -> int:
    if not trick:
        return BM_TRANSIENT
    return (DQI4 if carry else GU3)["bm_rev_transient"]


def bm_reverse(o: GuOptions) -> int:
    """Reverse round = forward - 1 (measured).  With the trick the discrepancy re-convolution
    (dwin+1 muls) is replaced by h = inv(Lam0) (66), Dl = A*h (42), MBU of A and Dl
    (bilinear / convolution fix-ups, Clifford).  Estimate: the swap of A/Dl order is free.
    ``bm_rev_carry`` (DQI-4): minus ``bm_rev_carry_saving`` per carried inverse."""

    t = 0
    for r in range(NSYN):
        c = bm_round(r, o.bm) - 1
        if o.bm_rev_trick and bm_rev_trick_pays(r, o.bm):
            c += PRIM["inv"][0] + mul() - mul(dwin(r, T_ERR, o.bm) + 1)
        t += c
    if o.bm_rev_trick and o.bm_rev_carry:
        t -= bm_rev_carries(o.bm) * bm_rev_carry_saving()
    return t


def normalize() -> int:
    """sigma = Lam / Lam0 in place: readable inverse of Lam0 into a temp (66), then per word
    tmp = g*x (42) and x erased by MBU (x == Lam0*tmp, bilinear fix-up): 35 words.  gu5 storage
    convention: word 0 KEEPS Lam_0 (the reverse needs it); sigma_0 = 1 is classical downstream.
    Gate-built in gu5: 1,536 each way (``GU5``)."""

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
        ("BM_rev (trick)", base, bm_rev_transient(o.bm_rev_trick, o.bm_rev_carry)),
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


R_TABLE = {0: 1.19126, 1: 1.19673, 2: 1.20139, 3: 1.205584, 4: 1.209464, 5: 1.21311, 6: 1.21664,
           7: 1.21985, 10: 1.2290}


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


# ================================================================ gu2 design
#
# Padded normal-orientation Euclid (``vqcc/dqi_gu_proto2.py``, ``docs/dqi-gu-design.md`` "gu2").
# Basis labels:  ``exact-measured``          the stage itself was built and counted with kickmix;
#                ``exact-from-primitives``   exact count of kickmix-measured primitives for a fully
#                                            specified gate sequence (not yet built as one circuit);
#                ``estimate``                some step is a design estimate (named in the note).

RING = 19                  # words per ring (per-shot occupancy max 19 on 2.4e6 shots)
LEN_AB = 19                # words of A, B

# gu3: gate-level builds (``vqcc/dqi_gu_gates.py``, ``scripts/dqi_gu_gates_check.py``, kickmix on
# MS-A2).  Every number below is MEASURED from a built circuit (Toffoli-like count, peak qubits
# beyond the named registers), driven from the classical prototypes shot by shot (registers ==
# prototype, ancillas |0>, no phase flip).
GU3 = dict(
    bm_rev_trick=96_568,      # 70 reverse sf_round(rev_trick=True) rounds, per-round sum == full build
    bm_rev_transient=55,      # A 12 + inverse 31 + Dl 12 (model said 56)
    eu_transient=44,          # every Euclid round, both directions (xinv select on masked rounds)
    eu_transient_readable=56,  # masked rounds with the readable select + masked-M word
    eu_rev_extra=41,          # reverse round - forward round (w erased by del_and: -1 vs +42)
    topmask_xinv=91,          # per masked round & direction: 2nd xor-inverse 66 + 2 x 12 + 1
    topmask_readable=25,      # 2 x 12 (masked M) + 1 (retain bit)
    pad_map=420,              # one controlled unit-Toeplitz map, 36 words (any H_i)
    pad_transient=12,
    toeplitz_transient=13,    # streamed middle-product scratch + multiply ancilla (P(n), R(n))
    P19=83 * 42, R19=64 * 42,
)

# gu4: gate-level builds of the Psi scan and the evaluator (``vqcc/dqi_gu_gates.py`` sections 4-5,
# ``scripts/dqi_gu_scan_check.py``, kickmix on MS-A2).  MEASURED, checked shot by shot against the
# prototype: full 4,095-position scan (registers restored, ancillas |0>, phase == verifier phase of
# the true errors under random per-shot masks); evaluator forward/reverse vs polymul.
GU4 = dict(
    scan_per_pos=23,          # zero test 11 + flag AND Omega^(beta) 12; phase is a CZ network
    scan=92_575,              # 4,025 bodies (j >= 70) x 23: the built full scan's count
    scan_transient=23,        # zero-test tree 11 + Xf 12; sums in place (sig_0, S_0, B_0): no
                              # fresh accumulator (gu1 assumed 36)
    evaluator=15_246,         # 2 R(35) + 69 = 363 muls, in place, forward == reverse
    evaluator_cross=2_898,    # the 69-point cross block alone (rank-69 middle product)
    evaluator_transient=13,
)

# gu5: storage convention + the remaining builds (``vqcc/dqi_gu_gates.py`` section 6,
# ``scripts/dqi_gu5_check.py``, kickmix on MS-A2).  MEASURED, shot by shot vs the prototypes:
# sigma register word 0 holds Lam_0 from BM to BM reverse, sigma^_0 = 1 is classical (zero T,
# zero Q: review P2-1); the pad is controlled by the PHYSICAL D register (Dreg bits 2..5, NOT bit
# 6: review P2-2).
GU5 = dict(
    normalize=1_536,          # readable inverse 66 + 35 muls, MBU in place; forward == reverse
    normalize_transient=43,   # inverse handle + scratch word + multiply ancilla (model said 44)
    pad=2_100,                # the whole pad (5 maps) on Dreg, forward == reverse
    pad_transient=12,
    finalize=7_038,           # vg MBU + lam*vf (19) + xinv 66 + P(19) 83 + R(19) 64 muls
    finalize_rev=7_752,       # + vg recompute (17 muls)
    finalize_transient=19,    # the xor-inverse (Toeplitz scratch + ancilla: 13)
    euclid_seed=0,            # sqrt CNOT networks + X gates (f_0 = 1, vg_0 = 1)
)


# DQI-4 (PR #83): the 70-round BM reverse built with ``carry_inverse=True`` (kickmix, MS-A2):
# 96,568 - 68 carries x 57; the carried handle and g add one qubit to the transient.
DQI4 = dict(bm_rev=92_692, bm_rev_transient=56)


def P_lower(n: int) -> int:
    """Muls of an out-of-place lower-Toeplitz product mod z^n (streamed middle products)."""

    if n <= 1:
        return n
    a, b = (n + 1) // 2, n // 2
    return P_lower(a) + P_lower(b) + n - 1


@dataclasses.dataclass(frozen=True)
class Gu2Options:
    bm: SlotFreeOptions = SlotFreeOptions()
    bm_rev_trick: bool = True
    bm_rev_carry: bool = True        # DQI-4, the current circuit; False = gu2..gu6 (T 472,048)
    rounds: int = 35
    mslack: int = 0                  # mul windows (f, vf) over the generic extents
    ring: int = RING
    depth: int = 1                   # push stack (depth 1: 21 overflows / 2.4e6)
    dbits: int = 4                   # signed delta (|delta| <= 3 seen on 2.4e6)
    select: str = "readable"         # "readable": inv 66 + 2 word cswaps (90); "masked": 2 x minv (138)
    topmask: str = "xinv"            # gu3: even rounds 2..32 mask both top reads (19-word rings are
                                     # one slot short there); "xinv" | "readable" | "off" (= gu2)
    rev_extra: int = GU3["eu_rev_extra"]   # gu2 assumed 42
    erase_lambda: bool = True        # erase lam = 1/c after the finalize (xor inverse 66) to free a word
    scan_per_pos: int = GU4["scan_per_pos"]   # gu4 measured
    scan_positions: int = NPOS - SKIP
    scan_transient: int = GU4["scan_transient"]        # gu4 measured (gu1/gu2/gu3 assumed 2W+zt+1 = 36)
    evaluator_transient: int = GU4["evaluator_transient"]  # gu4 measured (== streamed scratch word + mul ancilla)
    normalize_transient: int = GU5["normalize_transient"]  # gu5 measured (model 44)
    finalize_transient: int = GU5["finalize_transient"]    # gu5 measured (model max(13, 20) = 20)


def pad_cost() -> int:
    """sigma^ = sigma * h_j: 5 controlled in-place unit lower-Toeplitz maps by classical H_i, each
    word sigma_t (t = 1..35) gets ctrl * l_t (l_t linear, formed in a scratch word by CNOTs): 12
    Toffoli per word.  The controls are free: j = 17 - nu//2 = (Dreg >> 2) XOR 16 on the physical
    BM register (Dreg = D + 64 mod 128), i.e. Dreg bits 2..5 and NOT bit 6 (gu5, review P2-2);
    the H_t * sigma^_0 term is CNOTs from the control (sigma^_0 = 1 classical, review P2-1)."""

    return 5 * T_ERR * W


def select_cost(o: Gu2Options) -> int:
    if o.select == "readable":
        return PRIM["inv"][0] + 2 * cs()           # 90
    return 2 * PRIM["minv"][0]                     # 138


def euclid2_fixed(o: Gu2Options) -> int:
    """alpha = g0*vg0 (mul); zero test of alpha (11) and w = nz & ~s (1 AND; tree MBU-deleted);
    M = w ? 1/alpha : alpha (select); delta: controlled negate (CNOTs + cinc) and +1 (inc);
    push (cswap per stack entry); w erased against (vf0 != 0) (zero test 11); alpha erased by MBU
    (alpha == f0*vf0, bilinear) or pushed; g0 erased by MBU (g0 == M*f0)."""

    b = o.dbits
    cinc = PRIM["cinc%d" % b][0] if "cinc%d" % b in PRIM else b + 1
    inc = PRIM["inc%d" % b][0] if "inc%d" % b in PRIM else b - 1
    return (mul() + PRIM["zt"][0] + 1 + select_cost(o) + cinc + inc + cs(o.depth) + PRIM["zt"][0])


def euclid2_windows(r: int, mslack: int) -> tuple[int, int]:
    fw = min(17, 17 - (r + 1) // 2 + mslack)        # g ^= M f over e = 1..fw (e = 0 by MBU)
    vfw = min(LEN_AB - 1, r // 2 + mslack)          # vg ^= M vf over e = 0..vfw
    return fw, vfw


def topmask_round(r: int, mslack: int = 0) -> bool:
    """Even rounds 2..32: gu5 (review P3-2) delegates to ``vqcc.dqi_gu_proto2.topmask_round`` so
    the model, the prototype and the gate build share ONE rule (lazy import: proto2 pulls numpy
    and the BM batch model)."""

    from vqcc.dqi_gu_proto2 import topmask_round as _rule
    return _rule(r, mslack)


def euclid2_round(r: int, o: Gu2Options, reverse: bool = False) -> int:
    """Measured (gu3): forward rounds equal this formula exactly; reverse = forward + 41."""

    fw, vfw = euclid2_windows(r, o.mslack)
    t = euclid2_fixed(o) + cs(o.ring) + mul(fw + vfw + 1)
    if o.topmask != "off" and topmask_round(r, o.mslack):
        t += GU3["topmask_" + o.topmask]
    return t + (o.rev_extra if reverse else 0)      # reverse: g0 = M*f0 recomputed, w via del_and


def euclid2_rounds(o: Gu2Options, reverse: bool = False) -> int:
    return sum(euclid2_round(r, o, reverse) for r in range(o.rounds))


def finalize2(o: Gu2Options, reverse: bool = False) -> int:
    """vg_i = lam*E_i (i = 1..17) erased by MBU (Clifford fix-up vs sigma^; reverse: 17 muls);
    B = lam*vf (19 muls, MBU erase of vf vs c); lam erased (xor inverse 66, optional);
    A = B*O mod z^19 (P(19) streamed) then solved in place by E (R(19), unit since E0 = 1)."""

    t = mul(LEN_AB) + mul(P_lower(LEN_AB)) + mul(triangular_muls(LEN_AB))
    if o.erase_lambda:
        t += PRIM["inv"][0]
    if reverse:
        t += mul(HALF - 1)
    return t


def stages2(o: Gu2Options = Gu2Options()) -> list[dict]:
    g1 = GuOptions(bm=o.bm, bm_rev_trick=o.bm_rev_trick, bm_rev_carry=o.bm_rev_carry)
    rows = [
        ("BM", bm_forward(g1), "exact-measured", "round-4 sf_round x70, unchanged"),
        ("normalize", normalize(), "measured", "inv + 35 muls, MBU in place; word 0 keeps Lam_0 (gu5 gate build)"),
        ("pad", pad_cost(), "measured", "5 ctrl Toeplitz maps x 420 on Dreg bits 2..5, ~bit 6 (gu5 gate build)"),
        ("evaluator", evaluator(), "measured", "363 muls: 2 R(35) + 69 (streamed; gu4 gate build)"),
        ("euclid", euclid2_rounds(o), "measured" if o.topmask != "off" else "exact-from-primitives",
         "35 rounds, ring %d, select %s, topmask %s, mslack %d (gu3 gate build)" % (
             o.ring, o.select, o.topmask, o.mslack)),
        ("euclid_final", finalize2(o), "measured" if o.erase_lambda else "exact-from-primitives",
         "19 + P(19)=%d + R(19)=%d muls%s (gu5 gate build, whole finalize)" % (
             P_lower(LEN_AB), triangular_muls(LEN_AB), " + xinv 66 (erase lam)" if o.erase_lambda else "")),
        ("scan", o.scan_positions * o.scan_per_pos, "measured",
         "%d positions x %d (gu4 gate build, full 4,095-position scan)" % (o.scan_positions, o.scan_per_pos)),
        ("euclid_final_rev", finalize2(o, True), "measured" if o.erase_lambda else "exact-from-primitives",
         "mirror + 17 muls (vg recompute; gu5 gate build)"),
        ("euclid_rev", euclid2_rounds(o, True), "measured" if o.topmask != "off" else "exact-from-primitives",
         "+%d per round (g0 recompute; gu3 gate build)" % o.rev_extra),
        ("evaluator_rev", evaluator(), "measured", "in-place unit solve (gu4 gate build)"),
        ("pad_rev", pad_cost(), "measured", "inverse of the built map (same 420 x 5)"),
        ("normalize_rev", normalize(), "measured", "tmp = Lam_0 sigma_i, MBU vs 1/Lam_0 (gu5 gate build)"),
        ("BM_rev", bm_reverse(g1), "measured" if o.bm_rev_trick else "exact-measured",
         ("sf_round(rev_trick) x70, %s" % ("DQI-4 carried 1/Lam_0 (gate build)" if o.bm_rev_carry
                                           else "gu3 gate build == gu1 formula"))
         if o.bm_rev_trick else "round-4"),
    ]
    return [dict(stage=s, T=t, basis=b, note=n) for s, t, b, n in rows]


def timeline2(o: Gu2Options = Gu2Options()) -> list[dict]:
    """Peak qubits per phase (``scripts/dqi_gu_layout.py`` assigns every word and checks it)."""

    base = sum(base_registers(GuOptions(bm=o.bm)).values())
    ring_extra = max(0, 2 * o.ring - T_ERR) * W
    eu_regs = o.depth * W + o.dbits
    eu_trans = W + PRIM["inv"][1] + 1 + PRIM["mul"][1] if o.select == "readable" else \
        W + 1 + PRIM["minv"][1] + PRIM["mul"][1]
    if o.select == "readable" and o.topmask != "off":
        eu_trans = GU3["eu_transient_readable" if o.topmask == "readable" else "eu_transient"]
    # finalize/scan: B (19) + A (19) + c (1) [+ lam] in 2 rings; overflow words beyond the rings
    held = 2 * LEN_AB + 1 + (0 if o.erase_lambda else 1)
    ab_extra = max(0, held - 2 * o.ring) * W
    phases = [
        ("BM", base, BM_TRANSIENT),
        ("BM_rev (trick)", base, bm_rev_transient(o.bm_rev_trick, o.bm_rev_carry)),
        ("normalize", base, o.normalize_transient),
        ("pad", base, GU3["pad_transient"]),
        ("evaluator", base, o.evaluator_transient),      # == GU3 toeplitz_transient (13)
        ("euclid", base + ring_extra + eu_regs, eu_trans),
        ("euclid_final", base + ring_extra + eu_regs + ab_extra, o.finalize_transient),
        ("scan", base + ring_extra + eu_regs + ab_extra, o.scan_transient),
    ]
    return [dict(phase=p, live=l, transient=t, peak=l + t) for p, l, t in phases]


def summary2(o: Gu2Options = Gu2Options(), R: float = 1.2055843) -> dict:
    st = stages2(o)
    T = sum(s["T"] for s in st)
    Q = max(p["peak"] for p in timeline2(o))
    r = ratio(Q, T, R)
    return dict(Q=Q, T=T, R=R, ratio=r, geomean=geomean(r), stages=st, timeline=timeline2(o))
