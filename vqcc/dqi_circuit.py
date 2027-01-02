"""Original dqi decoder circuit generator ("Bennett BM"), parametrised by (m, n, degree).

Design (see tasks/dqi/README.md and vqcc/dqi_decoder_model.py, which is its exact
classical register-level model):

A. forward unnormalised Berlekamp-Massey over S_0..S_{n-1}; every step keeps its
   discrepancy ("slot_r") and its swap flag ("f_r") as garbage;
B. Omega = Lam * S mod x^t, stored IN PLACE in S_0..S_{t-1} (no fresh register; S is restored
   by an exact reverse in D);
C. Chien search over all m positions, constant in-place multipliers, a zero test, one
   field inverse (masked by the zero-test flag), and ``gf2_phase_by_product(w, 1/u, mask=E_j)``
   (0 Toffoli);
D. undo the in-place Omega (S restored);
E. the exact reverse of A.

Every GF product is the own 42-AND multiplier ``vqcc.gf4096_mul.ixor_mul42`` (``multiplier=
"mul42"``, the default for degree 12) instead of kickmix's 63-Toffoli ``ixor_gf2_mul``.
``DqiParams(**ROUND2)`` rebuilds the previous (round 2) circuit exactly.

Physical validity: no syndrome-dependent qubit is ever measured in the Z basis.  The only
measurements are X-basis ``HMR`` / ``del_and`` / ``del_gf2_*`` measurement-based
uncomputations (including the ``del_and`` inside the 42-AND multiplier and the HMR deletion
of the BM ``c`` register) whose outcomes feed Clifford/phase fix-ups.  Classical control uses only
the E_j input bits (``mask=``) and those uncomputation outcomes.
"""

from __future__ import annotations

import dataclasses
from typing import Callable

import kickmix as km


@dataclasses.dataclass(frozen=True)
class DqiParams:
    m: int = 4095
    n: int = 70
    degree: int = 12
    # "auto" | "codex" (degree 12 only; 66 Toffoli with the default rank15 GF(64) products, 75
    # with inverse_gf64="karatsuba") | "kickmix" (315)
    inverse: str = "auto"
    # "auto" (= mul42 for degree 12, else kickmix) | "mul42" (own 42-AND multiplier; other degrees
    # use the same engine with a schoolbook table, test-only) | "kickmix" (63 Toffoli)
    multiplier: str = "auto"
    # "auto" (= masked with the codex inverse) | "masked": tower inverse in place on u, its GF(8)
    # core masked by the zero flag | "mu": mu = flag AND u, then the inverse of mu (round 2)
    chien: str = "auto"
    # "auto" (= readable with the codex inverse) | "readable": 1/Lam_0 in place on Lam_0, which is
    # moved back to the polynomial basis while g lives (rank15 66 qubits, karatsuba 75) | "copy":
    # out of place (78 / 87).  Ignored by the default streamed inverse, which copies 1/Lam_0 out
    # and recomputes it (reported as "copy_recompute": 30 + 1 transient qubits, 12-qubit copy)
    omega_inverse: str = "auto"
    # "auto" (= "half") | "half": BM update over i = 0..ceil(r/2) (promise-specific bound, proved
    # in vqcc.dqi_decoder_model.update_top and asserted there per step) | "full": 0..min(r+1, t)
    bm_bound: str = "auto"
    # GF(64) product inside the codex inverse: "auto" (= "rank15") | "rank15": 15 ANDs, 66-AND
    # inverse | "karatsuba": 18 ANDs, 75-AND inverse (round 2 / round 3a)
    inverse_gf64: str = "auto"
    # "auto" (= "on" with the rank15 codex inverse) | "on": streamed inverse (30 semantic qubits +
    # one rolling AND ancilla; Omega: 1/Lam_0 copied out and recomputed once to erase the copy) |
    # "off": every AND target retained until deletion (round 3b B2)
    inverse_streamed: str = "auto"
    # BM family: "auto" (= "slotfree", round 4) | "bennett": round-3 BM keeping every discrepancy
    # slot and swap flag as garbage | "slotfree": round-4 slot-free BM (signed counter D,
    # tie -> replace, a ``bm_depth``-entry push stack; vqcc/dqi_slotfree_model.py)
    bm: str = "auto"
    # slot-free options (approximations measured in scripts/dqi_slotfree_rates.py; None = exact):
    # stack depth (None = t - 1, the exact bound; dqi_slotfree_model.exact_depth), d-sum window
    # slack, swap window slack, D width.  The exact decoder is ``DqiParams(**SLOTFREE_EXACT)``.
    bm_depth: int | None = 1
    bm_dslack: int | None = 1
    bm_sslack: int | None = 0
    bm_dbits: int | None = 7  # D register width; None = exact (7 wraps only for <= 3 errors)
    # decoder family: "auto" (= "gu" on the full instance m 4095 / n 70 / degree 12 with every BM
    # and pmjb option at its default, chien_skip None or 70 and the arithmetic options "auto";
    # "pmjb" on the full instance when only pmjb / chien_skip / arithmetic options are set; else
    # "bm") | "pmjb": round 5 packed J-fraction with block-Moebius chunks
    # (vqcc/dqi_pmjb_model.py, vqcc/dqi_pmjb_circuit.py; full instance only) | "bm": the
    # Berlekamp-Massey family selected by ``bm`` (round 4 = ``DqiParams(**ROUND4)``) | "gu"
    # (gu6; the default since gu7): the Gu-style decoder (round-4 BM, normalize, pad, evaluator, Euclid,
    # finalize, Psi scan and the reverses chained in one circuit; vqcc/dqi_gu_circuit.py; full
    # instance only, chien_skip 70, BM options at their defaults)
    decoder: str = "auto"
    # block size of the pmjb J stage (pmjb only; n = 70: 2..7, 9, 11..13, 17..22, see
    # ``vqcc.dqi_pmjb_model.check_block_size``)
    pmjb_m: int = 5
    # pmjb op-program revision (pmjb only): 6 (round 6: peak-lowered; decoding equal to round 5
    # on every measured row, see tasks/dqi/README.md) | 5 (round 5, ``DqiParams(**ROUND5)``)
    pmjb_rev: int = 6
    # pmjb water level (rev 6 only): ops whose live qubits + transient exceed it use the
    # low-qubit controlled product / lean inverse (``vqcc.dqi_pmjb_model.lower_peaks``);
    # None = never.  1048 is the best Q^2 T of the round-6 sweep (Q 1,048)
    pmjb_qcap: int | None = 1048
    # omit the Chien body at positions 0..chien_skip-1 (<= n): their mask words are folded into
    # a phase on the syndrome and into the other masks by classical-bit CNOTs and Z gates only
    # (vqcc/dqi_chien_skip.py).  Saves one body (80 Toffoli) per position.  None (default) = auto
    # (``chien_skip_impl``): 70 on the gu and the pmjb rev-6 circuits, 0 elsewhere (small
    # instances, the BM decoders, ``ROUND5``); ``DqiParams(**ROUND6)`` = 0.  Compared with 0: same qubit values on
    # every input, same phase on every correctly decoded one, and on inputs the decoder already
    # gets wrong a different phase whose failure probability is not higher
    chien_skip: int | None = None

    def __post_init__(self):
        """Reject option combinations that would be silently ignored: a BM-only option (see
        ``BM_ONLY``) with ``decoder="pmjb"``, a non-default ``pmjb_m`` with a decoder that resolves
        to "bm" (the default 5 cannot be told apart from "not given"), slot-free-only options
        (``SLOTFREE_ONLY``) with ``bm="bennett"``, an unsupported ``pmjb_m``.  With ``decoder="auto"`` a BM-only option selects the BM family, and a pmjb-only option, a ``chien_skip`` other
        than None / 70 or a non-auto arithmetic option selects pmjb (else gu)."""

        if self.decoder not in ("auto", "bm", "pmjb", "gu"):
            raise ValueError(f"unknown decoder {self.decoder!r}")
        k = self.chien_skip
        if k is not None and (isinstance(k, bool) or not isinstance(k, int)
                              or not 0 <= k <= min(self.n, self.m)):
            raise ValueError(f"chien_skip must be an int in 0..min(n, m), got {k!r}")
        if self.decoder_impl == "gu":
            if (self.m, self.n, self.degree) != (4095, 70, 12):
                raise ValueError("decoder='gu' is built for the full instance only "
                                 "(m 4095, n 70, degree 12)")
            used = self.bm_options_set()
            if used:
                raise ValueError(f"decoder='gu' uses the round-4 slot-free BM as is; it does not "
                                 f"take the BM options {used}")
            if self.chien_skip not in (None, GU_CHIEN_SKIP):
                raise ValueError(f"decoder='gu' scans from position {GU_CHIEN_SKIP} "
                                 f"(chien_skip={GU_CHIEN_SKIP}), got {self.chien_skip!r}")
            if not self.gu_compatible():
                raise ValueError("decoder='gu' is built with the default arithmetic options "
                                 "(inverse / multiplier / chien / inverse_gf64 / inverse_streamed)")
        if self.decoder_impl == "pmjb":
            if (self.m, self.n, self.degree) != (4095, 70, 12):
                raise ValueError("decoder='pmjb' is built for the full instance only "
                                 "(m 4095, n 70, degree 12)")
            used = self.bm_options_set()
            if used:
                raise ValueError(f"decoder='pmjb' does not use the BM options {used}; pass "
                                 "decoder='bm' (or leave decoder='auto') to build the BM decoder")
            from vqcc.dqi_pmjb_model import check_block_size

            check_block_size(self.n, self.pmjb_m)
            if self.pmjb_rev not in (5, 6) or isinstance(self.pmjb_rev, bool):
                raise ValueError(f"pmjb_rev must be 5 or 6, got {self.pmjb_rev!r}")
            if self.pmjb_qcap is not None:
                if isinstance(self.pmjb_qcap, bool) or not isinstance(self.pmjb_qcap, int):
                    raise ValueError(f"pmjb_qcap must be an int or None, got {self.pmjb_qcap!r}")
                if self.pmjb_rev != 6:
                    raise ValueError("pmjb_qcap needs pmjb_rev=6")
        else:
            for k, v in PMJB_ONLY.items():
                if getattr(self, k) != v:
                    raise ValueError(f"{k}={getattr(self, k)!r} is a pmjb option, but the decoder "
                                     f"resolves to {self.decoder_impl!r}")
        if self.bm == "bennett":
            sf = [k for k in SLOTFREE_ONLY if getattr(self, k) != BM_ONLY[k]]
            if sf:
                raise ValueError(f"bm='bennett' does not use the slot-free options {sf}")

    def bm_options_set(self) -> list[str]:
        """The BM-only options (``BM_ONLY``) given a non-default value."""

        return [k for k, v in BM_ONLY.items() if getattr(self, k) != v]

    @property
    def decoder_impl(self) -> str:
        if self.decoder == "auto":
            full = (self.m, self.n, self.degree) == (4095, 70, 12)
            if not full or self.bm_options_set():
                return "bm"
            if self.pmjb_options_set() or not self.gu_compatible():
                return "pmjb"
            return "gu"
        return self.decoder

    def pmjb_options_set(self) -> list[str]:
        """The pmjb-only options (``PMJB_ONLY``) given a non-default value."""

        return [k for k, v in PMJB_ONLY.items() if getattr(self, k) != v]

    def gu_compatible(self) -> bool:
        """True when the options are ones ``decoder="gu"`` accepts: ``chien_skip`` None or 70 and
        the arithmetic options (inverse / multiplier / chien / inverse_gf64 / inverse_streamed)
        at "auto".  Under ``decoder="auto"`` anything else keeps the pmjb decoder."""

        return (self.chien_skip in (None, GU_CHIEN_SKIP)
                and (self.inverse, self.multiplier, self.chien, self.inverse_gf64,
                     self.inverse_streamed) == ("auto",) * 5)

    @property
    def chien_skip_impl(self) -> int:
        if self.chien_skip is None:
            if self.decoder_impl == "gu":
                return GU_CHIEN_SKIP
            return self.n if self.decoder_impl == "pmjb" and self.pmjb_rev == 6 else 0
        return self.chien_skip

    @property
    def bm_impl(self) -> str:
        if self.bm == "auto":
            return "slotfree"
        if self.bm not in ("bennett", "slotfree"):
            raise ValueError(f"unknown bm {self.bm!r}")
        return self.bm

    @property
    def slotfree_options(self):
        from vqcc.dqi_slotfree_model import SlotFreeOptions

        from vqcc.dqi_slotfree_model import exact_depth

        depth = exact_depth(self.t) if self.bm_depth is None else self.bm_depth
        if depth < 1:
            raise ValueError("bm_depth must be >= 1")
        return SlotFreeOptions(depth=depth, dslack=self.bm_dslack, sslack=self.bm_sslack,
                               dbits=self.bm_dbits)

    @property
    def t(self) -> int:
        return self.n // 2

    @property
    def lbits(self) -> int:
        return max(1, self.t.bit_length())

    @property
    def order(self) -> int:
        return (1 << self.degree) - 1

    @property
    def inverse_impl(self) -> str:
        if self.inverse == "auto":
            return "codex" if self.degree == 12 else "kickmix"
        return self.inverse

    @property
    def mul_impl(self) -> str:
        if self.multiplier == "auto":
            return "mul42" if self.degree == 12 else "kickmix"
        if self.multiplier not in ("mul42", "kickmix"):
            raise ValueError(f"unknown multiplier {self.multiplier!r}")
        return self.multiplier

    @property
    def chien_impl(self) -> str:
        if self.chien == "auto":
            return "masked" if self.inverse_impl == "codex" else "mu"
        if self.chien not in ("masked", "mu"):
            raise ValueError(f"unknown chien {self.chien!r}")
        if self.chien == "masked" and self.inverse_impl != "codex":
            raise ValueError("chien='masked' needs the codex inverse")
        return self.chien

    @property
    def bm_bound_impl(self) -> str:
        if self.bm_bound == "auto":
            return "half"
        if self.bm_bound not in ("half", "full"):
            raise ValueError(f"unknown bm_bound {self.bm_bound!r}")
        return self.bm_bound

    @property
    def inverse_gf64_impl(self) -> str:
        if self.inverse_gf64 == "auto":
            return "rank15"
        if self.inverse_gf64 not in ("rank15", "karatsuba"):
            raise ValueError(f"unknown inverse_gf64 {self.inverse_gf64!r}")
        return self.inverse_gf64

    @property
    def inverse_streamed_impl(self) -> bool:
        ok = self.inverse_impl == "codex" and self.inverse_gf64_impl == "rank15"
        if self.inverse_streamed == "auto":
            return ok
        if self.inverse_streamed not in ("on", "off"):
            raise ValueError(f"unknown inverse_streamed {self.inverse_streamed!r}")
        if self.inverse_streamed == "on" and not ok:
            raise ValueError("inverse_streamed='on' needs the codex inverse with inverse_gf64='rank15'")
        return self.inverse_streamed == "on"

    def variant(self) -> dict:
        """Every option as actually used (resolved "auto" values), for reports.  Only the
        decoder family that is built reports its own options: pmjb reports ``pmjb_m`` and no BM
        option (``BM_ONLY``); BM reports ``bm``, ``bm_bound``, ``omega_inverse`` and, for the
        slot-free BM, its depth / slack / D width."""

        codex = self.inverse_impl == "codex"
        out = {"m": self.m, "n": self.n, "degree": self.degree, "decoder": self.decoder_impl,
               "inverse": self.inverse_impl,
               "inverse_gf64": self.inverse_gf64_impl if codex else None,
               "inverse_streamed": self.inverse_streamed_impl if codex else None,
               "multiplier": self.mul_impl, "chien": self.chien_impl,
               "chien_skip": self.chien_skip_impl}
        if self.decoder_impl == "gu":
            o = self.slotfree_options
            out.update({"bm": "slotfree", "bm_depth": o.depth, "bm_dslack": self.bm_dslack,
                        "bm_sslack": self.bm_sslack, "bm_dbits": self.bm_dbits,
                        "bm_rev_trick": True, "euclid_ring": 19, "euclid_rounds": 35,
                        "euclid_depth": 1, "euclid_dbits": 4, "euclid_topmask": "xinv"})
            return out
        if self.decoder_impl == "pmjb":
            out["pmjb_m"] = self.pmjb_m
            out["pmjb_rev"] = self.pmjb_rev
            out["pmjb_qcap"] = self.pmjb_qcap
            return out
        out.update({"omega_inverse": ("copy_recompute" if codex and self.inverse_streamed_impl
                                      else self.omega_inverse_impl),
                    "bm_bound": self.bm_bound_impl, "bm": self.bm_impl})
        if self.bm_impl == "slotfree":
            out.update({"bm_depth": self.slotfree_options.depth, "bm_dslack": self.bm_dslack,
                        "bm_sslack": self.bm_sslack, "bm_dbits": self.bm_dbits})
        return out

    @property
    def omega_inverse_impl(self) -> str:
        if self.omega_inverse == "auto":
            return "readable" if self.inverse_impl == "codex" else "copy"
        if self.omega_inverse not in ("readable", "copy"):
            raise ValueError(f"unknown omega_inverse {self.omega_inverse!r}")
        if self.omega_inverse == "readable" and self.inverse_impl != "codex":
            raise ValueError("omega_inverse='readable' needs the codex inverse")
        return self.omega_inverse


BM_ONLY = dict(bm="auto", bm_bound="auto", omega_inverse="auto", bm_depth=1, bm_dslack=1,
               bm_sslack=0, bm_dbits=7)
"""The options only the BM family reads, with their defaults.  Any other value selects the BM
decoder under ``decoder="auto"`` and is rejected with ``decoder="pmjb"``."""
SLOTFREE_ONLY = ("bm_depth", "bm_dslack", "bm_sslack", "bm_dbits")
"""BM options only the slot-free BM reads; rejected with ``bm="bennett"``."""
GU_CHIEN_SKIP = 70  # the gu scan's first body (vqcc.dqi_gu_gates.SCAN_SKIP)
BM_FREE_PMJB_M = 5  # the pmjb_m default; any other value needs a decoder that resolves to pmjb
PMJB_ONLY = dict(pmjb_m=BM_FREE_PMJB_M, pmjb_rev=6, pmjb_qcap=1048)
"""The pmjb-only options with their defaults; any other value is rejected when the decoder
resolves to "bm" (a default cannot be told apart from "not given")."""


ROUND2 = dict(multiplier="kickmix", chien="mu", omega_inverse="copy", bm_bound="full",
              inverse_gf64="karatsuba", bm="bennett")
"""``DqiParams(**ROUND2)`` reproduces the round-2 circuit (Q 2,730, T 916,412) exactly."""

ROUND3A = dict(bm_bound="full", inverse_gf64="karatsuba", bm="bennett")
"""``DqiParams(**ROUND3A)`` reproduces round 3a (commit 6ecd505: Q 2,720, T 728,147) exactly
(``inverse_streamed`` resolves to off with the Karatsuba inverse)."""

ROUND3B_B2 = dict(inverse_streamed="off", bm="bennett")
"""``DqiParams(**ROUND3B_B2)``: round 3b after B1+B2 (commit 8a8bd05: Q 2,711, T 637,094)."""

ROUND3B = dict(bm="bennett")
"""``DqiParams(**ROUND3B)``: round 3b final (main 806d75f: Q 2,676, T 637,226, 4.4959x)."""

# round 4 default (slot-free BM, depth-1 push stack): Q 1,770, T 676,398
ROUND4 = dict(decoder="bm")
ROUND5 = dict(decoder="pmjb", pmjb_rev=5, pmjb_qcap=None)
"""``DqiParams(**ROUND5)``: round 5 pmjb (main 06b0f90: Q 1,084, T 1,631,621, sha bb243cfa...),
rebuilt byte-identically."""
ROUND6 = dict(decoder="pmjb", chien_skip=0)
"""``DqiParams(**ROUND6)``: round 6 (main c7660c9: Q 1,048, T 1,604,549, sha 371bc572...),
rebuilt byte-identically."""
CHIEN_SKIP = dict(decoder="pmjb", chien_skip=70)
"""``DqiParams(**CHIEN_SKIP)``: round 6 without the Chien body at positions 0..69 (Q 1,048,
T 1,598,949, sha 36ea019f...), what ``DqiParams()`` built before gu7 (main ``a5edbc7`` ..
``f186fd7``, Kaggle submissions 10-12)."""
GU = dict(decoder="gu")
"""``DqiParams(**GU)``: the chained Gu-style decoder (gu6 + DQI-4, Q 1,819, T 468,172, sha acadb164...),
what ``DqiParams()`` builds since gu7 (before DQI-4: T 472,048, sha 470d9519...)."""
SLOTFREE_EXACT = dict(bm="slotfree", bm_depth=None, bm_dslack=None, bm_sslack=None, bm_dbits=None)
"""``DqiParams(**SLOTFREE_EXACT)``: the slot-free BM with no approximation (stack depth t - 1 =
34, full windows, 8-bit D): exact for every promised input (Q 2,167, T 790,214 for n = 70;
official default-salt run 0 / 0 errors, 5.53x)."""


class _Inverse:
    """Small interface over the two inverse implementations (``init`` / ``delete``)."""

    def __init__(self, builder, field, impl: str, gf64: str = "rank15", streamed: bool = False):
        self.b = builder
        self.field = field
        self.impl = impl
        self.gf64 = gf64
        self.streamed = streamed
        if impl == "codex":
            from vqcc.gf4096_inverse import del_gf_inverse, init_gf_inverse
            self._init, self._del = init_gf_inverse, del_gf_inverse

    def init(self, x, in_place: bool = True, readable: bool = False, mask=None):
        """``y = 1/x``.  ``in_place`` (default) rewrites ``x`` (idle while the inverse lives);
        ``in_place=False`` leaves ``x`` readable (12 more qubits); ``readable=True`` (codex) is
        in place but moves ``x`` back to the polynomial basis while the inverse lives (read-only).
        ``mask`` (codex): ``y = 0`` where the mask qubit is 0."""

        if self.impl == "codex":
            h = self._init(self.b, x, self.field, in_place=in_place, readable=readable, mask=mask,
                           gf64=self.gf64, streamed=self.streamed)
            return h.y, h
        # kickmix inverse (small-field tests): always out of place, so ``readable`` holds; a mask
        # is emulated with a Toffoli copy (y = mask AND 1/x), test-only.
        y, scaffold = self.b.init_gf2_inverse_with_scaffold(x, field=self.field)
        if mask is None:
            return y, (y, scaffold, None, None)
        g = self.b.alloc_qubits(len(y))
        self.b.reset(g)
        for k in range(len(y)):
            self.b.ccx(mask, y[k], g[k])
        return g, (y, scaffold, g, mask)

    def delete(self, x, token):
        if self.impl == "codex":
            self._del(self.b, x, token, self.field)
        else:
            y, scaffold, g, mask = token
            if g is not None:
                for k in range(len(y)):
                    self.b.ccx(mask, y[k], g[k])
                bits = self.b.alloc_bits(len(g))
                self.b.hmr(g, bits)  # g is exactly |0>: outcome-independent, no fix-up
                self.b.free(bits)
                self.b.free(g)
            self.b.del_gf2_inverse_with_scaffold(x, target=y, scaffold=scaffold, field=self.field)
            self.b.free(y)
            self.b.free(scaffold)


class _Builder:
    def __init__(self, p: DqiParams, hook: Callable | None = None, stop_after: str | None = None):
        if p.m != p.order:
            # Chien scales Lambda_i / Omega_k by alpha^-1 per position; they return to their start
            # values (which the Omega deletion and reverse BM assume) only after a multiple of the
            # field order.  Undoing alpha^-m for other m is not implemented.
            raise ValueError(f"m={p.m} must equal 2^degree-1={p.order} (Chien must wrap exactly)")
        self.p = p
        self.stop_after = stop_after
        self.hook = hook
        self.b = km.CircuitBuilder()
        self.field = km.GF2Field(p.degree)
        if self.field.primitive_element != 2:
            raise ValueError("alpha = 2 must be primitive")
        self.inv = _Inverse(self.b, self.field, p.inverse_impl, p.inverse_gf64_impl,
                            p.inverse_streamed_impl)
        b, d, t = self.b, p.degree, p.t
        self.S = [b.create_quantum_register(d, name=f"S{i}") for i in range(p.n)]
        self.E = [b.create_classical_register(d, name=f"E{j}") for j in range(p.m)]
        self.peak = 0
        self.skip = None  # vqcc.dqi_chien_skip.Emitter when chien_skip > 0
        self.gu_audit = False  # decoder="gu": lifetime guard (vqcc.dqi_gu_circuit), tests only

    # -- helpers -----------------------------------------------------------------
    def alloc(self, count: int):
        a = self.b.alloc_qubits(count)
        self.b.reset(a)
        self.peak = max(self.peak, self.b.num_allocated_qubits)
        return a

    def stage(self, name: str) -> bool:
        """Report a stage boundary; True means ``stop_after`` asks to cut the build here."""

        if self.hook:
            self.hook(name, self)
        return self.stop_after == name

    def mul(self, x, y, target):
        """``target ^= x * y`` with the configured multiplier."""

        if self.p.mul_impl == "mul42":
            from vqcc.gf4096_mul import ixor_mul42

            ixor_mul42(self.b, x, y, target, field=self.field)
        else:
            self.b.ixor_gf2_mul(x, y, target=target, field=self.field)

    def mul_acc(self, pairs, target):
        for x, y in pairs:
            self.mul(x, y, target)

    def mbu_sum(self, target, pairs):
        """Uncompute ``target = sum x*y`` for free: HMR + one phase fix-up per product."""

        b = self.b
        bits = b.alloc_bits(self.p.degree)
        b.hmr(target, bits)
        for x, y in pairs:
            b.gf2_phase_by_product(x, y, mask=bits, field=self.field)
        b.free(bits)

    def const_mul(self, c: int, reg):
        if c != 1:
            self.b.gf2_imul(c, target=reg, field=self.field)

    # -- zero test -----------------------------------------------------------------
    def zero_test_compute(self, x):
        """Return (flag qubit, tree handle); ``x`` bits stay negated until ``zero_test_delete``."""

        b = self.b
        d = len(x)
        b.x(x)
        tree = self.alloc(d - 1)
        b.init_and(x[0], x[1], tree[0])
        for k in range(2, d):
            b.init_and(tree[k - 2], x[k], tree[k - 1])
        return tree[d - 2], tree

    def zero_test_delete(self, x, tree):
        b = self.b
        d = len(x)
        for k in range(d - 1, 1, -1):
            b.del_and(tree[k - 2], x[k], tree[k - 1])
        b.del_and(x[0], x[1], tree[0])
        b.free(tree)
        b.x(x)

    # -- Berlekamp-Massey step ---------------------------------------------------------
    def xor_flag(self, f, d, L, r: int):
        """f ^= (d != 0) and (2L <= r)."""

        b, p = self.b, self.p
        z, tree = self.zero_test_compute(d)
        b.x(z)
        if r == 0:
            b.cx(z, f)
        else:
            b.flip_if_less_than(L, r // 2 + 1, target=f, control=z)
        b.x(z)
        self.zero_test_delete(d, tree)

    def bm_core(self, r, lam, bt, slot, bq, f, Lreg, forward: bool):
        """Steps 3-5 of forward step r (and, being an involution per step, of its reverse).

        Forward order: swap, update, L; reverse order: L, update, swap.
        """

        from vqcc.dqi_decoder_model import update_top

        p, b = self.p, self.b
        t = p.t
        top = min(r + 1, t)  # swap range (support of the cyclic window); not shrunk
        up_top = update_top(r, t, p.bm_bound_impl)  # update range: ceil(r/2) with "half"

        def swap():
            if f is None:
                return
            for i in range(top + 1):
                b.cswap(f, lam[i], bt[i])
            b.cswap(f, bq, slot)

        def update():
            binv, tok = self.inv.init(bq)
            c = self.alloc(p.degree)
            if p.mul_impl == "mul42":
                self.mul(slot, binv, c)  # c was reset to |0> by alloc
                for i in range(up_top + 1):
                    self.mul(c, bt[i], lam[i])
                self.mbu_sum(c, [(slot, binv)])  # HMR + phase fix-up, 0 Toffoli
            else:
                b.init_gf2_mul(slot, binv, target=c, field=self.field)
                for i in range(up_top + 1):
                    b.ixor_gf2_mul(c, bt[i], target=lam[i], field=self.field)
                b.del_gf2_mul(slot, binv, target=c, field=self.field)
            b.free(c)
            self.inv.delete(bq, tok)

        def update_L():
            if f is None:
                return
            b.cx(f, Lreg)
            b.iadd((r + 2) % (1 << p.lbits), target=Lreg, control=f)

        for fn in ((swap, update, update_L) if forward else (update_L, update, swap)):
            fn()

    def build(self) -> km.Circuit:
        if self.p.chien_skip_impl:
            # first, while the S registers still hold the input syndrome
            from vqcc.dqi_chien_skip import Emitter
            from vqcc.dqi_decoder_model import Field, Params

            f = Field(Params(m=self.p.m, n=self.p.n, degree=self.p.degree))
            with self.b.mark("chien_skip"):
                self.skip = Emitter(self.b, f, self.p.chien_skip_impl, self.E, self.S)
        if self.p.decoder_impl == "gu":
            from vqcc.dqi_gu_circuit import build_gu

            return build_gu(self, audit=self.gu_audit)
        if self.p.decoder_impl == "pmjb":
            from vqcc.dqi_pmjb_circuit import build_pmjb

            return build_pmjb(self)
        if self.p.bm_impl == "slotfree":
            return self.build_slotfree()
        p, b = self.p, self.b
        t, n, d = p.t, p.n, p.degree
        W = t + 1
        S = self.S
        with b.mark("alloc"):
            lam = [self.alloc(d) for _ in range(W)]
            bt = [self.alloc(d) for _ in range(W)]
            bq = self.alloc(d)
            Lreg = self.alloc(p.lbits)
            slots = [self.alloc(d) for _ in range(n)]
            # f_{n-1} is provably 0 for <= t errors (see decoder model): no qubit, no swap, no L update
            flags = [self.alloc(1)[0] for _ in range(n - 1)] + [None]
            b.x(lam[0][0])
            b.x(bt[1 % W][0])
            b.x(bq[0])
        if self.stage("alloc"):
            return b.finish_circuit()

        # ---- A: forward BM -------------------------------------------------------
        for r in range(n):
            with b.mark(f"bm_fwd_{r}"):
                self.mul_acc([(lam[i], S[r - i]) for i in range(min(r, t) + 1)], slots[r])
                if flags[r] is not None:
                    self.xor_flag(flags[r], slots[r], Lreg, r)
                self.bm_core(r, lam, bt, slots[r], bq, flags[r], Lreg, True)
                bt = [bt[(k - 1) % W] for k in range(W)]
        if self.stage("bm_forward"):
            return b.finish_circuit()

        # ---- B: Omega in place in S_0..S_{t-1} -------------------------------------------
        with b.mark("omega"):
            self.omega_inplace(lam, forward=True)
        if self.stage("omega"):
            return b.finish_circuit()
        om = S[:t]

        # ---- C: Chien ---------------------------------------------------------------
        self.chien_scan(lam, om)
        if self.stage("chien"):
            return b.finish_circuit()

        # ---- D: undo the in-place Omega ---------------------------------------------------------
        with b.mark("omega_del"):
            self.omega_inplace(lam, forward=False)
        if self.stage("omega_del"):
            return b.finish_circuit()

        # ---- E: reverse BM ---------------------------------------------------------
        for r in reversed(range(n)):
            with b.mark(f"bm_rev_{r}"):
                bt = [bt[(k + 1) % W] for k in range(W)]
                self.bm_core(r, lam, bt, slots[r], bq, flags[r], Lreg, False)
                if flags[r] is not None:
                    self.xor_flag(flags[r], slots[r], Lreg, r)
                self.mbu_sum(slots[r], [(lam[i], S[r - i]) for i in range(min(r, t) + 1)])
        if self.stage("bm_reverse"):
            return b.finish_circuit()
        with b.mark("final"):
            b.x(lam[0][0])
            b.x(bt[1 % W][0])
            b.x(bq[0])
        if self.stage("final"):
            return b.finish_circuit()
        return b.finish_circuit()

    # -- slot-free BM (round 4) -------------------------------------------------------------
    def build_slotfree(self) -> km.Circuit:
        """Round 4: slot-free BM (A/E), then the unchanged B/C/D stages.  Live registers: S,
        Lam (t+1 words), Bt (t+1 words, cyclic), Dreg (bm_dbits bits, D + 2^(bits-1)), the push stack."""

        from vqcc.dqi_slotfree_model import dgeom

        DBITS, DOFF, _ = dgeom(self.p.n, self.p.slotfree_options)

        p, b = self.p, self.b
        t, n, d = p.t, p.n, p.degree
        W = t + 1
        with b.mark("alloc"):
            lam = [self.alloc(d) for _ in range(W)]
            bt = [self.alloc(d) for _ in range(W)]
            dreg = self.alloc(DBITS)
            stack = [self.alloc(d) for _ in range(p.slotfree_options.depth)]
            b.x(lam[0][0])
            b.x(bt[1 % W][0])
            b.x(dreg[DBITS - 1])  # Dreg = DOFF <=> D = 0
            assert DOFF == 1 << (DBITS - 1)
        if self.stage("alloc"):
            return b.finish_circuit()
        for r in range(n):
            with b.mark(f"bm_fwd_{r}"):
                self.sf_round(r, lam, bt, dreg, stack, True)
                bt = [bt[(k - 1) % W] for k in range(W)]
        if self.stage("bm_forward"):
            return b.finish_circuit()
        with b.mark("omega"):
            self.omega_inplace(lam, forward=True)
        if self.stage("omega"):
            return b.finish_circuit()
        om = self.S[:t]
        self.chien_scan(lam, om)
        if self.stage("chien"):
            return b.finish_circuit()
        with b.mark("omega_del"):
            self.omega_inplace(lam, forward=False)
        if self.stage("omega_del"):
            return b.finish_circuit()
        for r in reversed(range(n)):
            with b.mark(f"bm_rev_{r}"):
                bt = [bt[(k + 1) % W] for k in range(W)]
                self.sf_round(r, lam, bt, dreg, stack, False)
        if self.stage("bm_reverse"):
            return b.finish_circuit()
        with b.mark("final"):
            b.x(lam[0][0])
            b.x(bt[1 % W][0])
            b.x(dreg[DBITS - 1])
        self.stage("final")
        return b.finish_circuit()

    def sf_free_zero(self, q):
        """Free a qubit that was uncomputed to exactly |0> by a reversible circuit (comparator,
        Toffoli): an X-basis HMR first (outcome-independent on |0>, no fix-up), so every R in the
        circuit hits an HMR/R-cleaned qubit (op-stream provenance scan)."""

        bit = self.b.alloc_bits(1)
        self.b.hmr(km.array([q]), bit)
        self.b.free(bit)
        self.b.free(km.array([q]))

    def sf_flag(self, A, s, f, compute: bool):
        """``f (^)= (A != 0) and not s``: zero-test tree on A, one AND (``del_and`` to erase)."""

        b = self.b
        z, tree = self.zero_test_compute(A)  # z = (A == 0)
        b.x(s)
        if compute:
            b.x(z)
            b.init_and(z, s, f)
            b.x(z)
        else:
            b.x(z)
            b.del_and(z, s, f)
            b.x(z)
        b.x(s)
        self.zero_test_delete(A, tree)

    def sf_replace_flag(self, bt0, dreg, f):
        """``f ^= (Bt_0 != 0) and (D <= 0)``: erases f after the D update (forward) / recomputes it
        before undoing the D update (reverse).  See vqcc/dqi_slotfree_model.py for the proof."""

        from vqcc.dqi_slotfree_model import dgeom

        DOFF = dgeom(self.p.n, self.p.slotfree_options)[1]

        b = self.b
        z, tree = self.zero_test_compute(bt0)
        b.x(z)
        b.flip_if_less_than(dreg, DOFF + 1, target=f, control=z)
        b.x(z)
        self.zero_test_delete(bt0, tree)

    def sf_m(self, A, Y, f):
        """``if f: swap(A, Y)`` (12 CSWAPs): A's qubits then hold the update multiplier
        ``M = f ? 1/A : A`` (Y holds the other value).  Applied again it restores both; Y is the
        output of A's readable in-place inverse, so both are restored before that is deleted."""

        for k in range(self.p.degree):
            self.b.cswap(f, A[k], Y[k])

    def sf_push(self, s, A, stack, forward: bool):
        """Forward: if s, rotate the stack down by one and swap A into entry 0 (A becomes the old
        last entry: 0 unless the stack overflows).  Reverse: the exact inverse (pop)."""

        b = self.b
        K = len(stack)
        if forward:
            for k in range(K - 1, 0, -1):
                b.cswap(s, stack[k], stack[k - 1])
            b.cswap(s, A, stack[0])
        else:
            b.cswap(s, A, stack[0])
            for k in range(1, K):
                b.cswap(s, stack[k], stack[k - 1])

    def sf_dupdate(self, f, dreg, forward: bool):
        """Replace: Dreg := NOT Dreg (D := -D-1); otherwise Dreg += 1 (reverse: the inverse)."""

        b = self.b
        if forward:
            b.x(f)
            b.iadd(1, target=dreg, control=f)
            b.x(f)
            for q in dreg:
                b.cx(f, q)
        else:
            for q in dreg:
                b.cx(f, q)
            b.x(f)
            b.iadd((1 << len(dreg)) - 1, target=dreg, control=f)
            b.x(f)

    def sf_round(self, r, lam, bt, dreg, stack, forward: bool, rev_trick: bool = False,
                 carry: list | None = None):
        """One slot-free BM round (forward) or its exact inverse (reverse); ``bt`` is the window
        BEFORE the end-of-round shift.  Register-level model: vqcc.dqi_slotfree_model.

        ``rev_trick`` (reverse only, gu3; off by default so every existing circuit is unchanged):
        when the discrepancy re-convolution costs more than an inverse plus one multiply
        ((dwin+1) * mul > inv + mul, i.e. from round 2 on), the reverse round erases A = Delta *
        Lam_0 without recomputing Delta from the syndromes: h = 1/Lam_0 (readable, in place),
        Dl = A * h (= Delta, one multiply), A erased by MBU against Dl * Lam_0 (bilinear fix-up),
        Dl erased by MBU against its syndrome convolution (bilinear fix-ups), h deleted.  Needs
        Lam_0 != 0, which holds on every round (Lam_0 starts at 1 and a replace scales it by
        1/alpha, alpha != 0).

        ``carry`` (reverse + ``rev_trick`` only; DQI-4): a caller-owned list.  Lam_0 is unchanged
        between reverse round r and r-1 (only Bt rotates), so instead of deleting h = 1/Lam_0 at
        the end of round r the open ``(h, token)`` is left in ``carry``; round r-1 then builds
        g = f ? h : 0 with 12 ANDs (``del_and``-erased, 0 Toffoli) instead of a masked inverse.
        The caller must call :meth:`sf_carry_release` after the last round so no handle stays
        open."""

        from vqcc.dqi_slotfree_model import dgeom, dwin, swin, uwin

        p, b = self.p, self.b
        o = p.slotfree_options
        DOFF = dgeom(p.n, o)[1]
        t, d, S = p.t, p.degree, self.S
        dpairs = [(lam[i], S[r - i]) for i in range(dwin(r, t, o) + 1)]
        sw, up = swin(r, t, o), uwin(r, t)

        def swap(f):
            for i in range(sw + 1):
                b.cswap(f, lam[i], bt[i])

        def update(M):
            for i in range(up + 1):
                self.mul(M, bt[i], lam[i])

        def erase_by_product(reg, x, y):
            bits = b.alloc_bits(d)
            b.hmr(reg, bits)
            b.gf2_phase_by_product(x, y, mask=bits, field=self.field)
            b.free(bits)
            b.free(reg)

        if forward:
            dl = self.alloc(d)
            self.mul_acc(dpairs, dl)
            A = self.alloc(d)
            self.mul(dl, lam[0], A)  # A = alpha = Delta * Lam_0
            self.mbu_sum(dl, dpairs)
            b.free(dl)
            s = self.alloc(1)[0]
            b.flip_if_less_than(dreg, DOFF - 1, target=s)  # s = (D <= -2): push round
            f = self.alloc(1)[0]
            self.sf_flag(A, s, f, True)  # f = (A != 0) and not s: replace
            y, tok = self.inv.init(A, in_place=True, readable=True)
            self.sf_m(A, y, f)  # A's qubits: M = f ? 1/alpha : alpha
            swap(f)
            update(A)
            self.sf_m(A, y, f)
            self.inv.delete(A, tok)
            self.sf_push(s, A, stack, True)
            b.flip_if_less_than(dreg, DOFF - 1, target=s)
            self.sf_free_zero(s)
            g, tok = self.inv.init(lam[0], in_place=True, mask=f)  # f ? 1/Lam_0 : 0
            erase_by_product(A, bt[0], g)  # A == Bt_0 * g
            self.inv.delete(lam[0], tok)
            self.sf_dupdate(f, dreg, True)
            self.sf_replace_flag(bt[0], dreg, f)  # f is |0> again
            self.sf_free_zero(f)
            return

        f = self.alloc(1)[0]
        self.sf_replace_flag(bt[0], dreg, f)
        self.sf_dupdate(f, dreg, False)
        if carry:
            A = self.alloc(d)
            h, tok = carry.pop()  # 1/Lam_0 from the end of round r + 1 (Lam_0 untouched since)
            g = self.alloc(d)
            for k in range(d):
                b.init_and(f, h[k], g[k])  # g = f ? 1/Lam_0 : 0
            self.mul(bt[0], g, A)
            for k in reversed(range(d)):
                b.del_and(f, h[k], g[k])
            b.free(g)
        else:
            g, tok = self.inv.init(lam[0], in_place=True, mask=f)
            A = self.alloc(d)
            self.mul(bt[0], g, A)
        self.inv.delete(lam[0], tok)
        s = self.alloc(1)[0]
        b.flip_if_less_than(dreg, DOFF - 1, target=s)
        self.sf_push(s, A, stack, False)
        y, tok = self.inv.init(A, in_place=True, readable=True)
        self.sf_m(A, y, f)
        update(A)
        swap(f)
        self.sf_m(A, y, f)
        self.inv.delete(A, tok)
        self.sf_flag(A, s, f, False)  # del_and: f is HMR-cleaned
        b.free(km.array([f]))
        b.flip_if_less_than(dreg, DOFF - 1, target=s)
        self.sf_free_zero(s)
        dl = self.alloc(d)
        if rev_trick and self.sf_rev_trick_pays(len(dpairs)):
            h, tok = self.inv.init(lam[0], in_place=True, readable=True)
            self.mul(A, h, dl)  # Dl = A / Lam_0 = Delta
            bits = b.alloc_bits(d)
            b.hmr(A, bits)
            b.gf2_phase_by_product(dl, lam[0], mask=bits, field=self.field)  # A == Dl * Lam_0
            b.free(bits)
            b.free(A)
            self.mbu_sum(dl, dpairs)  # Dl == sum Lam_i S_(r-i); Lam_0 readable while h lives
            b.free(dl)
            if carry is not None and r > 0:
                carry.append((h, tok))  # consumed by round r - 1 (or sf_carry_release)
            else:
                self.inv.delete(lam[0], tok)
            return
        self.mul_acc(dpairs, dl)
        bits = b.alloc_bits(d)
        b.hmr(A, bits)
        b.gf2_phase_by_product(dl, lam[0], mask=bits, field=self.field)  # A == Delta * Lam_0
        b.free(bits)
        b.free(A)
        self.mbu_sum(dl, dpairs)
        b.free(dl)

    def sf_carry_release(self, lam, carry: list) -> None:
        """Delete any 1/Lam_0 handle still open in ``carry`` (see ``sf_round``)."""

        while carry:
            _, tok = carry.pop()
            self.inv.delete(lam[0], tok)

    def sf_rev_trick_pays(self, nconv: int) -> bool:
        """The gu3 reverse trick replaces ``nconv`` discrepancy multiplies by one inverse and one
        multiply; use it only where that is cheaper (42 * nconv > 66 + 42)."""

        from vqcc.dqi_gu_model import PRIM

        return nconv * PRIM["mul"][0] > PRIM["inv"][0] + PRIM["mul"][0]

    # -- in-place Omega ------------------------------------------------------------------
    def rescale(self, sk, c, cinv, tmp):
        """``sk := c * sk`` in place (c, cinv readable, c != 0): tmp = c sk; sk ^= cinv tmp (= 0);
        swap tmp into sk's qubits (the verifier needs the S{i} qubits themselves).  ``tmp`` is a
        caller-owned 12-qubit register that is |0> before and after; 2 x 42 Toffoli (mul42) or
        2 x 63 (kickmix multiplier)."""

        b = self.b
        if self.p.mul_impl == "mul42":
            self.mul(c, sk, tmp)  # tmp is |0>
            self.mul(cinv, tmp, sk)
        else:
            b.init_gf2_mul(c, sk, target=tmp, field=self.field)
            b.ixor_gf2_mul(cinv, tmp, target=sk, field=self.field)
        for q in range(self.p.degree):
            b.swap(sk[q], tmp[q])  # tmp is exactly |0> again; reused for the next k (no R)

    def omega_inplace(self, lam, forward: bool):
        """Forward: S_k := Omega_k = Lam_0 S_k + sum_{i>=1} Lam_i S_{k-i}, k descending (the lower
        S are still original).  Reverse: ascending, exact inverse.  g = 1/Lam_0 must be readable
        next to Lam_0 during the whole pass; three modes:

        * streamed inverse (B4, ``omega_inverse`` reported as ``copy_recompute``): the in-place
          streamed inverse is computed, CNOT-copied into a 12-qubit ``g`` and deleted at once;
          after the pass it is recomputed to erase the copy (``g`` back to exactly |0>).
        * ``omega_inverse="readable"`` (codex inverse): in-place inverse whose handle keeps both
          1/Lam_0 and Lam_0 readable for the whole pass; deleted at the end.
        * ``omega_inverse="copy"``: out-of-place inverse (Lam_0 stays untouched), held for the
          whole pass and deleted at the end.

        Invariant Lam_0 != 0 (needed for g and for ``tmp`` to end exactly |0>).  Proof: Lam_0 = 1
        and Bt_0 = 0 initially (Bt starts as x).  Bt := x*Bt keeps Bt_0 = 0 after every step, and a
        swap exchanges Lam and Bt only before the update, with the update then adding c*Bt, so
        (i) with no swap Lam_0 += c*Bt_0 = Lam_0 is unchanged, (ii) with a swap the new Lam is
        the old Bt (whose constant term is 0) plus (b_old/d)*(old Lam): Lam_0 = (b_old/d)*Lam_0_old
        != 0, since d != 0 (swap condition) and b_old is 1 or an earlier nonzero discrepancy.
        (Bt_0 = 0 at every update because Bt := x*Bt closes each step, also after a swap.  Bt is
        a cyclic window mod x^(t+1) - 1, so a wrap can put a nonzero value in Bt_0, but for <= t
        errors a wrap only happens after the locator has converged, when every later d is 0, so
        c = 0 and neither the update nor a swap reads the wrapped value; see the README.)
        With nu = 0 errors there is no swap and Lam_0 = 1.  This holds for the verifier's
        promised inputs (syndromes of <= t errors; the decoder is only claimed correct there).
        For an arbitrary non-codeword syndrome the BM analysis above does not apply and Lam_0 = 0
        could occur, leaving ``tmp`` dirty: outside the official distribution."""

        t, S = self.p.t, self.S
        copy = self.p.inverse_streamed_impl
        if copy:
            # B4: g = a 12-qubit copy of 1/Lam_0; the (streamed, in-place) inverse is deleted at
            # once, so it does not overlap tmp.  Recomputed once at the end to erase the copy.
            g = self.alloc(self.p.degree)
            y, tok = self.inv.init(lam[0], in_place=True)
            self.b.cx(y, g)
            self.inv.delete(lam[0], tok)
        elif self.p.omega_inverse_impl == "readable":
            g, tok = self.inv.init(lam[0], in_place=True, readable=True)
        else:
            g, tok = self.inv.init(lam[0], in_place=False)
        tmp = self.alloc(self.p.degree)
        if forward:
            for k in reversed(range(t)):
                self.rescale(S[k], lam[0], g, tmp)
                self.mul_acc([(lam[i], S[k - i]) for i in range(1, k + 1)], S[k])
        else:
            for k in range(t):
                self.mul_acc([(lam[i], S[k - i]) for i in range(1, k + 1)], S[k])
                self.rescale(S[k], g, lam[0], tmp)
        self.b.free(tmp)
        if copy:
            y, tok = self.inv.init(lam[0], in_place=True)
            self.b.cx(y, g)  # g is exactly |0> again
            self.inv.delete(lam[0], tok)
            # Hard reset of g before freeing it.  g is deterministically |0> here, so this X-basis
            # HMR is outcome-independent and needs no phase fix-up; it is not needed for
            # correctness (free(g) would do) but is kept so the circuit stays byte-identical.
            # (In the simulations a nonzero g would show up as phase errors.)
            bits = self.b.alloc_bits(self.p.degree)
            self.b.hmr(g, bits)
            self.b.free(bits)
            self.b.free(g)
        else:
            self.inv.delete(lam[0], tok)

    # -- Chien scan ------------------------------------------------------------------------
    def chien_scan(self, lam, om):
        for j in range(self.p.m):
            with self.b.mark("chien"):
                self.chien_position(j, lam, om)
        if self.skip is not None:
            self.skip.release()

    def chien_position(self, j: int, lam, om):
        """One position; Lam_i / Omega_k hold Lam_i x^i / Omega_k x^(k+1) with x = alpha^-j.
        A skipped position (j < chien_skip, its mask M'_j is 0) only advances them."""

        if j >= self.p.chien_skip_impl:
            self.chien_body(j, lam, om)
        self.chien_advance(lam, om)

    def chien_body(self, j: int, lam, om):
        """Phase (-1)^popcount(e_j & mask_j) at position j; leaves every qubit unchanged."""

        p, b = self.p, self.b
        t, d = p.t, p.degree
        W = t + 1
        # in-place sums: lam[1] <- u (odd terms), lam[0] <- v = even terms + u, om[0] <- w
        for i in range(3, W, 2):
            b.cx(lam[i], lam[1])
        for i in range(2, W, 2):
            b.cx(lam[i], lam[0])
        b.cx(lam[1], lam[0])
        for k in range(1, t):
            b.cx(om[k], om[0])
        v, u, w = lam[0], lam[1], om[0]
        mask = self.E[j] if self.skip is None else self.skip.position_mask(j)

        flag, tree = self.zero_test_compute(v)
        if p.chien_impl == "masked":
            # y = 1/u at a root (flag = 1), y = 0 elsewhere; u is idle while y lives
            y, tok = self.inv.init(u, mask=flag)
            b.gf2_phase_by_product(w, y, mask=mask, field=self.field)
            self.inv.delete(u, tok)
        else:
            mu = self.alloc(d)
            for k in range(d):
                b.init_and(flag, u[k], mu[k])
            y, tok = self.inv.init(mu)
            b.gf2_phase_by_product(w, y, mask=mask, field=self.field)
            self.inv.delete(mu, tok)
            for k in reversed(range(d)):
                b.del_and(flag, u[k], mu[k])
            b.free(mu)
        self.zero_test_delete(v, tree)

        for k in range(1, t):
            b.cx(om[k], om[0])
        b.cx(lam[1], lam[0])
        for i in range(2, W, 2):
            b.cx(lam[i], lam[0])
        for i in range(3, W, 2):
            b.cx(lam[i], lam[1])

    def chien_advance(self, lam, om):
        """x -> x alpha^-1: constant GF multiplications only (no Toffoli)."""

        p = self.p
        t, order = p.t, p.order
        W = t + 1
        for i in range(1, W):
            self.const_mul(self.field.pow(2, order - i % order), lam[i])
        for k in range(t):
            self.const_mul(self.field.pow(2, order - (k + 1) % order), om[k])


def build_dqi_circuit(params: DqiParams | None = None, hook: Callable | None = None,
                      stop_after: str | None = None, gu_audit: bool = False) -> km.Circuit:
    """Build the circuit; ``stop_after`` (a stage name) returns a partial circuit for accounting.
    ``gu_audit`` (``decoder="gu"`` only): build with the lifetime guard of vqcc/dqi_gu_circuit.py
    (same circuit, slower build)."""

    bl = _Builder(params or DqiParams(), hook, stop_after)
    bl.gu_audit = gu_audit
    return bl.build()


def canonical_fingerprint(circuit: km.Circuit) -> str:
    """Platform-independent fingerprint (shares the invsqrt SSA rewrite of classical bit ids)."""

    from vqcc.invsqrt_circuit import canonical_fingerprint as _fp

    return _fp(circuit)
