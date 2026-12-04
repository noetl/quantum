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
    inverse: str = "auto"  # "auto" | "codex" (degree 12 only, 75 Toffoli) | "kickmix" (315)
    # "auto" (= mul42 for degree 12, else kickmix) | "mul42" (own 42-AND multiplier; other degrees
    # use the same engine with a schoolbook table, test-only) | "kickmix" (63 Toffoli)
    multiplier: str = "auto"
    # "auto" (= masked with the codex inverse) | "masked": tower inverse in place on u, its GF(8)
    # core masked by the zero flag | "mu": mu = flag AND u, then the inverse of mu (round 2)
    chien: str = "auto"
    # "auto" (= readable with the codex inverse) | "readable": 1/Lam_0 in place on Lam_0, which is
    # moved back to the polynomial basis while g lives (75 qubits) | "copy": out of place (87)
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
        """Every option as actually used (resolved "auto" values), for reports."""

        codex = self.inverse_impl == "codex"
        return {"m": self.m, "n": self.n, "degree": self.degree, "inverse": self.inverse_impl,
                "inverse_gf64": self.inverse_gf64_impl if codex else None,
                "inverse_streamed": self.inverse_streamed_impl if codex else None,
                "multiplier": self.mul_impl, "chien": self.chien_impl,
                "omega_inverse": ("copy_recompute" if codex and self.inverse_streamed_impl
                                  else self.omega_inverse_impl),
                "bm_bound": self.bm_bound_impl}

    @property
    def omega_inverse_impl(self) -> str:
        if self.omega_inverse == "auto":
            return "readable" if self.inverse_impl == "codex" else "copy"
        if self.omega_inverse not in ("readable", "copy"):
            raise ValueError(f"unknown omega_inverse {self.omega_inverse!r}")
        if self.omega_inverse == "readable" and self.inverse_impl != "codex":
            raise ValueError("omega_inverse='readable' needs the codex inverse")
        return self.omega_inverse


ROUND2 = dict(multiplier="kickmix", chien="mu", omega_inverse="copy", bm_bound="full",
              inverse_gf64="karatsuba")
"""``DqiParams(**ROUND2)`` reproduces the round-2 circuit (Q 2,730, T 916,412) exactly."""

ROUND3A = dict(bm_bound="full", inverse_gf64="karatsuba")
"""``DqiParams(**ROUND3A)`` reproduces round 3a (commit 6ecd505: Q 2,720, T 728,147) exactly
(``inverse_streamed`` resolves to off with the Karatsuba inverse)."""

ROUND3B_B2 = dict(inverse_streamed="off")
"""``DqiParams(**ROUND3B_B2)``: round 3b after B1+B2 (commit 8a8bd05: Q 2,711, T 637,094)."""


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
        if readable or mask is not None:
            raise ValueError("readable / mask need the codex inverse")
        y, scaffold = self.b.init_gf2_inverse_with_scaffold(x, field=self.field)
        return y, (y, scaffold)

    def delete(self, x, token):
        if self.impl == "codex":
            self._del(self.b, x, token, self.field)
        else:
            y, scaffold = token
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
        for j in range(p.m):
            with b.mark("chien"):
                self.chien_position(j, lam, om)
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

    # -- Chien position --------------------------------------------------------------------
    def chien_position(self, j: int, lam, om):
        """One position; Lam_i / Omega_k hold Lam_i x^i / Omega_k x^(k+1) with x = alpha^-j."""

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

        flag, tree = self.zero_test_compute(v)
        if p.chien_impl == "masked":
            # y = 1/u at a root (flag = 1), y = 0 elsewhere; u is idle while y lives
            y, tok = self.inv.init(u, mask=flag)
            b.gf2_phase_by_product(w, y, mask=self.E[j], field=self.field)
            self.inv.delete(u, tok)
        else:
            mu = self.alloc(d)
            for k in range(d):
                b.init_and(flag, u[k], mu[k])
            y, tok = self.inv.init(mu)
            b.gf2_phase_by_product(w, y, mask=self.E[j], field=self.field)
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
        order = p.order
        for i in range(1, W):
            self.const_mul(self.field.pow(2, order - i % order), lam[i])
        for k in range(t):
            self.const_mul(self.field.pow(2, order - (k + 1) % order), om[k])


def build_dqi_circuit(params: DqiParams | None = None, hook: Callable | None = None,
                      stop_after: str | None = None) -> km.Circuit:
    """Build the circuit; ``stop_after`` (a stage name) returns a partial circuit for accounting."""

    return _Builder(params or DqiParams(), hook, stop_after).build()


def canonical_fingerprint(circuit: km.Circuit) -> str:
    """Platform-independent fingerprint (shares the invsqrt SSA rewrite of classical bit ids)."""

    from vqcc.invsqrt_circuit import canonical_fingerprint as _fp

    return _fp(circuit)
