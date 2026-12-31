"""gu6: the whole Gu-style decoder chained into ONE circuit (``DqiParams(decoder="gu")``; the
default ``DqiParams()`` / ``tasks/dqi/generate.py`` since gu7).  Every block is the gate build that
gu3..gu5 checked on its own (``vqcc.dqi_gu_gates``); this module only wires them on one register
map and asserts the register lifetimes at the block boundaries.  Every preset circuit (ROUND4,
ROUND5, ROUND6, CHIEN_SKIP) is untouched.

Order (forward, then the exact reverses):

  0. chien_skip fold of positions 0..69 (``vqcc.dqi_chien_skip.Emitter``, while S is the input);
  1. BM: round-4 slot-free ``sf_round`` x 70 (Lam, Bt, Dreg, push stack);
  2. normalize: words 1..35 Lam_i -> sigma_i = Lam_i / Lam_0; word 0 keeps Lam_0 (gu5 convention);
  3. pad: sigma^ = sigma * h_j, j from the physical Dreg (bits 2..5, NOT bit 6);
  4. evaluator: S := (sigma^ * S) mod z^70 in place (S_0..34 = Omega^, S_35..69 = 0 on a correct
     decode);
  5. seed: rings at round 0 (ring 1 = S_35..53, ring 2 = S_54..69 + X_0..2; f_0 = vg_0 = 1 by X);
  6. Euclid: 35 rounds (19-word rings, depth-1 stack, 4-bit delta, even-round top mask, xinv);
  7. finalize: B in ring 1, c in ring-2 slot 0, A in ring-2 slots 1..18 + Y_0;
  8. scan: 4,095 positions (bodies at 70..4094), phase (-1)^<e_j, M'_j>;
  9. the reverses: finalize, Euclid, seed (self-inverse), evaluator (unit solve), pad, normalize,
     BM reverse with the gu3 ``rev_trick``.

Register map (``scripts/dqi_gu_layout.py``): S (70 words, input), Lam/sigma (36), Bt (36), BM
stack (1), Dreg (7 bits) live from BM to BM reverse; X (3 words), Euclid stack (1), delta (4 bits)
live from the seed to the seed reverse; Y (1 word, A_18) from the finalize to the finalize
reverse only, so the Euclid rounds run on 1,775 live qubits + their 44 transient = 1,819.  Everything is allocated with ``alloc`` (the
verifier allows no register but S and E).

Lifetime assertions (always on, build time): at every block boundary the allocated qubit count
equals the live map exactly (every transient freed).  ``audit=True`` (tests, check script) also
installs a guard on the builder from the end of the pad to the start of the pad reverse that
raises if any gate touches a Dreg qubit, and from the end of the BM to the start of the BM reverse
for Bt and the BM stack (they are idle while the Gu blocks run).  The sqrt form of the sigma^
words (seed, finalize) is undone inside those blocks; ``scripts/dqi_gu6_check.py`` simulates the
build cut at every boundary and compares sigma^ / Lam_0 / Dreg / rings with the prototype.
"""

from __future__ import annotations

import itertools

import kickmix as km

D = 12
EU_ROUNDS = 35
N_X = 3          # ring-2 words beyond S_hi (2 * 19 - 35)
N_Y = 1          # A overflow word (2 * 19 + 1 - 2 * 19)


class _Guard:
    """Builder proxy that refuses any call whose arguments contain a frozen qubit."""

    _PASS = {"mark", "alloc_bits", "free", "num_allocated_qubits", "finish_circuit"}

    def __init__(self, b, frozen: dict):
        self._b = b
        self._frozen = frozen            # qubit -> label

    def __getattr__(self, name):
        attr = getattr(self._b, name)
        if name in self._PASS or not callable(attr):
            return attr

        def call(*args, **kw):
            for a in itertools.chain(args, kw.values()):
                self._check(name, a)
            return attr(*args, **kw)

        return call

    def _check(self, op, a, depth=0):
        """Raise if ``a`` is, or contains at any nesting depth, a frozen qubit (review P3-1: a
        list of words is checked word by word, not skipped)."""

        if isinstance(a, (int, bool, str, float, bytes)) or a is None:
            return
        try:
            hit = self._frozen.get(a)
        except TypeError:                # unhashable: a container, look inside
            hit = None
        if hit is not None:
            raise AssertionError(f"gu lifetime: {op} touches {hit} while it must be idle")
        try:
            items = list(a)
        except TypeError:
            return                       # a hashable non-iterable that is not frozen
        if len(items) == 1 and items[0] is a:
            return                       # a single qubit that iterates to itself
        assert depth < 16, f"gu lifetime guard: {op} argument nested too deeply"
        for q in items:
            self._check(op, q, depth + 1)


class GuChain:
    """Builds the chained decoder on a ``vqcc.dqi_circuit._Builder``."""

    def __init__(self, bl, audit: bool = False):
        from vqcc.dqi_slotfree_model import dgeom

        p = bl.p
        assert (p.m, p.n, p.degree) == (4095, 70, 12), "the gu decoder is the full instance only"
        self.bl, self.b0 = bl, bl.b
        self.audit = audit
        self.o = p.slotfree_options
        self.DBITS, self.DOFF, _ = dgeom(p.n, self.o)
        assert self.DOFF == 1 << (self.DBITS - 1)
        self.t, self.n = p.t, p.n
        self.W = self.t + 1
        self.regs: dict = {}
        self.base = bl.b.num_allocated_qubits
        self.frozen: dict = {}
        self.boundaries: list = []

    # -- lifetimes -------------------------------------------------------------------------------
    def live_qubits(self) -> int:
        return sum(len(w) for v in self.regs.values() for w in (v if isinstance(v, list) else [v]))

    def boundary(self, name: str) -> bool:
        """Assert the allocator holds exactly the live map (all transients freed), report the
        stage; True when ``stop_after`` cuts here."""

        got = self.b0.num_allocated_qubits - self.base
        want = self.live_qubits()
        assert got == want, f"gu boundary {name}: {got} qubits allocated, live map {want}"
        self.boundaries.append((name, got))
        return self.bl.stage(name)

    def _set_guard(self):
        bl = self.bl
        if not self.audit:
            return
        g = _Guard(self.b0, dict(self.frozen)) if self.frozen else self.b0
        bl.b = g
        bl.inv.b = g
        if bl.skip is not None:
            bl.skip.b = g

    def freeze(self, label: str, words):
        for w in (words if isinstance(words, list) else [words]):
            for q in w:
                self.frozen[q] = label
        self._set_guard()

    def thaw(self, label: str):
        self.frozen = {q: v for q, v in self.frozen.items() if v != label}
        self._set_guard()

    def free_zero_words(self, words):
        """HMR (outcome-independent on |0>, no fix-up) and free words that are exactly |0> on every
        correctly decoded shot."""

        b = self.bl.b
        for w in words:
            bits = b.alloc_bits(len(w))
            b.hmr(w, bits)
            b.free(bits)
            b.free(w)

    # -- the chain --------------------------------------------------------------------------------
    def build(self) -> km.Circuit:
        from vqcc.dqi_decoder_model import Field, Params
        from vqcc.dqi_gu_gates import (RING, SCAN_POSITIONS, SCAN_SKIP, EuclidGates, ScanGates,
                                       Toeplitz, euclid_seed, finalize_apply, normalize_apply,
                                       pad_apply)
        from vqcc.dqi_gu_proto import GF
        from vqcc.dqi_gu_proto2 import pad_polys

        bl = self.bl
        t, n, W = self.t, self.n, self.W
        S = bl.S
        assert bl.skip is not None and bl.skip.rows.k == SCAN_SKIP, "gu needs chien_skip = 70"
        H = [[int(x) for x in h] for h in pad_polys(GF(Field(Params())))]
        fin = lambda: bl.b.finish_circuit()  # noqa: E731

        # ---- 1. BM --------------------------------------------------------------------------
        b = bl.b
        with b.mark("alloc"):
            lam = [bl.alloc(D) for _ in range(W)]
            bt = [bl.alloc(D) for _ in range(W)]
            dreg = bl.alloc(self.DBITS)
            stack = [bl.alloc(D) for _ in range(self.o.depth)]
            b.x(lam[0][0])
            b.x(bt[1 % W][0])
            b.x(dreg[self.DBITS - 1])
        self.regs.update(lam=lam, bt=bt, dreg=dreg, bmstack=stack)
        if self.boundary("alloc"):
            return fin()
        for r in range(n):
            with bl.b.mark(f"bm_fwd_{r}"):
                bl.sf_round(r, lam, bt, dreg, stack, True)
                bt = [bt[(k - 1) % W] for k in range(W)]
        self.regs["bt"] = bt
        self.bt_end = bt
        if self.boundary("bm_forward"):
            return fin()
        self.freeze("Bt/BM stack", bt + stack)
        sig = lam

        # ---- 2. normalize, 3. pad ------------------------------------------------------------
        with bl.b.mark("normalize"):
            normalize_apply(bl, sig)
        if self.boundary("normalize"):
            return fin()
        with bl.b.mark("pad"):
            pad_apply(bl, sig, dreg, H)
        if self.boundary("pad"):
            return fin()
        self.freeze("Dreg", dreg)

        # ---- 4. evaluator ---------------------------------------------------------------------
        tz = Toeplitz(bl)
        with bl.b.mark("evaluator"):
            tz.lower_apply_unit(sig, S, n)
        if self.boundary("evaluator"):
            return fin()

        # ---- 5. seed, 6. Euclid ---------------------------------------------------------------
        with bl.b.mark("euclid_alloc"):
            X = [bl.alloc(D) for _ in range(N_X)]
            eustack = [bl.alloc(D)]
            delta = bl.alloc(4)
        self.regs.update(X=X, eustack=eustack, delta=delta)
        hi = list(S[t:n]) + X
        ring1, ring2 = hi[:RING], hi[RING:2 * RING]
        assert len(ring2) == RING
        self.ring1, self.ring2 = ring1, ring2
        with bl.b.mark("seed"):
            euclid_seed(bl, sig, ring1, ring2)
        if self.boundary("seed"):
            return fin()
        eg = EuclidGates(bl, ring1, ring2, eustack, delta)
        for r in range(EU_ROUNDS):
            with bl.b.mark(f"eu_fwd_{r}"):
                eg.forward(r)
        if self.boundary("euclid"):
            return fin()

        # ---- 7. finalize, 8. scan --------------------------------------------------------------
        with bl.b.mark("finalize"):
            Y = [bl.alloc(D) for _ in range(N_Y)]     # A_18 only: not live during Euclid (Q 1,819)
            self.regs["Y"] = Y
            m = finalize_apply(bl, sig, ring1, ring2, Y, rounds=EU_ROUNDS)
        self.A, self.B, self.c = m["A"], m["B"], m["c"]
        if self.boundary("finalize"):
            return fin()
        sg = ScanGates(bl, sig, list(S[:t]), m["A"], m["B"])
        with bl.b.mark("scan"):
            sg.square()
            sg.run(0, SCAN_POSITIONS, bl.skip.position_mask)
            sg.square(inverse=True)
        bl.skip.release()
        if self.boundary("scan"):
            return fin()

        # ---- 9. reverses --------------------------------------------------------------------
        with bl.b.mark("finalize_rev"):
            finalize_apply(bl, sig, ring1, ring2, Y, reverse=True, rounds=EU_ROUNDS)
            self.free_zero_words(self.regs.pop("Y"))
        if self.boundary("finalize_rev"):
            return fin()
        for r in reversed(range(EU_ROUNDS)):
            with bl.b.mark(f"eu_rev_{r}"):
                eg.reverse(r)
        if self.boundary("euclid_rev"):
            return fin()
        with bl.b.mark("seed_rev"):
            euclid_seed(bl, sig, ring1, ring2)
        if self.boundary("seed_rev"):
            return fin()
        with bl.b.mark("euclid_free"):
            for k in ("X", "eustack"):
                self.free_zero_words(self.regs.pop(k))
            self.free_zero_words([self.regs.pop("delta")])
        if self.boundary("euclid_free"):
            return fin()
        with bl.b.mark("evaluator_rev"):
            tz.lower_solve_unit(sig, S, n)
        if self.boundary("evaluator_rev"):
            return fin()
        self.thaw("Dreg")
        with bl.b.mark("pad_rev"):
            pad_apply(bl, sig, dreg, H, reverse=True)
        if self.boundary("pad_rev"):
            return fin()
        with bl.b.mark("normalize_rev"):
            normalize_apply(bl, sig, reverse=True)
        if self.boundary("normalize_rev"):
            return fin()
        self.thaw("Bt/BM stack")
        carry: list = []  # DQI-4: 1/Lam_0 handle passed from reverse round r to r - 1
        for r in reversed(range(n)):
            with bl.b.mark(f"bm_rev_{r}"):
                bt = [bt[(k + 1) % W] for k in range(W)]
                bl.sf_round(r, lam, bt, dreg, stack, False, rev_trick=True, carry=carry)
        bl.sf_carry_release(lam, carry)
        self.regs["bt"] = bt
        if self.boundary("bm_reverse"):
            return fin()
        with bl.b.mark("final"):
            bl.b.x(lam[0][0])
            bl.b.x(bt[1 % W][0])
            bl.b.x(dreg[self.DBITS - 1])
        self.boundary("final")
        return fin()


def build_gu(bl, audit: bool = False) -> km.Circuit:
    """Entry point from ``vqcc.dqi_circuit._Builder.build`` (``decoder="gu"``)."""

    ch = GuChain(bl, audit)
    bl.gu = ch
    return ch.build()
