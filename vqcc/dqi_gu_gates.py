"""gu3: gate-level (kickmix) builds of the gu2 decoder pieces that were only counted before.

Original circuits; only the prose/math of Gu, Kemeny, Yelin, Lukin (arXiv:2610.22367, SI I.1)
informed the design (``docs/dqi-gu-design.md``).  Every builder here is driven from the classical
prototypes (``vqcc.dqi_slotfree_model`` for BM, ``vqcc.dqi_gu_proto2`` for Euclid / pad) and
checked shot by shot: registers equal the prototype's next (or previous) state, every ancilla is
|0>, and no shot carries a phase flip.

1. ``bm_reverse_circuit``: reverse slot-free BM rounds (round-4 ``sf_round``) with the reverse
   discrepancy trick (``rev_trick``): 1/Lam_0 (readable), Dl = A / Lam_0, MBU of A and of Dl.
2. ``euclid_round``: one gu2 Euclid round on the two 19-word rings, forward or reverse.
3. ``pad_map``: one controlled in-place unit lower-Toeplitz map sigma <- sigma * H (classical H).

Costs are measured with ``circuit.operation_statistics().num_toffoli_like``; the transient is
``circuit.num_qubits - (named register qubits)``.
"""

from __future__ import annotations

import dataclasses

import numpy as np

import kickmix as km

from vqcc.dqi_circuit import ROUND4, DqiParams, _Builder
from vqcc.dqi_gu_model import euclid2_windows
from vqcc.dqi_gu_proto2 import topmask_round
from vqcc.dqi_slotfree_model import dgeom

D = 12


def _bits(vals: np.ndarray, width: int = D) -> np.ndarray:
    """[shots] ints -> [width, shots] bool."""

    return ((np.asarray(vals, np.int64)[None, :] >> np.arange(width)[:, None]) & 1).astype(bool)


def _ints(b: np.ndarray) -> np.ndarray:
    return (b.astype(np.int64) * (1 << np.arange(b.shape[0], dtype=np.int64))[:, None]).sum(axis=0)


@dataclasses.dataclass
class Built:
    circuit: km.Circuit
    regs: dict            # logical name -> km register (input labels)
    out: dict             # logical name -> km register holding that value at the END
    named: int            # qubits in named registers
    toffoli: int = 0
    transient: int = 0    # peak qubits beyond the named registers


def _finish(bl: _Builder, regs: dict, out: dict) -> Built:
    c = bl.b.finish_circuit()
    named = sum(len(r) for r in regs.values())
    return Built(c, regs, out, named, int(c.operation_statistics().num_toffoli_like),
                 int(c.num_qubits) - named)


def simulate(bt: Built, inputs: dict, shots: int, seed: int = 1) -> tuple[dict, np.ndarray, np.ndarray]:
    """Write ``inputs`` (logical name -> [shots] ints, missing = 0), run, return (outputs by
    ``bt.out`` name, ancilla-dirty per shot, phase-flipped per shot)."""

    sim = km.Simulator(batch_size=shots, seed=seed)
    sim.use_same_registers_as(bt.circuit)
    for name, reg in bt.regs.items():
        v = inputs.get(name)
        if v is not None:
            sim.write_across_shots(reg, _bits(v, len(reg)))
    sim.do(bt.circuit)
    outs = {name: _ints(np.asarray(sim.read_across_shots(reg))) for name, reg in bt.out.items()}
    named = {q for r in bt.regs.values() for q in r}
    anc = km.array([km.q(k) for k in range(bt.circuit.num_qubits) if km.q(k) not in named])
    dirty = np.asarray(sim.read_across_shots(anc)).any(axis=0) if len(anc) else np.zeros(shots, bool)
    phase = np.asarray(sim.read_phase_flipped_across_shots(), dtype=bool)
    return outs, dirty, phase


# ================================================================ 1. BM reverse (trick)

def bm_reverse_circuit(r_hi: int, r_lo: int, rev_trick: bool = True,
                       p: DqiParams = DqiParams(**ROUND4), carry_inverse: bool = False) -> Built:
    """Reverse rounds r_hi, r_hi - 1, ..., r_lo of the round-4 slot-free BM.  Input: the state
    after forward round r_hi (labels as the model's ``State`` after that round); output: the
    state before forward round r_lo."""

    bl = _Builder(p)
    b = bl.b
    t, n = p.t, p.n
    W = t + 1
    DBITS = dgeom(n, p.slotfree_options)[0]
    regs = {f"S{i}": bl.S[i] for i in range(n)}
    lam = [b.create_quantum_register(D, name=f"lam{i}") for i in range(W)]
    bt = [b.create_quantum_register(D, name=f"bt{i}") for i in range(W)]
    dreg = b.create_quantum_register(DBITS, name="dreg")
    stack = [b.create_quantum_register(D, name=f"stack{k}") for k in range(p.slotfree_options.depth)]
    for i in range(W):
        regs[f"lam{i}"] = lam[i]
        regs[f"bt{i}"] = bt[i]
    regs["dreg"] = dreg
    for k, s in enumerate(stack):
        regs[f"stack{k}"] = s
    carry: list | None = [] if carry_inverse else None  # DQI-4: reuse 1/Lam_0 across rounds
    for r in range(r_hi, r_lo - 1, -1):
        bt = [bt[(k + 1) % W] for k in range(W)]
        bl.sf_round(r, lam, bt, dreg, stack, False, rev_trick=rev_trick, carry=carry)
    if carry is not None:
        bl.sf_carry_release(lam, carry)
    out = dict(regs)
    for i in range(W):
        out[f"bt{i}"] = bt[i]
    return _finish(bl, regs, out)


def bm_states(S_rows: np.ndarray, p: DqiParams = DqiParams(**ROUND4)):
    """Per shot: [state before round 0, after round 0, ..., after round n-1] (model ``State``
    copies), or None when the forward pass is dirty (the circuit cannot return those shots)."""

    import copy

    from vqcc.dqi_decoder_model import Field, Params
    from vqcc.dqi_slotfree_model import Dirty, forward_round, initial_state

    f = Field(Params(m=p.m, n=p.n, degree=p.degree))
    o = p.slotfree_options
    out = []
    for S in S_rows:
        S = [int(x) for x in S]
        st = initial_state(f.p, o)
        hist = [copy.deepcopy(st)]
        try:
            for r in range(f.p.n):
                forward_round(f, st, S, r, o)
                hist.append(copy.deepcopy(st))
        except Dirty:
            hist = None
        out.append(hist)
    return out


def bm_state_inputs(S_rows, states, idx: int) -> dict:
    """Logical register values (``bm_reverse_circuit`` names) of ``states[shot][idx]``."""

    vals: dict[str, list] = {}
    for s, (S, hist) in enumerate(zip(S_rows, states)):
        st = hist[idx]
        for i, x in enumerate(S):
            vals.setdefault(f"S{i}", []).append(int(x))
        for i, x in enumerate(st.lam):
            vals.setdefault(f"lam{i}", []).append(x)
        for i, x in enumerate(st.bt):
            vals.setdefault(f"bt{i}", []).append(x)
        vals.setdefault("dreg", []).append(st.dreg)
        for k, x in enumerate(st.stack):
            vals.setdefault(f"stack{k}", []).append(x)
    return {k: np.array(v, np.int64) for k, v in vals.items()}


def check_bm_reverse(S_rows, states, r_hi: int, r_lo: int, rev_trick: bool = True, seed: int = 1,
                     carry_inverse: bool = False) -> dict:
    """Run reverse rounds r_hi..r_lo from the model state after round r_hi; compare with the
    model state before round r_lo.  Shots must be clean (states not None)."""

    bt = bm_reverse_circuit(r_hi, r_lo, rev_trick, carry_inverse=carry_inverse)
    inp = bm_state_inputs(S_rows, states, r_hi + 1)
    exp = bm_state_inputs(S_rows, states, r_lo)
    N = len(S_rows)
    outs, dirty, phase = simulate(bt, inp, N, seed)
    wrong = np.zeros(N, bool)
    for k, v in exp.items():
        wrong |= outs[k] != v
    return dict(shots=N, wrong=int(wrong.sum()), dirty=int(dirty.sum()), phase=int(phase.sum()),
                toffoli=bt.toffoli, transient=bt.transient, named=bt.named)


# ================================================================ 2. Euclid round (gu2)

RING = 19
DBITS_EU = 4


class EuclidGates:
    """gu2 Euclid round on two rings of ``R`` words.  At round r (before its shift):
    ring 1 slot (r + e) % R = g_e, slot (r - 1 - e) % R = vf_e; ring 2 slot e % R = f_e,
    slot (-1 - e) % R = vg_e.  The end-of-round shift (g down, vf up) is a relabel (r -> r + 1);
    the ring-wide swap pairs ring-1 slot s with ring-2 slot (s - r) % R (g_e <-> f_e,
    vf_e <-> vg_e).  ``delta`` is a 4-bit two's-complement register (sign bit = s), ``stack``
    the depth-1 push stack."""

    def __init__(self, bl: _Builder, ring1, ring2, stack, delta, mslack: int = 0,
                 topmask: bool = True, select_mode: str = "xinv"):
        """``topmask``: mask the two top reads of even rounds 2..32 by (delta_post >= 0)
        (``vqcc.dqi_gu_proto2.topmask_round``).  ``select_mode`` on those masked rounds:
        "xinv" (default; xor-inverse twice, +66 Toffoli, no extra qubits over the round peak) or
        "readable" (readable handle as on the other rounds, but the 12-qubit masked-M word then
        sits on top of the 30-qubit handle: +12 qubits of peak)."""

        self.bl, self.b = bl, bl.b
        self.topmask = topmask
        self.select_mode = select_mode
        self.ring1, self.ring2, self.stack, self.delta = ring1, ring2, stack, delta
        self.R = len(ring1)
        self.mslack = mslack

    def _slots(self, r):
        R = self.R
        return (lambda e: self.ring1[(r + e) % R], lambda e: self.ring1[(r - 1 - e) % R],
                lambda e: self.ring2[e % R], lambda e: self.ring2[(-1 - e) % R])

    def _ring_swap(self, w, r):
        for s in range(self.R):
            for k in range(D):
                self.b.cswap(w, self.ring1[s][k], self.ring2[(s - r) % self.R][k])

    def _mbu(self, reg, x, y, free: bool):
        """Erase ``reg == x * y`` (bilinear): HMR + phase fix-up (Clifford)."""

        b = self.b
        bits = b.alloc_bits(D)
        b.hmr(reg, bits)
        b.gf2_phase_by_product(x, y, mask=bits, field=self.bl.field)
        b.free(bits)
        if free:
            b.free(reg)

    def _w_from_vf0(self, w, vf0):
        """w ^= (vf0 != 0): zero test (11 Toffoli), CNOT, tree deleted by measurement."""

        bl, b = self.bl, self.b
        z, tree = bl.zero_test_compute(vf0)
        b.x(z)
        b.cx(z, w)
        b.x(z)
        bl.zero_test_delete(vf0, tree)

    def _inc(self, control=None, sign: int = 1):
        b = self.b
        if sign < 0:
            b.x(self.delta)
        if control is None:
            b.iadd(1, target=self.delta)
        else:
            b.iadd(1, target=self.delta, control=control)
        if sign < 0:
            b.x(self.delta)

    def _negate(self, w, undo: bool = False):
        """if w: delta := -delta (= ~delta + 1); ``undo``: the inverse."""

        b = self.b
        if not undo:
            for q in self.delta:
                b.cx(w, q)
            self._inc(control=w)
        else:
            self._inc(control=w, sign=-1)
            for q in self.delta:
                b.cx(w, q)

    def _masked_mul(self, M, x, target, c):
        """target ^= (c ? M : 0) * x: Mm = c AND M (12 Toffoli), one multiply, Mm erased by
        measurement (del_and)."""

        bl, b = self.bl, self.b
        Mm = bl.alloc(D)
        for k in range(D):
            b.init_and(c, M[k], Mm[k])
        bl.mul(Mm, x, target)
        for k in range(D):
            b.del_and(c, M[k], Mm[k])
        b.free(Mm)

    def _push(self, s, w, A, forward: bool, early: bool):
        """Push (forward) / pop (reverse) of alpha on retain rounds.  On ``early`` rounds delta is
        already negated, so the retain bit is sign(delta_post) AND NOT w (1 Toffoli, erased by
        measurement)."""

        bl, b = self.bl, self.b
        if not early:
            bl.sf_push(s, A, self.stack, forward)
            return
        p = bl.alloc(1)[0]
        b.x(w)
        b.init_and(s, w, p)
        bl.sf_push(p, A, self.stack, forward)
        b.del_and(s, w, p)
        b.x(w)
        b.free(km.array([p]))

    def _select(self, A, w, xinv: bool):
        """A's qubits := M = w ? 1/alpha : alpha.  Readable in-place inverse (66 Toffoli, handle
        30 qubits while the select lives) or, with ``xinv``, an xor-inverse into a fresh word
        (66, 19-qubit transient only while it runs; 12-qubit word while the select lives)."""

        bl = self.bl
        if xinv:
            from vqcc.gf4096_inverse import xor_gf_inverse
            Y = bl.alloc(D)
            xor_gf_inverse(self.b, A, Y, bl.field)
            bl.sf_m(A, Y, w)
            return Y, None
        y, tok = bl.inv.init(A, in_place=True, readable=True)
        bl.sf_m(A, y, w)
        return y, tok

    def _unselect(self, A, w, y, tok, xinv: bool):
        bl, b = self.bl, self.b
        bl.sf_m(A, y, w)
        if xinv:
            from vqcc.gf4096_inverse import xor_gf_inverse
            xor_gf_inverse(b, A, y, bl.field)        # second 66: Y = 1/alpha -> 0
            bits = b.alloc_bits(D)
            b.hmr(y, bits)                           # exactly |0>
            b.free(bits)
            b.free(y)
        else:
            bl.inv.delete(A, tok)

    def _g_update(self, A, f, g, fw, early, recompute_g0: bool):
        bl, b = self.bl, self.b
        if recompute_g0:
            bl.mul(A, f(0), g(0))                    # g0 = M f0 recomputed (the reverse +42)
        for e in range(1, fw + 1):
            if early and e == fw:                    # ring-2 slot fw: f_fw or vg_(18-fw)
                b.x(self.s)
                self._masked_mul(A, f(e), g(e), self.s)
                b.x(self.s)
            else:
                bl.mul(A, f(e), g(e))                # g ^= M f

    def _vg_update(self, A, vf, vg, vfw, early):
        bl, b = self.bl, self.b
        for e in range(vfw + 1):
            if early and e == vfw:                   # ring-1 slot r-1-vfw: vf_vfw or g_(18-vfw)
                b.x(self.s)
                self._masked_mul(A, vf(e), vg(e), self.s)
                b.x(self.s)
            else:
                bl.mul(A, vf(e), vg(e))              # vg ^= M vf

    def forward(self, r: int):
        bl, b = self.bl, self.b
        g, vf, f, vg = self._slots(r)
        s = self.s = self.delta[DBITS_EU - 1]
        fw, vfw = euclid2_windows(r, self.mslack)
        early = self.topmask and topmask_round(r, self.mslack)
        xinv = early and self.select_mode == "xinv"
        A = bl.alloc(D)
        bl.mul(g(0), vg(0), A)                       # alpha = g0 * vg0
        w = bl.alloc(1)[0]
        bl.sf_flag(A, s, w, True)                    # w = (alpha != 0) and not s
        self._ring_swap(w, r)
        if early:
            self._negate(w)                          # delta_post; its sign masks the top reads
        y, tok = self._select(A, w, xinv)
        self._g_update(A, f, g, fw, early, False)
        self._mbu(g(0), A, f(0), free=False)         # g0 == M f0 -> 0
        self._vg_update(A, vf, vg, vfw, early)
        self._unselect(A, w, y, tok, xinv)
        self._push(s, w, A, True, early)
        self._mbu(A, f(0), vf(0), free=True)         # alpha (or the popped 0) == f0 vf0
        if not early:
            self._negate(w)
        self._inc()                                  # delta += 1
        self._w_from_vf0(w, vf(0))                   # w == (vf0 != 0) -> 0
        bl.sf_free_zero(w)

    def reverse(self, r: int):
        bl, b = self.bl, self.b
        g, vf, f, vg = self._slots(r)
        s = self.s = self.delta[DBITS_EU - 1]
        fw, vfw = euclid2_windows(r, self.mslack)
        early = self.topmask and topmask_round(r, self.mslack)
        xinv = early and self.select_mode == "xinv"
        w = bl.alloc(1)[0]
        self._w_from_vf0(w, vf(0))
        self._inc(sign=-1)
        if not early:
            self._negate(w, undo=True)
        A = bl.alloc(D)
        bl.mul(f(0), vf(0), A)                       # alpha = f0 vf0 (0 on push rounds)
        self._push(s, w, A, False, early)            # pop
        y, tok = self._select(A, w, xinv)
        self._vg_update(A, vf, vg, vfw, early)
        self._g_update(A, f, g, fw, early, True)
        self._unselect(A, w, y, tok, xinv)
        if early:
            self._negate(w, undo=True)
        self._ring_swap(w, r)
        bl.sf_flag(A, s, w, False)                   # del_and: w HMR-cleaned
        b.free(km.array([w]))
        self._mbu(A, g(0), vg(0), free=True)         # alpha == g0 vg0


def euclid_circuit(rounds, forward: bool, R: int = RING, mslack: int = 0, topmask: bool = True,
                   select_mode: str = "xinv") -> Built:
    """Euclid rounds ``rounds`` (in the order given) forward or reverse; ring / stack / delta
    registers named ``r1_<slot>``, ``r2_<slot>``, ``stack``, ``delta``."""

    bl = _Builder(DqiParams(**ROUND4))
    b = bl.b
    ring1 = [b.create_quantum_register(D, name=f"r1_{s}") for s in range(R)]
    ring2 = [b.create_quantum_register(D, name=f"r2_{s}") for s in range(R)]
    stack = [b.create_quantum_register(D, name="stack")]
    delta = b.create_quantum_register(DBITS_EU, name="delta")
    regs = {f"r1_{s}": ring1[s] for s in range(R)}
    regs.update({f"r2_{s}": ring2[s] for s in range(R)})
    regs["stack"], regs["delta"] = stack[0], delta
    eg = EuclidGates(bl, ring1, ring2, stack, delta, mslack, topmask, select_mode)
    for r in rounds:
        (eg.forward if forward else eg.reverse)(r)
    c = b.finish_circuit()
    named = sum(len(x) for x in regs.values())
    # the builder's own S registers exist but are untouched; count them out of the transient
    named_all = named + sum(len(x) for x in bl.S)
    return Built(c, regs, dict(regs), named, int(c.operation_statistics().num_toffoli_like),
                 int(c.num_qubits) - named_all)


def ring_inputs(snap: dict, r: int, R: int = RING) -> tuple[dict, np.ndarray]:
    """Prototype state (``euclid2(snap=...)`` entry) at the start of round r -> ring register
    values; second value: per-shot collision flag (two nonzero coefficients in one slot or a
    nonzero coefficient beyond the ring)."""

    N = snap["f"].shape[0]
    r1 = np.zeros((N, R), np.int64)
    r2 = np.zeros((N, R), np.int64)
    used1 = np.zeros((N, R), bool)
    used2 = np.zeros((N, R), bool)
    bad = np.zeros(N, bool)
    for arr, ring, used, slot in ((snap["g"], r1, used1, lambda e: (r + e) % R),
                                  (snap["vf"], r1, used1, lambda e: (r - 1 - e) % R),
                                  (snap["f"], r2, used2, lambda e: e % R),
                                  (snap["vg"], r2, used2, lambda e: (-1 - e) % R)):
        bad |= (arr[:, R:] != 0).any(axis=1)
        for e in range(min(R, arr.shape[1])):
            nz = arr[:, e] != 0
            sl = slot(e)
            bad |= nz & used[:, sl]
            used[:, sl] |= nz
            ring[:, sl] ^= arr[:, e]
    vals = {f"r1_{s}": r1[:, s] for s in range(R)}
    vals.update({f"r2_{s}": r2[:, s] for s in range(R)})
    vals["stack"] = snap["stack"][:, 0]
    vals["delta"] = snap["delta"] & ((1 << DBITS_EU) - 1)
    return vals, bad


def euclid_shots(n: int, seed: int, probs=None, extra: dict | None = None):
    """Prototype Euclid inputs for ``n`` sampled shots: (snap list, ok mask, euclid result).
    ``ok``: BM clean and correct and no Euclid failure class (the shots the circuit must get
    right).  ``extra`` (review P3-C): filled from the SAME pass with sigma^ (``sh``), ``lam0``,
    ``E``, ``O`` of the returned shots, so callers never resample."""

    from vqcc.dqi_decoder_model import Field, Params
    from vqcc.dqi_gu_proto import GF, highest
    from vqcc.dqi_gu_proto2 import Euclid2Options, euclid2, pad, pad_polys
    from vqcc.dqi_slotfree_batch import decode_ok, forward, sample
    from vqcc.dqi_slotfree_model import SlotFreeOptions

    f = Field(Params())
    gf = GF(f)
    rng = np.random.default_rng(seed)
    if probs is None:
        probs = np.ones(Params().t + 1) / (Params().t + 1)
    S, pos, w = sample(f, rng, probs, n)
    res = forward(f, S, SlotFreeOptions())
    ok = ~res["dirty"] & decode_ok(f, res["lam"], pos, w)
    lam = res["lam"][ok]
    sig = gf.mul(lam, gf.inv(lam[:, 0])[:, None])
    sh, _ = pad(gf, sig, highest(sig), pad_polys(gf))
    E, O = gf.sqrt(sh[:, 0::2]), gf.sqrt(sh[:, 1::2])
    snap: list = []
    eu = euclid2(gf, E, O, Euclid2Options(), snap=snap)
    if extra is not None:
        extra.update(g=gf, sh=sh, lam0=lam[:, 0], E=E, O=O)
    good = ~(eu["stack_overflow"] | eu["win_exceed"] | eu["ring_overlap"] | eu["ring_read"] | eu["dwrap"] |
             eu["inv_fail"] | eu["g0_mbu"] | eu["alpha_mbu"] | eu["w_mbu"] | eu["not_done"])
    return snap, good, eu


def check_euclid_round(snap: list, good: np.ndarray, r: int, R: int = RING, seed: int = 1,
                       select_mode: str = "xinv") -> dict:
    """Forward round r from snap[r] must give snap[r + 1]; reverse round r from snap[r + 1] must
    give snap[r]; both with a clean workspace and no phase.  Only ``good`` shots are run."""

    sel = np.flatnonzero(good)
    sub = [{k: v[sel] for k, v in s.items()} for s in (snap[r], snap[r + 1])]
    a, bad_a = ring_inputs(sub[0], r, R)
    b_, bad_b = ring_inputs(sub[1], r + 1, R)
    keep = ~(bad_a | bad_b)
    a = {k: v[keep] for k, v in a.items()}
    b_ = {k: v[keep] for k, v in b_.items()}
    N = int(keep.sum())
    out = dict(r=r, shots=N, collisions=int((~keep).sum()))
    for name, fwd, src, dst in (("fwd", True, a, b_), ("rev", False, b_, a)):
        bt = euclid_circuit([r], fwd, R, select_mode=select_mode)
        o, dirty, phase = simulate(bt, src, N, seed)
        wrong = np.zeros(N, bool)
        for k, v in dst.items():
            wrong |= o[k] != v
        out[name] = dict(toffoli=bt.toffoli, transient=bt.transient, wrong=int(wrong.sum()),
                         dirty=int(dirty.sum()), phase=int(phase.sum()))
    return out


# ================================================================ 3. pad map

def _pad_map(bl: _Builder, sig, ctrl, H, scratch, reverse: bool = False):
    """sigma^ <- sigma^ * H mod z^len(sig) if ctrl, in place (H_0 = 1, classical H).

    gu5 storage convention (review P2-1): sigma^_0 = 1 is CLASSICAL; the word ``sig[0]`` holds
    Lam_0 (kept for the reverse normalize) and is never read here.  Forward: t descending, so
    the lower words are still original when word t is updated; l_t = sum_{1 <= k < t} H_k
    sigma^_(t-k) is formed in ``scratch`` by constant multiplies (CNOT networks applied in place
    on each source word and undone), sigma^_t ^= ctrl * l_t (12 Toffoli), and the k = t term
    H_t * sigma^_0 = H_t (a classical constant) is CNOTs from ctrl.  Reverse: t ascending (the
    lower words are already restored), the exact inverse."""

    b, field = bl.b, bl.field

    def form(t):
        for k in range(1, min(t - 1, len(H) - 1) + 1):
            c = int(H[k])
            if c == 0:
                continue
            src = sig[t - k]
            b.gf2_imul(c, target=src, field=field)
            for q in range(D):
                b.cx(src[q], scratch[q])
            b.gf2_imul(field.invert(c), target=src, field=field)

    for t in (range(1, len(sig)) if reverse else range(len(sig) - 1, 0, -1)):
        form(t)
        for q in range(D):
            b.ccx(ctrl, scratch[q], sig[t][q])
        form(t)
        if t < len(H):                    # H_t * sigma^_0, sigma^_0 = 1 classical
            for q in range(D):
                if (int(H[t]) >> q) & 1:
                    b.cx(ctrl, sig[t][q])


def pad_map_circuit(H: list[int], words: int = 36, reverse: bool = False) -> Built:
    """One controlled map (``_pad_map``) on named registers sig0..sig<words-1>, ctrl."""

    bl = _Builder(DqiParams(**ROUND4))
    b = bl.b
    sig = [b.create_quantum_register(D, name=f"sig{i}") for i in range(words)]
    ctrl = b.create_quantum_register(1, name="ctrl")
    regs = {f"sig{i}": sig[i] for i in range(words)}
    regs["ctrl"] = ctrl
    scratch = bl.alloc(D)
    _pad_map(bl, sig, ctrl[0], H, scratch, reverse)
    bits = b.alloc_bits(D)
    b.hmr(scratch, bits)    # exactly |0>: outcome-independent
    b.free(bits)
    b.free(scratch)
    c = b.finish_circuit()
    named = sum(len(x) for x in regs.values())
    named_all = named + sum(len(x) for x in bl.S)
    return Built(c, regs, dict(regs), named, int(c.operation_statistics().num_toffoli_like),
                 int(c.num_qubits) - named_all)


# ================================================================ 3b. streamed Toeplitz (finalize)

class Toeplitz:
    """Gate-level copy of ``vqcc.dqi_gu_proto2.lower_apply`` / ``lower_solve_unit``: every
    off-diagonal block is a middle product of rank a + b - 1, streamed one rank-1 term at a time:
    hk = <l_k, h> and xk = X(P_k) formed IN PLACE on one pivot word each (constant multiplies and
    CNOTs, undone afterwards), p = hk * xk (one multiply into a scratch word), y_j ^= P_k^j p
    (constant multiplies, CNOTs), p erased by MBU (p == hk * xk, Clifford fix-up).  Transient:
    the scratch word + the multiply ancilla."""

    def __init__(self, bl: _Builder):
        from vqcc.dqi_decoder_model import Field, Params
        from vqcc.dqi_gu_proto import GF
        self.bl, self.b, self.field = bl, bl.b, bl.field
        self.gf = GF(Field(Params()))
        self.muls = 0

    def _xor_const(self, c: int, src, dst):
        """dst ^= c * src (linear; src restored)."""

        b, field = self.b, self.field
        if c == 0:
            return
        if c != 1:
            b.gf2_imul(c, target=src, field=field)
        for q in range(D):
            b.cx(src[q], dst[q])
        if c != 1:
            b.gf2_imul(field.invert(c), target=src, field=field)

    def _form(self, words, coeffs, undo: bool):
        """In place on a pivot word: pivot := sum_i coeffs[i] words[i]; returns the pivot."""

        b, field = self.b, self.field
        piv = next(i for i, c in enumerate(coeffs) if c)
        others = [(i, int(c)) for i, c in enumerate(coeffs) if c and i != piv]
        if not undo:
            if int(coeffs[piv]) != 1:
                b.gf2_imul(int(coeffs[piv]), target=words[piv], field=field)
            for i, c in others:
                self._xor_const(c, words[i], words[piv])
        else:
            for i, c in reversed(others):
                self._xor_const(c, words[i], words[piv])
            if int(coeffs[piv]) != 1:
                b.gf2_imul(field.invert(int(coeffs[piv])), target=words[piv], field=field)
        return words[piv]

    def middle_product(self, h, x, y, a: int, b_: int):
        """y_j ^= sum_{i<a} h_(a+j-i) x_i, j < b_ (h: words h_0..; uses h_1..h_(a+b_-1))."""

        from vqcc.dqi_gu_proto2 import _mp_consts
        if a == 0 or b_ == 0:
            return
        bl, b = self.bl, self.b
        L, Xev, Yev = _mp_consts(self.gf, a, b_)
        hw = list(h[1:a + b_])           # gu4: may be shorter (h words beyond it are known zero)
        L = L[:len(hw)]
        xw = list(x[:a])
        for k in range(a + b_ - 1):
            if not L[:, k].any():
                continue                 # hk == 0 identically: the term vanishes
            hk = self._form(hw, L[:, k], False)
            xk = self._form(xw, Xev[:, k], False)
            p = bl.alloc(D)
            bl.mul(hk, xk, p)
            self.muls += 1
            for j in range(b_):
                self._xor_const(int(Yev[k, j]), p, y[j])
            bits = b.alloc_bits(D)
            b.hmr(p, bits)
            b.gf2_phase_by_product(hk, xk, mask=bits, field=self.field)
            b.free(bits)
            b.free(p)
            self._form(xw, Xev[:, k], True)
            self._form(hw, L[:, k], True)

    def lower_apply(self, h, x, y, n: int):
        """y ^= (h * x) mod z^n (y out of place)."""

        if n == 1:
            self.bl.mul(h[0], x[0], y[0])
            self.muls += 1
            return
        a, b_ = (n + 1) // 2, n // 2
        self.lower_apply(h, x[:a], y[:a], a)
        self.lower_apply(h, x[a:n], y[a:n], b_)
        self.middle_product(h[:n], x[:a], y[a:n], a, b_)

    def lower_apply_unit(self, h, X, n: int):
        """X := (h * X) mod z^n in place, h_0 == 1 (the inverse of ``lower_solve_unit``; gu4
        evaluator): the high half first, so the cross term still reads the original low half."""

        if n == 1:
            return
        a, b_ = (n + 1) // 2, n // 2
        self.lower_apply_unit(h, X[a:n], b_)
        self.middle_product(h[:n], X[:a], X[a:n], a, b_)
        self.lower_apply_unit(h, X[:a], a)

    def lower_solve_unit(self, h, X, n: int):
        """X := u with (h * u) mod z^n == X, h_0 == 1, in place."""

        if n == 1:
            return
        a, b_ = (n + 1) // 2, n // 2
        self.lower_solve_unit(h, X[:a], a)
        self.middle_product(h[:n], X[:a], X[a:n], a, b_)
        self.lower_solve_unit(h, X[a:n], b_)


def toeplitz_check(n: int, shots: int, seed: int = 1) -> dict:
    """Gate-level P(n) (y = h x mod z^n) and R(n) (in-place unit solve) vs the prototype."""

    from vqcc.dqi_gu_proto import polymul_trunc, series_div
    rng = np.random.default_rng(seed)
    out = {}
    for kind in ("apply", "solve"):
        bl = _Builder(DqiParams(**ROUND4))
        b = bl.b
        h = [b.create_quantum_register(D, name=f"h{i}") for i in range(n)]
        x = [b.create_quantum_register(D, name=f"x{i}") for i in range(n)]
        regs = {f"h{i}": h[i] for i in range(n)}
        regs.update({f"x{i}": x[i] for i in range(n)})
        tz = Toeplitz(bl)
        if kind == "apply":
            y = [b.create_quantum_register(D, name=f"y{i}") for i in range(n)]
            regs.update({f"y{i}": y[i] for i in range(n)})
            tz.lower_apply(h, x, y, n)
        else:
            tz.lower_solve_unit(h, x, n)
        c = b.finish_circuit()
        named = sum(len(r) for r in regs.values())
        bt = Built(c, regs, dict(regs), named, int(c.operation_statistics().num_toffoli_like),
                   int(c.num_qubits) - named - sum(len(r) for r in bl.S))
        H = rng.integers(0, 4096, size=(shots, n))
        Xv = rng.integers(0, 4096, size=(shots, n))
        if kind == "solve":
            H[:, 0] = 1
            exp = {f"x{i}": v for i, v in enumerate(series_div(tz.gf, Xv, H, n).T)}
        else:
            exp = {f"y{i}": v for i, v in enumerate(polymul_trunc(tz.gf, H, Xv, n).T)}
            exp.update({f"x{i}": Xv[:, i] for i in range(n)})
        exp.update({f"h{i}": H[:, i] for i in range(n)})
        inp = {f"h{i}": H[:, i] for i in range(n)}
        inp.update({f"x{i}": Xv[:, i] for i in range(n)})
        o, dirty, phase = simulate(bt, inp, shots, seed)
        wrong = np.zeros(shots, bool)
        for k, v in exp.items():
            wrong |= o[k] != v
        out[kind] = dict(n=n, muls=tz.muls, toffoli=bt.toffoli, transient=bt.transient,
                         wrong=int(wrong.sum()), dirty=int(dirty.sum()), phase=int(phase.sum()))
    return out


# ================================================================ 4. Psi scan (gu4)
#
# Live at the scan (``scripts/dqi_gu_layout.py``): sigma^ (36 words; gu5: sigma^_0 = 1 is classical,
# word 0 holds Lam_0), Omega^ (35
# words, S_0..S_34), B and A (19 words each, ring 1 / ring 2), c.  Position j (beta = alpha^-j):
#
#   e_j = Omega^(beta) Psi(beta) beta^-70   at every root of sigma^,  Psi = B^2 + z A^2.
#
# Squaring is GF(2)-linear, so A and B are squared IN PLACE once before the scan (CNOT networks;
# word i of B then holds Psi_(2i), word i of A holds Psi_(2i+1)) and unsquared after it.  Chien
# style, every word of degree k holds coeff_k beta^k and advances by the constant alpha^-k per
# position (gf2_imul: CNOT/SWAP only); after all 4095 positions every word is back (alpha^4095 = 1).
# Per scanned position (j >= SKIP; the chien_skip fold made M'_j = 0 below it):
#   1. in-place sums (CNOTs): sig_1 <- sigma^(beta) (gu5: sum of words 1.. plus the classical 1 as
#      a bit-0 flip), S_0 <- Omega^(beta), B_0 <- Psi(beta);
#   2. flag = (sigma^(beta) == 0): zero test, 11 Toffoli, tree of 11 qubits;
#   3. Xf = flag AND Omega^(beta): 12 Toffoli into 12 fresh qubits;
#   4. phase (-1)^popcount(m'' & (Xf * Psi(beta))) by ``gf2_phase_by_product`` (CZ network, zero
#      Toffoli), with m'' the per-shot CLASSICAL mask M'_j pushed through the transpose of the
#      multiplication by beta^-70 (classical CNOTs on bits): popcount(m & (c z)) == popcount(m'' & z);
#   5. Xf erased by del_and (measurement + CZ fix-up), tree deleted the same way, sums undone.
# So 23 Toffoli per position and a 23-qubit transient; sigma^ is evaluated in place in its own
# live word 0 (no fresh accumulator).

SCAN_POSITIONS = 4095
SCAN_SKIP = 70
SCAN_FOLD = 70          # beta^-70 (normal-orientation Euclid: u E + v O = z^35)


def _gf2_matrix(fn) -> np.ndarray:
    """[12, 12] bit matrix of a GF(2)-linear map on words: column a = fn(2^a)."""

    return np.array([[(fn(1 << a) >> b_) & 1 for a in range(D)] for b_ in range(D)], np.uint8)


def _linear_ops(mat: np.ndarray) -> list:
    """Gauss-Jordan of an invertible bit matrix: the ops ("cx", a, b: x_b ^= x_a; "swap", a, b)
    that, applied in order to x, give mat @ x."""

    M = (np.asarray(mat, np.uint8) & 1).copy()
    n = M.shape[0]
    ops = []
    for c in range(n):
        piv = next(r for r in range(c, n) if M[r, c])
        if piv != c:
            M[[c, piv]] = M[[piv, c]]
            ops.append(("swap", c, piv))
        for r in range(n):
            if r != c and M[r, c]:
                M[r] ^= M[c]
                ops.append(("cx", c, r))
    assert (M == np.eye(n, dtype=np.uint8)).all()
    return ops[::-1]           # E_k..E_1 mat = I  =>  mat = E_1..E_k: apply E_k first


def _apply_ops(b, reg, ops, inverse: bool = False):
    for kind, a, t in (ops[::-1] if inverse else ops):
        if kind == "cx":
            b.cx(reg[a], reg[t])
        else:
            b.swap(reg[a], reg[t])


class ScanGates:
    """The gu4 per-position scan body on live words ``sig`` (sigma^, 36), ``om`` (Omega^, 35),
    ``A``, ``B`` (19 each)."""

    def __init__(self, bl: _Builder, sig, om, A, B):
        self.bl, self.b, self.field = bl, bl.b, bl.field
        self.sig, self.om, self.A, self.B = sig, om, A, B
        f = self.field
        self.sq_ops = _linear_ops(_gf2_matrix(lambda x: f.square(x)))
        # (word, degree) of every advanced word: Psi_(2i) in B_i, Psi_(2i+1) in A_i
        self.words = ([(sig[i], i) for i in range(1, len(sig))] + [(om[k], k) for k in range(1, len(om))] +
                      [(B[i], 2 * i) for i in range(1, len(B))] + [(A[i], 2 * i + 1) for i in range(len(A))])
        self.psi = [B[i] for i in range(1, len(B))] + list(A)
        self.toffoli_bodies = 0

    def square(self, inverse: bool = False):
        for w in list(self.A) + list(self.B):
            _apply_ops(self.b, w, self.sq_ops, inverse)

    def advance(self, steps: int = 1):
        order = SCAN_POSITIONS
        for w, k in self.words:
            e = (k * steps) % order
            if e:
                self.bl.const_mul(self.field.pow(2, order - e), w)

    def _sums(self):
        """gu5 (review P2-1): sigma^_0 = 1 is classical (``sig[0]`` holds Lam_0 and is never
        touched), so sigma^(beta) = 1 + sum_(i >= 1) sigma^_i beta^i is accumulated in place in
        ``sig[1]`` and its bit 0 is flipped (+1).  Self-inverse: applied again it undoes itself."""

        b = self.b
        for w in self.sig[2:]:
            b.cx(w, self.sig[1])
        b.x(self.sig[1][0])
        for w in self.om[1:]:
            b.cx(w, self.om[0])
        for w in self.psi:
            b.cx(w, self.B[0])

    def _fold_mask(self, j: int, mask):
        """Classical bits m'' with popcount(m'' & z) == popcount(mask & (beta^-70 z))."""

        b, f = self.b, self.field
        c = f.pow(2, (SCAN_FOLD * j) % SCAN_POSITIONS)          # beta^-70 = alpha^(70 j)
        C = _gf2_matrix(lambda x: f.mul(c, x))                 # (c z)_row = sum_col C[row, col] z_col
        m2 = b.alloc_bits(D)
        b.bit_store(m2, False)
        for a in range(D):
            for r in range(D):
                if C[r, a]:
                    b.cx(mask[r], m2[a])
        return m2

    def body(self, j: int, mask):
        bl, b = self.bl, self.b
        self._sums()
        flag, tree = bl.zero_test_compute(self.sig[1])           # sigma^(beta) (gu5: in sig[1])
        X = self.om[0]
        Xf = bl.alloc(D)
        for k in range(D):
            b.init_and(flag, X[k], Xf[k])
        m2 = self._fold_mask(j, mask)
        b.gf2_phase_by_product(Xf, self.B[0], mask=m2, field=self.field)
        b.free(m2)
        for k in reversed(range(D)):
            b.del_and(flag, X[k], Xf[k])
        b.free(Xf)
        bl.zero_test_delete(self.sig[1], tree)
        self._sums()

    def run(self, j0: int, j1: int, mask_of):
        """Positions j0..j1-1: body (if j >= SCAN_SKIP) then advance.  ``mask_of(j)`` -> classical
        12-bit register holding M'_j."""

        for j in range(j0, j1):
            if j >= SCAN_SKIP:
                self.body(j, mask_of(j))
            self.advance()


def scan_circuit(j0: int = 0, j1: int = SCAN_POSITIONS, square: bool | None = None,
                 nsig: int = 36, nom: int = 35, nab: int = 19) -> Built:
    """Standalone scan over positions j0..j1-1 on named registers sig*, om*, A*, B* (+ classical
    E<j> masks).  ``square`` (default: full scan only) squares A, B in place first and unsquares
    them at the end; without it the A / B registers are in scan form (already squared)."""

    if square is None:
        square = (j0, j1) == (0, SCAN_POSITIONS)
    bl = _Builder(DqiParams(**ROUND4))
    b = bl.b
    sig = [b.create_quantum_register(D, name=f"sig{i}") for i in range(nsig)]
    om = [b.create_quantum_register(D, name=f"om{i}") for i in range(nom)]
    A = [b.create_quantum_register(D, name=f"A{i}") for i in range(nab)]
    B = [b.create_quantum_register(D, name=f"B{i}") for i in range(nab)]
    regs = {f"sig{i}": r for i, r in enumerate(sig)}
    regs.update({f"om{i}": r for i, r in enumerate(om)})
    regs.update({f"A{i}": r for i, r in enumerate(A)})
    regs.update({f"B{i}": r for i, r in enumerate(B)})
    masks = {j: bl.E[j] for j in range(max(j0, SCAN_SKIP), j1)}      # the builder's E<j> (M'_j)
    sg = ScanGates(bl, sig, om, A, B)
    if square:
        sg.square()
    sg.run(j0, j1, masks.__getitem__)
    if square:
        sg.square(inverse=True)
    c = b.finish_circuit()
    named = sum(len(r) for r in regs.values())
    bt = Built(c, regs, dict(regs), named, int(c.operation_statistics().num_toffoli_like),
               int(c.num_qubits) - named - sum(len(r) for r in bl.S))
    bt.masks = masks
    return bt


def scan_shots(n: int, seed: int, probs=None) -> dict:
    """Prototype (``dqi_gu_proto2``) scan inputs for ``n`` sampled shots, only shots with no
    failure class: sigma^ [N, 36], Omega^ [N, 35], A, B [N, 19], error positions / values."""

    from vqcc.dqi_decoder_model import Field, Params
    from vqcc.dqi_gu_proto import GF, highest, polymul_trunc, series_div
    from vqcc.dqi_gu_proto2 import FAIL_CLASSES, Euclid2Options, euclid2, pad, pad_polys, run
    from vqcc.dqi_slotfree_batch import forward, sample
    from vqcc.dqi_slotfree_model import SlotFreeOptions

    f = Field(Params())
    g = GF(f)
    rng = np.random.default_rng(seed)
    if probs is None:
        probs = np.ones(Params().t + 1) / (Params().t + 1)
    S, pos, w, val = sample(f, rng, probs, n, with_values=True)
    fails = run(f, S, pos, w, val, root_check=0)
    good = ~np.any([fails[k] for k in FAIL_CLASSES], axis=0)
    S, pos, w, val = S[good], pos[good], w[good], val[good]
    res = forward(f, S, SlotFreeOptions())
    lam = res["lam"]
    sig = g.mul(lam, g.inv(lam[:, 0])[:, None])
    sh, _ = pad(g, sig, highest(sig), pad_polys(g))
    omega = polymul_trunc(g, sh, S, 70)[:, :35]
    E, O = g.sqrt(sh[:, 0::2]), g.sqrt(sh[:, 1::2])
    eu = euclid2(g, E, O, Euclid2Options())
    B = g.mul(eu["lam"][:, None], eu["vf"][:, :19])
    A = series_div(g, polymul_trunc(g, B, O, 19), E, 19)
    return dict(g=g, S=S, sig=sh, omega=omega, A=A, B=B, pos=pos, val=val, w=w, sampled=n,
                good=int(good.sum()), lam0=lam[:, 0])


def scan_state(d: dict, j: int) -> dict:
    """Register values of the scan form at position j (before its body): word of degree k holds
    coeff * alpha^(-j k); A, B squared."""

    g = d["g"]
    out = {}

    def put(name, arr, degs):
        for i in range(arr.shape[1]):
            out[f"{name}{i}"] = g.mul(arr[:, i], g.pow_alpha(np.full(len(arr), -(j * degs[i]) % 4095)))

    put("sig", d["sig"], range(d["sig"].shape[1]))
    put("om", d["omega"], range(d["omega"].shape[1]))
    put("B", g.sq(d["B"]), [2 * i for i in range(d["B"].shape[1])])
    put("A", g.sq(d["A"]), [2 * i + 1 for i in range(d["A"].shape[1])])
    return out


def scan_reference_phase(d: dict, M: dict, j0: int, j1: int) -> np.ndarray:
    """The verifier's phase over positions j0..j1-1 (j >= SCAN_SKIP): parity of
    sum_j popcount(e_j & M'_j) with the true error values e."""

    N = d["pos"].shape[0]
    ph = np.zeros(N, np.int64)
    for s in range(N):
        for p_, v in zip(d["pos"][s], d["val"][s]):
            if p_ >= 0 and max(j0, SCAN_SKIP) <= p_ < j1:
                ph[s] ^= bin(int(v) & int(M[int(p_)][s])).count("1") & 1
    return ph.astype(bool)


def check_scan(d: dict, j0: int, j1: int, seed: int = 1, corrupt: bool = False, bt: Built | None = None) -> dict:
    """Run the gate-level scan over j0..j1-1 from the prototype values; check the registers
    (scan state at j1, or the plain values after a full scan), ancillas, and the phase against
    the true error values under random per-shot masks.  ``corrupt``: flip one sigma^ bit per shot
    (negative control: the phase must then disagree on about half the error-bearing shots)."""

    import time
    t0 = time.time()
    full = (j0, j1) == (0, SCAN_POSITIONS)
    if bt is None:
        bt = scan_circuit(j0, j1)
    tb = time.time() - t0
    N = d["sig"].shape[0]
    rng = np.random.default_rng(seed)
    M = {j: rng.integers(0, 1 << D, size=N) for j in bt.masks}
    if full:
        g = d["g"]
        inp = {f"sig{i}": d["sig"][:, i] for i in range(36)}
        inp.update({f"om{i}": d["omega"][:, i] for i in range(35)})
        inp.update({f"A{i}": d["A"][:, i] for i in range(19)})
        inp.update({f"B{i}": d["B"][:, i] for i in range(19)})
        exp = dict(inp)
    else:
        inp = scan_state(d, j0)
        exp = scan_state(d, j1)
    # gu5: word 0 holds Lam_0 (never read by the scan); expected unchanged
    lam0 = d.get("lam0", rng.integers(1, 1 << D, size=N))
    inp["sig0"] = lam0
    exp["sig0"] = lam0
    if corrupt:
        inp = dict(inp)
        k = rng.integers(1, 36, size=N)
        bit = rng.integers(0, D, size=N)
        for i in range(1, 36):
            inp[f"sig{i}"] = inp[f"sig{i}"] ^ np.where(k == i, 1 << bit, 0)
    sim = km.Simulator(batch_size=N, seed=seed, debug_print=False)
    sim.use_same_registers_as(bt.circuit)
    for name, reg in bt.regs.items():
        sim.write_across_shots(reg, _bits(inp[name], len(reg)))
    for j, reg in bt.masks.items():
        sim.write_across_shots(reg, _bits(M[j], D))
    sim.do(bt.circuit)
    wrong = np.zeros(N, bool)
    if not corrupt:
        for name, reg in bt.regs.items():
            wrong |= _ints(np.asarray(sim.read_across_shots(reg))) != exp[name]
    named = {q for r in bt.regs.values() for q in r}
    anc = km.array([km.q(k) for k in range(bt.circuit.num_qubits) if km.q(k) not in named])
    dirty = np.asarray(sim.read_across_shots(anc)).any(axis=0) if len(anc) else np.zeros(N, bool)
    phase = np.asarray(sim.read_phase_flipped_across_shots(), dtype=bool)
    ref = scan_reference_phase(d, M, j0, j1)
    has_err = np.array([any(max(j0, SCAN_SKIP) <= p_ < j1 for p_ in row if p_ >= 0) for row in d["pos"]])
    nbody = max(0, j1 - max(j0, SCAN_SKIP))
    return dict(j0=j0, j1=j1, shots=N, bodies=nbody, toffoli=bt.toffoli,
                per_position=bt.toffoli / nbody if nbody else None, transient=bt.transient,
                wrong=int(wrong.sum()), dirty=int(dirty.sum()),
                phase_mismatch=int((phase != ref).sum()), shots_with_errors_in_window=int(has_err.sum()),
                ref_phase_ones=int(ref.sum()), corrupt=corrupt, build_s=round(tb, 1),
                total_s=round(time.time() - t0, 1))


# ================================================================ 5. evaluator cross block (gu4)

def evaluator_cross_circuit(n: int = 70, nsig: int = 36) -> Built:
    """S_hi ^= (sigma^ * S_lo)_hi: the evaluator's off-diagonal block, a middle product of rank
    n - 1 (a = b = n/2) streamed with ``Toeplitz.middle_product``.  sigma^ words beyond nsig - 1
    are identically zero, so the linear forms only read h_1..h_(nsig-1)."""

    bl = _Builder(DqiParams(**ROUND4))
    b = bl.b
    a = (n + 1) // 2
    h = [b.create_quantum_register(D, name=f"h{i}") for i in range(nsig)]
    S = [b.create_quantum_register(D, name=f"s{i}") for i in range(n)]
    regs = {f"h{i}": r for i, r in enumerate(h)}
    regs.update({f"s{i}": r for i, r in enumerate(S)})
    tz = Toeplitz(bl)
    tz.middle_product(h, S[:a], S[a:], a, n - a)
    c = b.finish_circuit()
    named = sum(len(r) for r in regs.values())
    bt = Built(c, regs, dict(regs), named, int(c.operation_statistics().num_toffoli_like),
               int(c.num_qubits) - named - sum(len(r) for r in bl.S))
    bt.muls = tz.muls
    return bt


def check_evaluator_cross(shots: int, seed: int = 1, d: dict | None = None) -> dict:
    """Forward (S_hi ^= cross) and the same circuit again (its inverse: XOR) vs polymul, on random
    sigma^ (sigma^_0 = 1, degree <= 35) and random S, plus prototype shots ``d`` if given."""

    from vqcc.dqi_decoder_model import Field, Params
    from vqcc.dqi_gu_proto import GF, polymul_trunc
    g = GF(Field(Params()))
    rng = np.random.default_rng(seed)
    bt = evaluator_cross_circuit()
    H, Sv = _evaluator_inputs(rng, shots, d)
    N = len(H)
    lo = np.zeros_like(Sv)
    lo[:, :35] = Sv[:, :35]
    want_hi = Sv[:, 35:] ^ polymul_trunc(g, _unit(H), lo, 70)[:, 35:]
    out = dict(shots=N, toffoli=bt.toffoli, muls=bt.muls, transient=bt.transient)
    inp = {f"h{i}": H[:, i] for i in range(36)}
    inp.update({f"s{i}": Sv[:, i] for i in range(70)})
    for name, src, dst_hi in (("fwd", inp, want_hi), ("rev", None, Sv[:, 35:])):
        if src is None:          # inverse: start from the forward output
            src = dict(inp)
            src.update({f"s{35 + j}": want_hi[:, j] for j in range(35)})
        o, dirty, phase = simulate(bt, src, N, seed)
        wrong = np.zeros(N, bool)
        for i in range(36):
            wrong |= o[f"h{i}"] != H[:, i]
        for i in range(35):
            wrong |= o[f"s{i}"] != Sv[:, i]
            wrong |= o[f"s{35 + i}"] != dst_hi[:, i]
        out[name] = dict(wrong=int(wrong.sum()), dirty=int(dirty.sum()), phase=int(phase.sum()))
    return out


def _unit(H: np.ndarray) -> np.ndarray:
    """sigma^ with its classical sigma^_0 = 1 (word 0 of the register holds Lam_0)."""

    H1 = H.copy()
    H1[:, 0] = 1
    return H1


def _evaluator_inputs(rng, shots: int, d: dict | None):
    """(H, S) for the evaluator checks in the final storage form (review P3-A): word 0 of sigma^
    holds a random NONZERO Lam_0 (the prototype's Lam_0 on prototype shots), which the circuit must
    neither read nor change."""

    H = rng.integers(0, 4096, size=(shots, 36))
    H[:, 0] = rng.integers(1, 4096, size=shots)
    Sv = rng.integers(0, 4096, size=(shots, 70))
    if d is not None:
        Hp = d["sig"].copy()
        Hp[:, 0] = d["lam0"] if "lam0" in d else rng.integers(1, 4096, size=len(Hp))
        H = np.concatenate([H, Hp])
        Sv = np.concatenate([Sv, d["S"]])
    return H, Sv


def evaluator_circuit(reverse: bool = False, n: int = 70, nsig: int = 36) -> Built:
    """The whole evaluator in place: S := (sigma^ * S) mod z^70 (forward, ``lower_apply_unit``)
    or its inverse (``lower_solve_unit``); 2 R(35) + 69 = 363 multiplies either way."""

    bl = _Builder(DqiParams(**ROUND4))
    b = bl.b
    h = [b.create_quantum_register(D, name=f"h{i}") for i in range(nsig)]
    S = [b.create_quantum_register(D, name=f"s{i}") for i in range(n)]
    regs = {f"h{i}": r for i, r in enumerate(h)}
    regs.update({f"s{i}": r for i, r in enumerate(S)})
    tz = Toeplitz(bl)
    (tz.lower_solve_unit if reverse else tz.lower_apply_unit)(h, S, n)
    c = b.finish_circuit()
    named = sum(len(r) for r in regs.values())
    bt = Built(c, regs, dict(regs), named, int(c.operation_statistics().num_toffoli_like),
               int(c.num_qubits) - named - sum(len(r) for r in bl.S))
    bt.muls = tz.muls
    return bt


def check_evaluator(shots: int, seed: int = 1, d: dict | None = None) -> dict:
    """Forward evaluator vs polymul_trunc (random + prototype shots: on those S_35..69 must come out
    zero and S_0..34 == Omega^), and the reverse circuit from the forward output back to S."""

    from vqcc.dqi_decoder_model import Field, Params
    from vqcc.dqi_gu_proto import GF, polymul_trunc
    g = GF(Field(Params()))
    rng = np.random.default_rng(seed)
    H, Sv = _evaluator_inputs(rng, shots, d)
    nproto = 0 if d is None else len(d["sig"])
    N = len(H)
    Wv = polymul_trunc(g, _unit(H), Sv, 70)
    out = dict(shots=N, proto_shots=nproto)
    if nproto:
        out["proto_hi_zero"] = bool((Wv[-nproto:, 35:] == 0).all())
        out["proto_omega_match"] = bool((Wv[-nproto:, :35] == d["omega"]).all())
    for name, rev, src, dst in (("fwd", False, Sv, Wv), ("rev", True, Wv, Sv)):
        bt = evaluator_circuit(reverse=rev)
        inp = {f"h{i}": H[:, i] for i in range(36)}
        inp.update({f"s{i}": src[:, i] for i in range(70)})
        o, dirty, phase = simulate(bt, inp, N, seed)
        wrong = np.zeros(N, bool)
        for i in range(36):
            wrong |= o[f"h{i}"] != H[:, i]
        for i in range(70):
            wrong |= o[f"s{i}"] != dst[:, i]
        out[name] = dict(toffoli=bt.toffoli, muls=bt.muls, transient=bt.transient,
                         wrong=int(wrong.sum()), dirty=int(dirty.sum()), phase=int(phase.sum()))
    return out


# ================================================================ 6. gu5: storage convention, pad on D,
#                                                                   normalize, Euclid seed, finalize
#
# Storage convention (review P2-1, zero T, zero Q): the 36-word sigma register's word 0 holds Lam_0
# from BM to BM reverse; sigma^_0 = 1 is a CLASSICAL constant everywhere it is needed:
#   * normalize keeps Lam_0 in word 0 (its reverse needs it) and writes sigma_i = Lam_i / Lam_0 in
#     place into words 1..35;
#   * pad: the H_t * sigma^_0 term is CNOTs from the control (``_pad_map``);
#   * evaluator / finalize: unit lower-Toeplitz maps never read h_0;
#   * scan: sigma^(beta) is accumulated in sig[1] with a bit-0 flip (``ScanGates._sums``);
#   * Euclid seed: f_0 = E_0 = 1 by an X gate (``euclid_seed``).
#
# Pad controls (review P2-2): BM ends with Dreg = D + off (mod 2^bits), D = 70 - 2 nu, off = 64, so
# Dreg >> 2 = (j + 16) mod 32 = j XOR 16 with j = 17 - nu // 2: H_i is controlled by Dreg bit
# 2 + i, inverted where bit i of off >> 2 is set (H_4: NOT Dreg bit 6, one X gate, undone).


def _sqrt_ops(field) -> list:
    """CNOT/SWAP ops of the GF(2)-linear square root x -> x^(2^11) (inverse Frobenius)."""

    def sqrt(x):
        for _ in range(D - 1):
            x = field.square(x)
        return x

    return _linear_ops(_gf2_matrix(sqrt))


def pad_controls(dbits: int | None = None, naive: bool = False):
    """[(Dreg bit, inverted)] for H_0..H_4 (``j = (Dreg >> 2) XOR (off >> 2)``).  ``naive``: the
    literal "j = D >> 2" on the physical register (no inversion; negative control, review P2-2)."""

    from vqcc.dqi_gu_proto2 import PADBITS
    p = DqiParams(**ROUND4)
    o = p.slotfree_options
    if dbits is not None:
        o = dataclasses.replace(o, dbits=dbits)
    bits, off, _ = dgeom(p.n, o)          # review P3-E: the BM's own offset, never re-derived
    assert dbits is None or bits == dbits, (bits, dbits)
    assert off % 4 == 0 and bits >= 2 + PADBITS
    return [(2 + i, (not naive) and bool(((off >> 2) >> i) & 1)) for i in range(PADBITS)]


def pad_apply(bl: _Builder, sig, dreg, H_list, reverse: bool = False, naive: bool = False):
    """sigma^ = sigma * h_j in place, j from the physical D register (``pad_controls``)."""

    b = bl.b
    scratch = bl.alloc(D)
    ctl = pad_controls(len(dreg), naive)
    order = range(len(H_list) - 1, -1, -1) if reverse else range(len(H_list))
    for i in order:
        q, inv = ctl[i]
        if inv:
            b.x(dreg[q])
        _pad_map(bl, sig, dreg[q], H_list[i], scratch, reverse)
        if inv:
            b.x(dreg[q])
    bits = b.alloc_bits(D)
    b.hmr(scratch, bits)
    b.free(bits)
    b.free(scratch)


def pad_circuit(reverse: bool = False, words: int = 36, naive: bool = False) -> Built:
    """The whole pad (5 controlled maps) on sig0..35 and the BM D register ``dreg``."""

    from vqcc.dqi_decoder_model import Field, Params
    from vqcc.dqi_gu_proto import GF
    from vqcc.dqi_gu_proto2 import pad_polys
    p = DqiParams(**ROUND4)
    bl = _Builder(p)
    b = bl.b
    sig = [b.create_quantum_register(D, name=f"sig{i}") for i in range(words)]
    dreg = b.create_quantum_register(dgeom(p.n, p.slotfree_options)[0], name="dreg")
    regs = {f"sig{i}": sig[i] for i in range(words)}
    regs["dreg"] = dreg
    H = [[int(x) for x in h] for h in pad_polys(GF(Field(Params())))]
    pad_apply(bl, sig, dreg, H, reverse, naive)
    c = b.finish_circuit()
    named = sum(len(x) for x in regs.values())
    return Built(c, regs, dict(regs), named, int(c.operation_statistics().num_toffoli_like),
                 int(c.num_qubits) - named - sum(len(x) for x in bl.S))


def bm_end_shots(n: int, seed: int, probs=None) -> dict:
    """Prototype BM end states (slot-free model, the circuit's registers) for ``n`` sampled shots;
    only clean, correctly decoded shots.  Returns Lam [N, 36], Dreg [N], nu, sigma, sigma^ (proto2
    ``pad`` from nu), weights."""

    from vqcc.dqi_decoder_model import Field, Params
    from vqcc.dqi_gu_proto import GF, highest
    from vqcc.dqi_gu_proto2 import pad, pad_polys
    from vqcc.dqi_slotfree_batch import decode_ok, sample
    from vqcc.dqi_slotfree_model import Dirty, forward_round, initial_state

    f = Field(Params())
    g = GF(f)
    rng = np.random.default_rng(seed)
    if probs is None:
        probs = np.ones(Params().t + 1) / (Params().t + 1)
    S, pos, w = sample(f, rng, probs, n)
    o = DqiParams(**ROUND4).slotfree_options
    lam = np.zeros((n, Params().t + 1), np.int64)
    dreg = np.zeros(n, np.int64)
    clean = np.ones(n, bool)
    for s in range(n):
        st = initial_state(f.p, o)
        try:
            for r in range(f.p.n):
                forward_round(f, st, [int(x) for x in S[s]], r, o)
        except Dirty:
            clean[s] = False
            continue
        lam[s] = st.lam
        dreg[s] = st.dreg
    ok = clean & decode_ok(f, lam, pos, w)
    lam, dreg, w = lam[ok], dreg[ok], w[ok]
    sig = g.mul(lam, g.inv(lam[:, 0])[:, None])
    nu = highest(sig)
    sh, j = pad(g, sig, nu, pad_polys(g))
    return dict(g=g, lam=lam, dreg=dreg, nu=nu, sig=sig, sh=sh, j=j, w=w, sampled=n, good=int(ok.sum()))


def check_pad(d: dict, seed: int = 1, naive: bool = False) -> dict:
    """Integration (review P2-2): BM end state -> gate-level pad on the PHYSICAL D register ->
    compare with proto2 ``pad()`` (nu from the locator); word 0 holds Lam_0 and must stay; then
    the reverse pad back to sigma."""

    N = len(d["dreg"])
    out = dict(shots=N, nu_le3=int((d["nu"] <= 3).sum()))
    for name, rev, src, dst in (("fwd", False, d["sig"], d["sh"]), ("rev", True, d["sh"], d["sig"])):
        bt = pad_circuit(rev, naive=naive)
        inp = {f"sig{i}": src[:, i] for i in range(36)}
        inp["sig0"] = d["lam"][:, 0]
        inp["dreg"] = d["dreg"]
        o, dirty, phase = simulate(bt, inp, N, seed)
        wrong = o["sig0"] != d["lam"][:, 0]
        wrong |= o["dreg"] != d["dreg"]
        for i in range(1, 36):
            wrong |= o[f"sig{i}"] != dst[:, i]
        out[name] = dict(toffoli=bt.toffoli, transient=bt.transient, wrong=int(wrong.sum()),
                         wrong_nu_le3=int((wrong & (d["nu"] <= 3)).sum()),
                         dirty=int(dirty.sum()), phase=int(phase.sum()))
    return out


# ---------------------------------------------------------------- normalize

def normalize_apply(bl: _Builder, sig, reverse: bool = False):
    """Forward: words 1..35 Lam_i -> sigma_i = Lam_i / Lam_0 in place; word 0 keeps Lam_0.
    g = 1/Lam_0 by the readable in-place inverse (66; Lam_0 stays readable while it lives); per
    word tmp = g * Lam_i (42), Lam_i erased by MBU (Lam_i == Lam_0 * tmp, bilinear: CZ fix-up),
    tmp swapped into the word's qubits (free) and reused.  Reverse: tmp = Lam_0 * sigma_i (42),
    sigma_i erased by MBU (sigma_i == g * tmp).  66 + 35 x 42 = 1,536 each way."""

    b = bl.b
    gi, tok = bl.inv.init(sig[0], in_place=True, readable=True)
    tmp = bl.alloc(D)
    for i in range(1, len(sig)):
        if reverse:
            bl.mul(sig[0], sig[i], tmp)
            x, y = gi, tmp
        else:
            bl.mul(gi, sig[i], tmp)
            x, y = sig[0], tmp
        bits = b.alloc_bits(D)
        b.hmr(sig[i], bits)
        b.gf2_phase_by_product(x, y, mask=bits, field=bl.field)
        b.free(bits)
        for q in range(D):
            b.swap(sig[i][q], tmp[q])
    bits = b.alloc_bits(D)
    b.hmr(tmp, bits)                 # exactly |0>
    b.free(bits)
    b.free(tmp)
    bl.inv.delete(sig[0], tok)


def normalize_circuit(reverse: bool = False, words: int = 36) -> Built:
    bl = _Builder(DqiParams(**ROUND4))
    b = bl.b
    sig = [b.create_quantum_register(D, name=f"sig{i}") for i in range(words)]
    regs = {f"sig{i}": sig[i] for i in range(words)}
    normalize_apply(bl, sig, reverse)
    c = b.finish_circuit()
    named = sum(len(x) for x in regs.values())
    return Built(c, regs, dict(regs), named, int(c.operation_statistics().num_toffoli_like),
                 int(c.num_qubits) - named - sum(len(x) for x in bl.S))


def check_normalize(shots: int, seed: int = 1, d: dict | None = None) -> dict:
    """Forward Lam -> (Lam_0, sigma_1..35) and reverse, on random Lam (Lam_0 != 0) plus the
    prototype BM end states ``d`` (``bm_end_shots``)."""

    from vqcc.dqi_decoder_model import Field, Params
    from vqcc.dqi_gu_proto import GF
    g = GF(Field(Params()))
    rng = np.random.default_rng(seed)
    lam = rng.integers(0, 4096, size=(shots, 36))
    lam[:, 0] = rng.integers(1, 4096, size=shots)
    if d is not None:
        lam = np.concatenate([lam, d["lam"]])
    N = len(lam)
    sig = g.mul(lam, g.inv(lam[:, 0])[:, None])
    sig[:, 0] = lam[:, 0]
    out = dict(shots=N, proto_shots=0 if d is None else len(d["lam"]))
    for name, rev, src, dst in (("fwd", False, lam, sig), ("rev", True, sig, lam)):
        bt = normalize_circuit(rev)
        o, dirty, phase = simulate(bt, {f"sig{i}": src[:, i] for i in range(36)}, N, seed)
        wrong = np.zeros(N, bool)
        for i in range(36):
            wrong |= o[f"sig{i}"] != dst[:, i]
        out[name] = dict(toffoli=bt.toffoli, transient=bt.transient, wrong=int(wrong.sum()),
                         dirty=int(dirty.sum()), phase=int(phase.sum()))
    return out


# ---------------------------------------------------------------- Euclid seed

def euclid_seed(bl: _Builder, sig, ring1, ring2):
    """Rings at round 0 from sigma^ (self-inverse; 0 Toffoli): sqrt applied in place on words
    1..35 (E_i = sqrt(sigma^_2i), O_i = sqrt(sigma^_(2i+1))), CNOT copies g_e = O_e -> ring-1 slot
    e, f_e = E_e (e >= 1) -> ring-2 slot e, sqrt undone; f_0 = 1 and vg_0 = 1 (ring-2 slot R-1)
    by X gates (sigma^_0 = 1 is classical; word 0 holds Lam_0 and is not read)."""

    b = bl.b
    R = len(ring1)
    ops = _sqrt_ops(bl.field)
    for w in sig[1:]:
        _apply_ops(b, w, ops)
    for e in range(HALF_EU):
        if 2 * e + 1 < len(sig):
            b.cx(sig[2 * e + 1], ring1[e % R])
        if e >= 1 and 2 * e < len(sig):
            b.cx(sig[2 * e], ring2[e % R])
    for w in sig[1:]:
        _apply_ops(b, w, ops, inverse=True)
    b.x(ring2[0][0])
    b.x(ring2[(-1) % R][0])


HALF_EU = 18


def euclid_seed_circuit(R: int = RING) -> Built:
    bl = _Builder(DqiParams(**ROUND4))
    b = bl.b
    sig = [b.create_quantum_register(D, name=f"sig{i}") for i in range(36)]
    ring1 = [b.create_quantum_register(D, name=f"r1_{s}") for s in range(R)]
    ring2 = [b.create_quantum_register(D, name=f"r2_{s}") for s in range(R)]
    regs = {f"sig{i}": sig[i] for i in range(36)}
    regs.update({f"r1_{s}": ring1[s] for s in range(R)})
    regs.update({f"r2_{s}": ring2[s] for s in range(R)})
    euclid_seed(bl, sig, ring1, ring2)
    c = b.finish_circuit()
    named = sum(len(x) for x in regs.values())
    return Built(c, regs, dict(regs), named, int(c.operation_statistics().num_toffoli_like),
                 int(c.num_qubits) - named - sum(len(x) for x in bl.S))


# ---------------------------------------------------------------- finalize (forward / reverse)

def finalize_apply(bl: _Builder, sig, ring1, ring2, yextra, reverse: bool = False,
                   rounds: int = 35) -> dict:
    """The gu2 finalize at gate level, from the ring state after the last Euclid round (r = 35):
    ring 1 slot (r - 1 - e) % R = vf_e, ring 2 slot 0 = f_0 = c, slot (-1 - e) % R = vg_e with
    vg_0 = lam = 1/c and vg_i = lam E_i (i = 1..17).  Forward:

    0. sqrt in place on sigma^ words 1..35 (CNOTs): word 2i holds E_i, word 2i+1 holds O_i;
    1. vg_i (i = 1..17) erased by MBU (vg_i == lam * E_i: CZ fix-up; 0 Toffoli);
    2. B_e = lam * vf_e (19 muls into a scratch word), vf_e erased by MBU (vf_e == c * B_e), the
       scratch swapped into vf_e's qubits: ring 1 then holds B where it held vf;
    3. lam erased by the xor-inverse (lam ^= 1/c; 66): its word (ring-2 slot R-1) is |0> for A;
    4. A = B * O mod z^19 out of place (``Toeplitz.lower_apply``, P(19) = 83 muls) into
       A_i = ring-2 slot i + 1 (i = 0..17) and A_18 = ``yextra``;
    5. A solved in place by E (``lower_solve_unit``, R(19) = 64, unit: E_0 = 1 classical);
    6. sqrt undone.
    Reverse: the exact inverse (A applied by E, A ^= B O, lam = 1/c by the xor-inverse,
    vf = c B with B erased by MBU against lam * vf, vg_i = lam E_i recomputed: 17 muls).
    Returns the logical-word map {B: [...], A: [...], c, lam, vf, vg}."""

    from vqcc.gf4096_inverse import xor_gf_inverse
    b = bl.b
    R = len(ring1)
    r = rounds
    vf = [ring1[(r - 1 - e) % R] for e in range(LEN_AB_FIN)]
    vg = [ring2[(-1 - e) % R] for e in range(HALF_EU)]
    c, lam = ring2[0], vg[0]
    A = [ring2[i + 1] for i in range(R - 1)] + list(yextra)
    A = A[:LEN_AB_FIN]
    assert len(A) == LEN_AB_FIN and set(map(id, A[:HALF_EU - 1])) >= set(map(id, vg[1:]))
    Ew = [None] + [sig[2 * i] for i in range(1, HALF_EU)]          # E_0 = 1 classical, never read
    Ow = [sig[2 * i + 1] for i in range(HALF_EU)]                   # O_18 == 0 (dropped)
    ops = _sqrt_ops(bl.field)
    tz = Toeplitz(bl)
    for w in sig[1:]:
        _apply_ops(b, w, ops)

    def mbu(reg, x, y):
        bits = b.alloc_bits(D)
        b.hmr(reg, bits)
        b.gf2_phase_by_product(x, y, mask=bits, field=bl.field)
        b.free(bits)

    extra = [0]                                   # multiplies outside the Toeplitz products

    def rescale(src_from, mul_by, erase_vs):
        """word := mul_by * word in place for every word of src_from (MBU vs erase_vs * new)."""
        tmp = bl.alloc(D)
        for wd in src_from:
            bl.mul(mul_by, wd, tmp)
            extra[0] += 1
            mbu(wd, erase_vs, tmp)
            for q in range(D):
                b.swap(wd[q], tmp[q])
        bits = b.alloc_bits(D)
        b.hmr(tmp, bits)
        b.free(bits)
        b.free(tmp)

    if not reverse:
        for i in range(1, HALF_EU):
            mbu(vg[i], lam, Ew[i])
        rescale(vf, lam, c)                       # ring 1: vf -> B
        xor_gf_inverse(b, c, lam, bl.field)       # lam -> 0
        tz.lower_apply(Ow, vf, A, LEN_AB_FIN)     # A = B O mod z^19
        tz.lower_solve_unit(Ew, A, LEN_AB_FIN)    # A := A / E
    else:
        tz.lower_apply_unit(Ew, A, LEN_AB_FIN)
        tz.lower_apply(Ow, vf, A, LEN_AB_FIN)     # A ^= B O -> 0
        xor_gf_inverse(b, c, lam, bl.field)       # lam = 1/c
        rescale(vf, c, lam)                       # ring 1: B -> vf
        for i in range(1, HALF_EU):
            bl.mul(lam, Ew[i], vg[i])             # vg_i = lam E_i
            extra[0] += 1
    for w in sig[1:]:
        _apply_ops(b, w, ops, inverse=True)
    # review P3-D: ``muls`` counts every multiply (model: 166 forward, 183 reverse);
    # ``toeplitz_muls`` the P(19) + R(19) part only (147)
    return dict(B=vf, A=A, c=c, lam=lam, vg=vg, muls=tz.muls + extra[0], toeplitz_muls=tz.muls)


LEN_AB_FIN = 19


def finalize_circuit(reverse: bool = False, R: int = RING, nextra: int = 1) -> Built:
    bl = _Builder(DqiParams(**ROUND4))
    b = bl.b
    sig = [b.create_quantum_register(D, name=f"sig{i}") for i in range(36)]
    ring1 = [b.create_quantum_register(D, name=f"r1_{s}") for s in range(R)]
    ring2 = [b.create_quantum_register(D, name=f"r2_{s}") for s in range(R)]
    Y = [b.create_quantum_register(D, name=f"Y{k}") for k in range(nextra)]
    regs = {f"sig{i}": sig[i] for i in range(36)}
    regs.update({f"r1_{s}": ring1[s] for s in range(R)})
    regs.update({f"r2_{s}": ring2[s] for s in range(R)})
    regs.update({f"Y{k}": Y[k] for k in range(nextra)})
    m = finalize_apply(bl, sig, ring1, ring2, Y, reverse)
    c = b.finish_circuit()
    named = sum(len(x) for x in regs.values())
    bt = Built(c, regs, dict(regs), named, int(c.operation_statistics().num_toffoli_like),
               int(c.num_qubits) - named - sum(len(x) for x in bl.S))
    bt.muls = m["muls"]
    bt.toeplitz_muls = m["toeplitz_muls"]
    return bt


def finalize_shots(n: int, seed: int, probs=None) -> dict:
    """Prototype finalize inputs/outputs for ``n`` sampled shots (clean BM, no Euclid or finalize
    failure class): the Euclid end snapshot, sigma^, Lam_0, A, B."""

    from vqcc.dqi_gu_proto import highest, polymul_trunc, series_div
    one: dict = {}
    snap, good, eu = euclid_shots(n, seed, probs, extra=one)   # review P3-C: one pass
    g, sh, E, O = one["g"], one["sh"], one["E"], one["O"]
    c, lamb = eu["c"], eu["lam"]
    Ep = np.zeros_like(eu["vg"]); Ep[:, :18] = E
    good = good & (g.mul(c, lamb) == 1) & ~(eu["vg"] != g.mul(lamb[:, None], Ep)).any(axis=1)
    good &= (highest(eu["vf"]) < LEN_AB_FIN) & (highest(eu["uf"]) < LEN_AB_FIN)
    B = g.mul(lamb[:, None], eu["vf"][:, :LEN_AB_FIN])
    A = series_div(g, polymul_trunc(g, B, O, LEN_AB_FIN), E, LEN_AB_FIN)
    return dict(g=g, snap=snap[-1], snap0=snap[0], good=good, sh=sh, lam0=one["lam0"], A=A, B=B, c=c,
                lam=lamb, sampled=n)


def check_seed(d: dict, seed: int = 1, R: int = RING) -> dict:
    """Euclid seed from sigma^ (word 0 = Lam_0) must give the prototype's round-0 rings; the same
    (self-inverse) circuit from there must clear the rings again."""

    sel = np.flatnonzero(d["good"])
    s0 = {k: v[sel] for k, v in d["snap0"].items()}
    want, bad = ring_inputs(s0, 0, R)
    want.pop("stack"), want.pop("delta")
    N = len(sel)
    sigv = {f"sig{i}": d["sh"][sel, i] for i in range(1, 36)}
    sigv["sig0"] = d["lam0"][sel]
    zero = {k: np.zeros(N, np.int64) for k in want}
    bt = euclid_seed_circuit(R)
    out = dict(shots=N, collisions=int(bad.sum()), toffoli=bt.toffoli, transient=bt.transient)
    for name, src, dst in (("fwd", zero, want), ("rev", want, zero)):
        inp = dict(sigv)
        inp.update(src)
        o, dirty, phase = simulate(bt, inp, N, seed)
        wrong = np.zeros(N, bool)
        for k, v in list(dst.items()) + list(sigv.items()):
            wrong |= o[k] != v
        out[name] = dict(wrong=int(wrong.sum()), dirty=int(dirty.sum()), phase=int(phase.sum()))
    return out


def check_finalize(d: dict, seed: int = 1, R: int = RING) -> dict:
    """Forward finalize from the prototype's Euclid end state must give (B in ring 1, c, A in ring
    2 slots 1..18 + Y0); the reverse from there must give the Euclid end state back; sigma^ and
    Lam_0 (word 0) unchanged; ancillas |0>, no phase."""

    sel = np.flatnonzero(d["good"])
    snap = {k: v[sel] for k, v in d["snap"].items()}
    a, bad = ring_inputs(snap, 35, R)
    keep = ~bad
    sel = sel[keep]
    a = {k: v[keep] for k, v in a.items()}
    a.pop("stack"), a.pop("delta")
    N = len(sel)
    sigv = {f"sig{i}": d["sh"][sel, i] for i in range(1, 36)}
    sigv["sig0"] = d["lam0"][sel]
    a.update(sigv)
    a["Y0"] = np.zeros(N, np.int64)
    fin = dict(sigv)
    fin.update({f"r1_{s}": np.zeros(N, np.int64) for s in range(R)})
    fin.update({f"r2_{s}": np.zeros(N, np.int64) for s in range(R)})
    for e in range(LEN_AB_FIN):
        fin[f"r1_{(35 - 1 - e) % R}"] = d["B"][sel, e]
    fin["r2_0"] = d["c"][sel]
    for i in range(R - 1):
        fin[f"r2_{i + 1}"] = d["A"][sel, i]
    fin["Y0"] = d["A"][sel, R - 1]
    out = dict(shots=N, collisions=int(bad.sum()))
    for name, rev, src, dst in (("fwd", False, a, fin), ("rev", True, fin, a)):
        bt = finalize_circuit(rev, R)
        o, dirty, phase = simulate(bt, src, N, seed)
        wrong = np.zeros(N, bool)
        for k, v in dst.items():
            wrong |= o[k] != v
        out[name] = dict(toffoli=bt.toffoli, muls=bt.muls, toeplitz_muls=bt.toeplitz_muls,
                         transient=bt.transient,
                         wrong=int(wrong.sum()), dirty=int(dirty.sum()), phase=int(phase.sum()))
    return out
