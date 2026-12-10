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
                       p: DqiParams = DqiParams(**ROUND4)) -> Built:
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
    for r in range(r_hi, r_lo - 1, -1):
        bt = [bt[(k + 1) % W] for k in range(W)]
        bl.sf_round(r, lam, bt, dreg, stack, False, rev_trick=rev_trick)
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


def check_bm_reverse(S_rows, states, r_hi: int, r_lo: int, rev_trick: bool = True, seed: int = 1) -> dict:
    """Run reverse rounds r_hi..r_lo from the model state after round r_hi; compare with the
    model state before round r_lo.  Shots must be clean (states not None)."""

    bt = bm_reverse_circuit(r_hi, r_lo, rev_trick)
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


def euclid_shots(n: int, seed: int, probs=None):
    """Prototype Euclid inputs for ``n`` sampled shots: (snap list, ok mask, euclid result).
    ``ok``: BM clean and correct and no Euclid failure class (the shots the circuit must get
    right)."""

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

def pad_map_circuit(H: list[int], words: int = 36) -> Built:
    """sigma <- sigma * H mod z^words if ctrl, in place (H_0 = 1, classical H): t descending,
    l_t = sum_{k >= 1} H_k sigma_(t-k) formed in a scratch word by constant multiplies (linear:
    CNOT networks, applied in place on each source word and undone), sigma_t ^= ctrl * l_t (12
    Toffoli), scratch unformed.  Lower words are still original when word t is updated."""

    bl = _Builder(DqiParams(**ROUND4))
    b, field = bl.b, bl.field
    sig = [b.create_quantum_register(D, name=f"sig{i}") for i in range(words)]
    ctrl = b.create_quantum_register(1, name="ctrl")
    regs = {f"sig{i}": sig[i] for i in range(words)}
    regs["ctrl"] = ctrl
    scratch = bl.alloc(D)

    def form(t):
        for k in range(1, min(t, len(H) - 1) + 1):
            c = int(H[k])
            if c == 0:
                continue
            src = sig[t - k]
            b.gf2_imul(c, target=src, field=field)
            for q in range(D):
                b.cx(src[q], scratch[q])
            b.gf2_imul(field.invert(c), target=src, field=field)

    for t in range(words - 1, 0, -1):
        form(t)
        for q in range(D):
            b.ccx(ctrl[0], scratch[q], sig[t][q])
        form(t)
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
        hw = list(h[1:a + b_])
        xw = list(x[:a])
        for k in range(a + b_ - 1):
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
