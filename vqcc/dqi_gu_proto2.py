"""Classical, vectorised prototype of the gu2 Euclid: padded, normal-orientation, fixed schedule.

Original design (``docs/dqi-gu-design.md``, section "gu2"); only the prose/math of Gu, Kemeny,
Yelin, Lukin (arXiv:2610.22367, SI I.1) was used.  It replaces gu1's reversed-domain Euclid,
whose data-dependent reversal (prep barrels, normalise) and finalize (rotate back, product +
division by an arbitrary F, scale) cost about 17.5k Toffoli per direction.

Pipeline per shot (syndromes S_0..S_69 of <= 35 errors):

1. slot-free BM (round-4), ``sigma = Lam / Lam_0`` (sigma_0 = 1), nu = deg sigma.
2. PAD: ``sigma^ = sigma * h_j`` with ``j = 17 - nu // 2`` and ``h_j = prod_{i: bit i of j} H_i``,
   ``H_i`` = product of ``2^i`` distinct irreducible quadratics ``z^2 + z + b`` (Tr b = 1), each
   scaled so ``H_i(0) = 1``.  ``h_j`` has no root in GF(4096), is squarefree and coprime to
   sigma, so sigma^ has exactly the roots of sigma in F*, ``deg sigma^ = 34 + (nu mod 2)``,
   ``sigma^_0 = 1``.  In the circuit: five controlled in-place unit-triangular Toeplitz maps
   (classical H_i), controlled on the bits of j (from the BM length register).
3. evaluator over 70 words with sigma^: ``Omega^ = sigma^ S mod z^70 = h_j Omega`` (deg <= 34), so
   words 35..69 are still zero; Forney: ``e = Omega^(b) / sigma^'(b)`` at every root b.
4. ``sigma^ = E^2 + z O^2``; ``E_0 = 1`` always and ``max(deg E, deg O) = 17`` always.
5. Euclid: N = 35 low-end divsteps on (f, g) = (E, O) in NORMAL orientation -- no reversal, no
   rotation, no freeze, every round shifts.  Only the O-column (vf, vg) is tracked (rings: g/vf
   and f/vg), ``alpha = g0 * vg0`` (invariant ``f0 * vg0 = 1``), ``M = w ? 1/alpha : alpha``
   (readable inverse + 2 word cswaps), push stack for retain rounds.  The validation-only
   E-column (uf, ug) is carried here to check the finalize.
6. After N rounds: g = 0, f = c (a constant), ``uf E + vf O = z^35 c``; the untracked column is
   ``(ug, vg) = lam (O, E)`` with ``lam = 1/c`` (determinant z^35), so ``vg0 = lam`` and the
   garbage ``vg_i = lam E_i`` is erased by MBU against sigma^ (bilinear, Clifford fix-up).
7. finalize: ``B = lam vf`` (19 muls, MBU erase of vf against c), ``A = B O / E mod z^19``
   (out-of-place lower-Toeplitz product P(19) + in-place unit-triangular solve R(19)); exact
   because deg uf <= 18 and z^35 vanishes mod z^19.  ``A E + B O = z^35``.
8. scan: ``Psi = B^2 + z A^2`` satisfies ``Psi(b) = b^70 / sigma^'(b)`` at every root b, so the
   phase is ``Tr(nu_j b^-70 Omega^(b) Psi(b))``: the factor b^-70 is a per-position constant.

Every identity a measurement-based erasure relies on is checked per shot (see ``run``).
"""

from __future__ import annotations

import dataclasses
import numpy as np

from vqcc.dqi_decoder_model import Field
from vqcc.dqi_gu_proto import GF, evaluate, highest, polymul_trunc, series_div
from vqcc.dqi_slotfree_batch import decode_ok, forward
from vqcc.dqi_slotfree_model import SlotFreeOptions

T = 35
HALF = 18          # words of E, O
NROUNDS = 35
LEN_AB = 19        # words of A, B (degree <= 18)
PADBITS = 5        # j = 17 - nu//2 <= 17


@dataclasses.dataclass(frozen=True)
class Euclid2Options:
    rounds: int = NROUNDS
    depth: int = 1             # push-stack entries
    dbits: int = 4             # signed delta register; gu5 (review P3-3): aligned with the gate
                               # build (``vqcc.dqi_gu_gates.DBITS_EU`` = 4).  gu2/gu3 rates used 3
                               # bits, so their ``dwrap`` counts were conservative (|delta| <= 3 seen)
    check_vdeg: bool = True    # gu5 (review P3-1): assert the virtual-degree invariants every round
    slack: int = 0             # mul-window slack over the generic extents (f, vf)
    swap: str = "ring"         # "ring": swap all R slot pairs of the two rings (no swap window);
                               # "window": gu1-style rem/cof swap windows (checked with slack)
    ring: int = 19             # words per ring (g/vf and f/vg); per-shot occupancy is checked
    topmask: bool = True       # gu3: on even rounds 2..32 the top f read (e = fw) is masked by
                               # (post-swap delta >= 0); see ``topmask_round``


def windows2(r: int, slack: int) -> dict:
    """Static per-round windows (highest word index touched) of round r, generic extent + slack.

    Generic extents measured on 4e5 shots (``scripts/dqi_gu_rates.py --proto 2``), the m = 17
    profile of gu1: update source f 17 - ceil(r/2), cofactor update source vf floor(r/2) + 1
    (vf_0 is live on swap rounds), remainder swap 17 - floor(r/2), cofactor swap floor(r/2) + 1."""

    return {"f": min(17, 17 - (r + 1) // 2 + slack), "vf": min(LEN_AB, r // 2 + slack),
            "rem": min(17, 17 - r // 2 + slack), "cof": min(LEN_AB, r // 2 + 1 + slack)}


def topmask_round(r: int, slack: int = 0) -> bool:
    """gu3 (found by the gate-level build): with static windows a ring of 19 words is one slot
    short on even rounds.  The f window (0..fw, fw = 17 - r/2) and vg's extent (up to r/2 + 1)
    need 20 slots, so ring-2 slot fw holds either f_fw or vg_(18-fw) (never both: per-shot
    occupancy <= 19).  Reading it as f_fw adds M * vg_(18-fw) to g_fw (3.9e-3 of shots).  The
    mirror case: ring-1 slot r-1-vfw (vfw = r/2) holds vf_vfw or g_(18-vfw) (2.1e-3 of shots).
    Measured on 640k even-round updates: the post-swap delta is 0 whenever f_fw or vf_vfw is
    nonzero, and -2 whenever the slot holds the other polynomial, so both top multiplies are
    masked by (post-swap delta >= 0) (``vqcc.dqi_gu_gates``: 2 x 12 Toffoli for the masked M,
    1 for the retain bit).  Any read that still hits the other polynomial is ``ring_read``."""

    fw = min(17, 17 - (r + 1) // 2 + slack)
    return r % 2 == 0 and r >= 2 and fw >= 1


def vdeg_bounds(r: int, delta: np.ndarray) -> dict:
    """gu5 (review P3-1, proved in ``docs/dqi-gu-design.md`` "gu5"): virtual-degree bounds at the
    start of round r (delta = the register before the swap), and equally after the swap with the
    post-swap delta.  r + delta is always even.

        deg f  <= (34 - r + delta) / 2      deg g  <= (34 - r - delta) / 2
        deg vf <= (r + delta) / 2           deg vg <= (r - delta) / 2

    (a negative bound means the polynomial is 0: highest() == -1)."""

    return dict(f=np.maximum((34 - r + delta) // 2, -1), g=np.maximum((34 - r - delta) // 2, -1),
                vf=np.maximum((r + delta) // 2, -1), vg=np.maximum((r - delta) // 2, -1))


def _assert_vdeg(r, delta, f_, g_, vf, vg):
    bd = vdeg_bounds(r, delta)
    bad = ((r + delta) % 2 != 0)
    for k, arr in (("f", f_), ("g", g_), ("vf", vf), ("vg", vg)):
        bad |= highest(arr) > bd[k]
    assert not bad.any(), f"virtual-degree invariant violated at round {r} on {int(bad.sum())} shots"


def trace(g: GF, a: np.ndarray) -> np.ndarray:
    t = a.copy()
    x = a.copy()
    for _ in range(11):
        x = g.sq(x)
        t ^= x
    return t


def pad_polys(g: GF) -> list[np.ndarray]:
    """H_0..H_4 (low degree first, H_i(0) = 1), H_i = prod of 2^i distinct normalised irreducible
    quadratics (z^2 + z + b)/b with Tr(b) = 1; deg H_i = 2^(i+1).  Deterministic (smallest b)."""

    cand = np.arange(1, g.order + 1, dtype=np.int64)
    bs = cand[trace(g, cand) == 1][: 2 ** PADBITS - 1].tolist()
    out = []
    k = 0
    for i in range(PADBITS):
        poly = np.array([1], dtype=np.int64)
        for _ in range(2 ** i):
            b = bs[k]
            k += 1
            binv = int(g.inv(np.array([b]))[0])
            q = np.array([1, binv, binv], dtype=np.int64)          # (b + z + z^2) / b
            res = np.zeros(len(poly) + 2, dtype=np.int64)
            for a_i, a in enumerate(poly.tolist()):
                if a:
                    res[a_i:a_i + 3] ^= g.mul(np.full(3, a), q)
            poly = res
        out.append(poly)
    return out


def pad(g: GF, sig: np.ndarray, nu: np.ndarray, H: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """sigma^ = sigma * h_j (36 words), j = 17 - nu // 2.  Returns (sigma^, j)."""

    j = 17 - nu // 2
    out = sig.copy()
    for i, Hi in enumerate(H):
        bit = ((j >> i) & 1).astype(bool)
        if not bit.any():
            continue
        prod = polymul_trunc(g, out, Hi[None, :].repeat(len(out), 0), 2 * T + 2)
        assert not prod[bit][:, T + 1:].any(), "pad overflow"
        out = np.where(bit[:, None], prod[:, :T + 1], out)
    return out, j


def euclid2(g: GF, E: np.ndarray, O: np.ndarray, o: Euclid2Options, rec: dict | None = None,
            hook=None, snap: list | None = None) -> dict:
    """Normal-orientation divsteps on (E, O), N rounds, every round shifts.  ``hook(r, stage,
    f, g, vf, vg)`` (optional) sees the state after the swap ("swap"), after the update
    ("update") and after the shift ("shift") of every round.  ``snap`` (optional list) receives
    the full register state ``dict(f, g, vf, vg, delta, stack)`` at the start of every round and
    after the last one (``rounds + 1`` entries; the gate-level round checks of gu3 use it)."""

    Ns = E.shape[0]
    W = 40
    f_ = np.zeros((Ns, W), np.int64)
    g_ = np.zeros((Ns, W), np.int64)
    f_[:, :HALF] = E
    g_[:, :HALF] = O
    uf = np.zeros((Ns, W), np.int64); ug = uf.copy(); vf = uf.copy(); vg = uf.copy()
    uf[:, 0] = 1
    vg[:, 0] = 1
    delta = np.zeros(Ns, np.int64)
    lo, hi = -(1 << (o.dbits - 1)), (1 << (o.dbits - 1)) - 1
    stack = np.zeros((Ns, o.depth), np.int64)
    bad = {k: np.zeros(Ns, bool) for k in
           ("inv_fail", "g0_mbu", "alpha_mbu", "w_mbu", "dwrap", "win_exceed", "ring_overlap",
            "ring_read")}
    nzpush = np.zeros(Ns, np.int64)
    term = np.full(Ns, -1)
    ext = {k: np.full(o.rounds, -1) for k in
           ("f", "vf", "rem", "cof", "ring1", "ring2", "cross", "g_after", "vf_after", "f_after",
                     "vg_after")}
    dmax = 0
    def _snap():
        if snap is not None:
            snap.append(dict(f=f_.copy(), g=g_.copy(), vf=vf.copy(), vg=vg.copy(),
                             delta=delta.copy(), stack=stack.copy()))

    for r in range(o.rounds):
        _snap()
        if o.check_vdeg:
            _assert_vdeg(r, delta, f_, g_, vf, vg)
        live = (g_ != 0).any(axis=1)
        term = np.where((term < 0) & ~live, r, term)
        alpha = g.mul(g_[:, 0], vg[:, 0])
        bad["inv_fail"] |= alpha != g.mul(g_[:, 0], g.inv(f_[:, 0]))      # f0 * vg0 == 1
        bad["dwrap"] |= (delta < lo) | (delta > hi)
        s = delta < 0                                                     # sign bit
        w = (alpha != 0) & ~s
        M = np.where(w, g.inv(alpha), alpha)
        wd = windows2(r, o.slack)
        hf, hg, hvf, hvg = highest(f_), highest(g_), highest(vf), highest(vg)
        ext["rem"][r] = max(ext["rem"][r], int(np.where(w, np.maximum(hf, hg), -1).max()))
        ext["cof"][r] = max(ext["cof"][r], int(np.where(w, np.maximum(hvf, hvg), -1).max()))
        if o.swap == "window":
            bad["win_exceed"] |= w & (np.maximum(hf, hg) > wd["rem"])
            bad["win_exceed"] |= w & (np.maximum(hvf, hvg) > wd["cof"])
        bad["ring_overlap"] |= (hg + 1 + hvf + 1 > o.ring) | (hf + 1 + hvg + 1 > o.ring)
        for a, b in ((f_, g_), (uf, ug), (vf, vg)):
            t_ = np.where(w[:, None], a, b)
            a[:] = np.where(w[:, None], b, a)
            b[:] = t_
        delta = np.where(w, -delta, delta)
        if o.check_vdeg:
            _assert_vdeg(r, delta, f_, g_, vf, vg)             # same bounds with delta_post
        if hook is not None:
            hook(r, "swap", f_, g_, vf, vg)
        nz = M != 0
        # static-window reads on the rings (ring 2 slot e = f_e or vg_(R-1-e); ring 1 slot
        # r-1-e = vf_e or g_(R-1-e)): a read slot must not hold the other polynomial
        R_ = o.ring
        rr = np.zeros(Ns, bool)
        masked = o.topmask and topmask_round(r, o.slack)
        for e in range(1, wd["f"] + 1):
            other = vg[:, R_ - 1 - e] if 0 <= R_ - 1 - e < W else 0
            if masked and e == wd["f"]:
                use = delta >= 0
                rr |= ~use & (f_[:, e] != 0)                 # masked away a real f_fw
                rr |= use & (f_[:, e] == 0) & (other != 0)
            else:
                rr |= (f_[:, e] == 0) & (other != 0)
        for e in range(0, wd["vf"] + 1):
            other = g_[:, R_ - 1 - e] if 0 <= R_ - 1 - e < W else 0
            if masked and e == wd["vf"]:
                use = delta >= 0
                rr |= ~use & (vf[:, e] != 0)
                rr |= use & (vf[:, e] == 0) & (other != 0)
            else:
                rr |= (vf[:, e] == 0) & (other != 0)
        bad["ring_read"] |= nz & rr
        hf, hvf = highest(f_), highest(vf)
        ext["f"][r] = max(ext["f"][r], int(np.where(nz, hf, -1).max()))
        ext["vf"][r] = max(ext["vf"][r], int(np.where(nz, hvf, -1).max()))
        bad["win_exceed"] |= nz & (hf > wd["f"])
        bad["win_exceed"] |= nz & (hvf > wd["vf"])
        # per-shot ring collision margins at the update (cross writes g<-f into ring1, vg<-vf into
        # ring2) and the delta range seen by any round
        cross = np.where(nz, hf + 1 + hvf + 1, 0)
        bad["ring_overlap"] |= cross > o.ring
        ext["cross"][r] = max(ext["cross"][r], int(cross.max()))
        dmax = max(dmax, int(np.abs(delta).max()))
        g0_before = g_[:, 0].copy()
        g_ ^= g.mul(M[:, None], f_)
        ug ^= g.mul(M[:, None], uf)
        vg ^= g.mul(M[:, None], vf)
        bad["g0_mbu"] |= (g_[:, 0] != 0) | (g0_before != g.mul(M, f_[:, 0]))
        if hook is not None:
            hook(r, "update", f_, g_, vf, vg)
        nzpush += s & (alpha != 0)
        A = alpha.copy()
        rolled = np.roll(stack, 1, axis=1)
        stack = np.where(s[:, None], rolled, stack)
        old = stack[:, 0].copy()
        stack[:, 0] = np.where(s, A, old)
        A = np.where(s, old, A)
        bad["alpha_mbu"] |= A != g.mul(f_[:, 0], vf[:, 0])               # alpha == f0 * vf0
        bad["w_mbu"] |= w != (vf[:, 0] != 0)                              # w == (vf0 != 0)
        delta = delta + 1
        g_ = np.concatenate([g_[:, 1:], np.zeros((Ns, 1), np.int64)], axis=1)
        uf = np.roll(uf, 1, axis=1)
        vf = np.roll(vf, 1, axis=1)
        if hook is not None:
            hook(r + 1, "shift", f_, g_, vf, vg)
        # ring occupancy after the shift: ring1 = g (ascending) + vf (descending), ring2 = f + vg
        hg, hvf, hf, hvg = highest(g_), highest(vf), highest(f_), highest(vg)
        for k, v in (("g_after", hg), ("vf_after", hvf), ("f_after", hf), ("vg_after", hvg)):
            ext[k][r] = max(ext[k][r], int(v.max()))
        bad["ring_overlap"] |= (hg + 1 + hvf + 1 > o.ring) | (hf + 1 + hvg + 1 > o.ring)
        ext["ring1"][r] = max(ext["ring1"][r], int((hg + 1 + hvf + 1).max()))
        ext["ring2"][r] = max(ext["ring2"][r], int((hf + 1 + hvg + 1).max()))
    _snap()
    if o.check_vdeg:
        _assert_vdeg(o.rounds, delta, f_, g_, vf, vg)
    live = (g_ != 0).any(axis=1)
    term = np.where((term < 0) & ~live, o.rounds, term)
    not_done = live | (f_[:, 1:] != 0).any(axis=1)
    c = f_[:, 0]
    lam = vg[:, 0]
    if rec is not None:
        for k, v in ext.items():
            rec[k] = np.maximum(np.array(rec.get(k, v)), v).tolist()
        rec["term_hist"] = (np.array(rec.get("term_hist", [0] * 40)) +
                            np.bincount(np.clip(term, 0, 39), minlength=40)).tolist()
        rec["nzpush_hist"] = (np.array(rec.get("nzpush_hist", [0] * 6)) +
                              np.bincount(np.clip(nzpush, 0, 5), minlength=6)).tolist()
        rec["max_abs_delta"] = max(rec.get("max_abs_delta", 0), dmax)
    return dict(c=c, lam=lam, uf=uf, vf=vf, ug=ug, vg=vg, not_done=not_done, nzpush=nzpush,
                stack_overflow=nzpush > o.depth, term=term, **bad)


def run(f: Field, S, pos, w, val, eo: Euclid2Options = Euclid2Options(),
        bo: SlotFreeOptions = SlotFreeOptions(), rec: dict | None = None, root_check: int = 64):
    """Whole pipeline.  Returns per-shot bool arrays, one per failure class (``FAIL_CLASSES``)."""

    g = GF(f)
    N = S.shape[0]
    res = forward(f, S, bo)
    bm_dirty = res["dirty"]
    bm_ok = decode_ok(f, res["lam"], pos, w)
    bm_fail = bm_dirty | ~bm_ok
    lam = res["lam"]
    lam0 = lam[:, 0]
    sig = g.mul(lam, g.inv(np.where(lam0 != 0, lam0, 1))[:, None])
    nu = highest(sig)
    H = pad_polys(g)
    sh, j = pad(g, sig, nu, H)
    nuh = highest(sh)
    pad_bad = (sh[:, 0] != 1) | ((nuh != 34) & (nuh != 35))
    # evaluator with sigma^
    Wd = polymul_trunc(g, sh, S, 70)
    upper_zero = (Wd[:, T:] == 0).all(axis=1)
    omega = Wd[:, :T]
    E = g.sqrt(sh[:, 0::2])
    O = g.sqrt(sh[:, 1::2])
    eu = euclid2(g, E, O, eo, rec)
    c, lamb = eu["c"], eu["lam"]
    # finalize identities
    lam_bad = g.mul(c, lamb) != 1                                         # vg0 == 1/c
    Ep = np.zeros_like(eu["vg"]); Ep[:, :HALF] = E
    Op = np.zeros_like(eu["ug"]); Op[:, :HALF] = O
    vg_bad = (eu["vg"] != g.mul(lamb[:, None], Ep)).any(axis=1)           # MBU of vg vs sigma^
    ug_bad = (eu["ug"] != g.mul(lamb[:, None], Op)).any(axis=1)           # (validation only)
    deg_bad = (highest(eu["vf"]) >= LEN_AB) | (highest(eu["uf"]) >= LEN_AB)
    B = g.mul(lamb[:, None], eu["vf"][:, :LEN_AB])                        # scale (MBU vs c)
    vscale_bad = (eu["vf"][:, :LEN_AB] != g.mul(c[:, None], B)).any(axis=1)
    X = polymul_trunc(g, B, O, LEN_AB)
    A = series_div(g, X, E, LEN_AB)                                       # unit: E0 == 1
    recon_bad = (A != g.mul(lamb[:, None], eu["uf"][:, :LEN_AB])).any(axis=1)
    lhs = polymul_trunc(g, A, E, 2 * LEN_AB + 2) ^ polymul_trunc(g, B, O, 2 * LEN_AB + 2)
    tgt = np.zeros_like(lhs); tgt[:, NROUNDS] = 1
    bez_bad = (lhs != tgt).any(axis=1)
    # scan values at the true error positions
    Psi = np.zeros((N, 2 * LEN_AB + 1), np.int64)
    Psi[:, 0::2][:, :LEN_AB] = g.sq(B)
    Psi[:, 1::2][:, :LEN_AB] = g.sq(A)
    live = pos >= 0
    beta = g.pow_alpha(-np.where(live, pos, 0))
    shd = np.zeros_like(sh)
    shd[:, :-1] = np.where(np.arange(1, T + 1) % 2 == 1, sh[:, 1:], 0)    # formal derivative
    ev = g.mul(g.mul(evaluate(g, omega, beta), evaluate(g, Psi, beta)), g.pow_alpha(70 * np.where(live, pos, 0)))
    val_bad = ~np.where(live, ev == val, True).all(axis=1)
    forney_bad = ~np.where(live, g.mul(evaluate(g, shd, beta), g.mul(evaluate(g, Psi, beta), g.pow_alpha(70 * np.where(live, pos, 0)))) == 1, True).all(axis=1)
    # no spurious roots of sigma^ in F* (h_j has none): full check on a subsample.  gu5 (review
    # P3-5): this class is PROVABLY empty on bm_ok shots -- every root of sigma^ = sigma h_j in F*
    # is a root of sigma (h_j is a product of irreducible quadratics, so it has no root in
    # GF(4096)), and sigma is the true locator -- so the 64-shot subsample is a smoke test of the
    # code, not a sampled bound on a rate.
    spurious = np.zeros(N, bool)
    if root_check:
        k = min(root_check, N)
        xs = g.pow_alpha(np.arange(g.order))[None, :].repeat(k, 0)
        zs = evaluate(g, sh[:k], xs) == 0
        nroots = zs.sum(axis=1)
        spurious[:k] = nroots != np.where(bm_fail[:k], nroots, w[:k])
    gate = ~bm_fail
    errs = w > 0
    out = dict(bm_dirty=bm_dirty, bm_wrong=~bm_dirty & ~bm_ok,
               pad_bad=gate & pad_bad, upper_nonzero=gate & ~upper_zero,
               eu_not_done=gate & eu["not_done"], stack_overflow=gate & eu["stack_overflow"],
               win_exceed=gate & eu["win_exceed"], ring_overlap=gate & eu["ring_overlap"],
               ring_read=gate & eu["ring_read"],
               dwrap=gate & eu["dwrap"],
               inv_fail=gate & eu["inv_fail"], g0_mbu=gate & eu["g0_mbu"],
               alpha_mbu=gate & eu["alpha_mbu"], w_mbu=gate & eu["w_mbu"],
               lam_bad=gate & lam_bad, vg_bad=gate & vg_bad, ug_bad=gate & ug_bad,
               deg_bad=gate & deg_bad, vscale_bad=gate & vscale_bad, recon_bad=gate & recon_bad,
               bez_bad=gate & bez_bad, val_bad=gate & errs & val_bad, forney_bad=gate & errs & forney_bad,
               spurious_root=gate & spurious)
    return out


FAIL_CLASSES = ("bm_dirty", "bm_wrong", "pad_bad", "upper_nonzero", "eu_not_done", "stack_overflow",
                "win_exceed", "ring_overlap", "ring_read", "dwrap", "inv_fail", "g0_mbu", "alpha_mbu", "w_mbu", "lam_bad",
                "vg_bad", "ug_bad", "deg_bad", "vscale_bad", "recon_bad", "bez_bad", "val_bad",
                "forney_bad", "spurious_root")


# ------------------------------------------------------------------ streamed Toeplitz arithmetic
#
# The finalize's product B*O mod z^19 and the solve by E (and the evaluator) are lower-triangular
# Toeplitz operations.  Split n = a + b (a = ceil n/2): the two diagonal blocks recurse and the
# off-diagonal b x a block is a MIDDLE PRODUCT y_j = sum_i h_(a+j-i) x_i, whose trilinear form is
# that of an a x b polynomial product, so it has a rank-(a+b-1) decomposition (evaluation at
# a+b-1 distinct field points; Tellegen).  In the circuit each rank-1 term is streamed: the
# linear forms hk = <l_k, h> and xk = X(P_k) are formed in place (CNOT networks on one h word and
# one x word, undone afterwards), p = hk * xk is one 42-T multiply into a scratch word,
# y += P_k^j p is linear (CNOTs), and p is erased by MBU (bilinear in hk, xk: Clifford fix-up).
# Transient: one scratch word + the multiply ancilla.  Counts: product P(n) = P(a)+P(b)+n-1,
# P(1) = 1; unit solve R(n) = R(a)+R(b)+n-1, R(1) = 0.  These functions are the classical
# reference of exactly that sequence and count the quantum x quantum multiplies.


def _gf_matmul(g: GF, A: np.ndarray, C: np.ndarray) -> np.ndarray:
    """A [N, m] (data) times C [m, p] (constants) over GF(4096)."""

    out = np.zeros((A.shape[0], C.shape[1]), np.int64)
    for i in range(C.shape[0]):
        out ^= g.mul(A[:, i:i + 1], C[i][None, :])
    return out


def _gf_solve_const(g: GF, V: np.ndarray) -> np.ndarray:
    """Inverse of a constant square matrix over GF(4096) (Gauss-Jordan)."""

    n = V.shape[0]
    M = np.concatenate([V.copy(), np.eye(n, dtype=np.int64)], axis=1)
    for c in range(n):
        piv = next(r for r in range(c, n) if M[r, c] != 0)
        M[[c, piv]] = M[[piv, c]]
        M[c] = g.mul(M[c], g.inv(np.array(M[c, c])))
        for r in range(n):
            if r != c and M[r, c] != 0:
                M[r] ^= g.mul(np.full(2 * n, M[r, c]), M[c])
    return M[:, n:]


_MP_CACHE: dict = {}


def _mp_consts(g: GF, a: int, b: int):
    key = (a, b)
    if key not in _MP_CACHE:
        n1 = a + b - 1
        pts = g.pow_alpha(np.arange(n1))                     # distinct nonzero points
        e = np.arange(n1)
        V = g.pow_alpha((g.tb.log[pts][:, None] * e[None, :]))  # V[k, e] = P_k^e
        L = _gf_solve_const(g, V)                            # coefficients = L @ values
        Xev = g.pow_alpha(g.tb.log[pts][None, :] * (a - 1 - np.arange(a))[:, None])  # [a, n1]
        Yev = g.pow_alpha(g.tb.log[pts][:, None] * np.arange(b)[None, :])            # [n1, b]
        _MP_CACHE[key] = (L, Xev, Yev)
    return _MP_CACHE[key]


def middle_product(g: GF, h: np.ndarray, x: np.ndarray, a: int, b: int, counter: list) -> np.ndarray:
    """y_j = sum_{i<a} h_(a+j-i) x_i (j < b), h[:, k] = h_k (k = 1..a+b-1), via a+b-1 products."""

    if a == 0 or b == 0:
        return np.zeros((x.shape[0], b), np.int64)
    L, Xev, Yev = _mp_consts(g, a, b)
    hk = _gf_matmul(g, h[:, 1:a + b], L)      # <l_k, h>   (linear)
    xk = _gf_matmul(g, x[:, :a], Xev)         # X(P_k)     (linear)
    p = g.mul(hk, xk)                         # the only data x data products
    counter[0] += a + b - 1
    return _gf_matmul(g, p, Yev)              # y += P_k^j p  (linear)


def lower_apply(g: GF, h: np.ndarray, x: np.ndarray, n: int, counter: list) -> np.ndarray:
    """(h * x) mod z^n, out of place (h, x: [N, >= n] low first)."""

    if n == 1:
        counter[0] += 1
        return g.mul(h[:, :1], x[:, :1])
    a, b = (n + 1) // 2, n // 2
    lo = lower_apply(g, h, x[:, :a], a, counter)
    hi = lower_apply(g, h, x[:, a:n], b, counter)
    hi ^= middle_product(g, h[:, :n], x[:, :a], a, b, counter)
    return np.concatenate([lo, hi], axis=1)


def lower_solve_unit(g: GF, h: np.ndarray, X: np.ndarray, n: int, counter: list) -> np.ndarray:
    """u with (h * u) mod z^n == X, h_0 == 1, in place (recursive)."""

    if n == 1:
        return X[:, :1].copy()
    a, b = (n + 1) // 2, n // 2
    lo = lower_solve_unit(g, h, X[:, :a], a, counter)
    rhs = X[:, a:n] ^ middle_product(g, h[:, :n], lo, a, b, counter)
    hi = lower_solve_unit(g, h, rhs, b, counter)
    return np.concatenate([lo, hi], axis=1)
