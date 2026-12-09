"""Classical, vectorised (numpy, many shots) functional prototype of a Gu-style dqi decoder.

Original design (see ``docs/dqi-gu-design.md``); only the prose/math of Gu, Kemeny, Yelin, Lukin
(arXiv:2610.22367, SI I.1) was used.  Pipeline per shot (syndromes S_0..S_69 of <= 35 errors):

1. slot-free BM, round-4 options (:mod:`vqcc.dqi_slotfree_batch`): locator ``Lam`` (scaled).
2. normalise: ``sigma = Lam / Lam_0`` (sigma_0 = 1).
3. evaluator in place over all 70 syndrome words: ``W = sigma * S mod z^70``; words 0..34 hold
   omega, words 35..69 are 0 on every correct decode (key equation) and become workspace.
4. half-degree split ``sigma = E^2 + z O^2`` (E_i = sqrt sigma_2i, O_i = sqrt sigma_2i+1).
5. half-degree Euclid, REVERSED orientation (divsteps from the top): with nu = deg sigma,
   m = nu // 2, the polynomial of exact degree m (O if nu odd, E if nu even) is ``F``, the other
   ``G``; ``fh = rev_m(F)`` (fh_0 = lead F != 0), ``gh = rev_m(G)``.  In the circuit this is a
   static reversal plus a data-dependent down-shift by k = 17 - m (read from the BM D register).
   ``fh`` is normalised (fh_0 = 1).  Divsteps with a signed counter ``delta`` (swap when
   ``delta > theta`` and g_0 != 0), BM-style shared update with multiplier ``M = alpha`` or
   ``1/alpha`` (alpha = g_0 * vg_0, using the invariant f_0 * vg_0 = 1), cofactor tracking of the
   gh-input (vf, vg), a ``depth``-entry push stack for retain rounds with alpha != 0, and a
   FREEZE rule: the f-cofactor is multiplied by x only on rounds before termination.  The
   termination round is 2m or 2m+1 (measured), so the freeze is ``r >= 2m+1`` or
   ``r == 2m and alpha == 0`` (a comparator on m plus the zero test the round already has).
6. Bezout: x^t c = uf fh + vf gh (t = unfrozen rounds); translated back:
   ``A_F F + A_G G = c`` with ``A_X = rev_{t-m}(u_X)``; then ``B`` = cofactor of O, ``A`` of E,
   ``Psi = (B^2 + z A^2) / c^2`` agrees with 1/sigma' at every root of sigma.
7. scan: at every root beta_j = alpha^-j of sigma, ``e_j = omega(beta) Psi(beta)`` (Forney with
   kappa_j = 1 for this code); the phase bit is Tr(mu_j e_j), bilinear in (omega(beta), Psi(beta)).

The prototype checks every identity the circuit's measurement-based erasures rely on and reports
failures by class.  It tracks BOTH cofactor pairs so that it can check the circuit's
reconstruction of the second cofactor by exact series division (:func:`other_cofactor`).
"""

from __future__ import annotations

import dataclasses

import numpy as np

from vqcc.dqi_decoder_model import Field
from vqcc.dqi_slotfree_batch import Tables, decode_ok, forward
from vqcc.dqi_slotfree_model import SlotFreeOptions

T = 35          # max errors
HALF = 18       # words of E, O (degree <= 17)


@dataclasses.dataclass(frozen=True)
class EuclidOptions:
    rounds: int = 35          # N; termination is at 2m+1 <= 35 (measured; 2m rarely)
    theta: int = -1           # swap when delta > theta and g0 != 0 (-1: "tie -> swap", like BM)
    delta0: int = 0
    depth: int = 1            # push-stack entries (12 qubits each)
    dbits: int = 6            # signed delta register width (wrap = failure if it changes a decision)
    freeze: str = "rule"      # "rule" (circuit: r >= 2m+1 or (r == 2m and alpha == 0)) | "exact"
    slack: int = 1            # static window slack (words) over the generic extents, see windows()


def windows(r: int, slack: int) -> dict:
    """Static per-round index windows (highest word index touched) of the Euclid round r.

    Generic extents (measured, ``scripts/dqi_gu_rates.py``): f (update source) 17 - ceil(r/2),
    vf (cofactor update source) floor(r/2), remainder swap 17 - floor(r/2), cofactor swap
    floor(r/2) + 1.  A shot whose nonzero data falls outside a window is a failure (the
    circuit would skip a nonzero product / swap); its rate is measured."""

    return {"f": min(17, 17 - (r + 1) // 2 + slack), "vf": min(HALF + 1, r // 2 + slack),
            "rem": min(17, 17 - r // 2 + slack), "cof": min(HALF + 1, r // 2 + 1 + slack)}


class GF:
    def __init__(self, f: Field):
        self.tb = Tables(f)
        self.order = f.p.order

    def mul(self, a, b):
        return self.tb.mul(a, b)

    def inv(self, a):
        return self.tb.inv(a)

    def sqrt(self, a):
        return np.where(a != 0, self.tb.exp[(self.tb.log[a] * ((self.order + 1) // 2)) % self.order], 0)

    def sq(self, a):
        return self.mul(a, a)

    def pow_alpha(self, e):
        return self.tb.exp[np.mod(e, self.order)]


def polymul_trunc(g: GF, a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    """(a * b) mod z^n, rows are shots, low degree first."""

    out = np.zeros((a.shape[0], n), dtype=np.int64)
    for i in range(min(a.shape[1], n)):
        ai = a[:, i:i + 1]
        if not ai.any():
            continue
        lim = min(b.shape[1], n - i)
        out[:, i:i + lim] ^= g.mul(ai, b[:, :lim])
    return out


def series_div(g: GF, num: np.ndarray, den: np.ndarray, n: int) -> np.ndarray:
    """num / den mod z^n (den_0 != 0), the in-place triangular solve the circuit uses."""

    d0inv = g.inv(den[:, 0])
    out = np.zeros((num.shape[0], n), dtype=np.int64)
    for i in range(n):
        acc = num[:, i].copy() if i < num.shape[1] else np.zeros(num.shape[0], np.int64)
        for j in range(1, min(i, den.shape[1] - 1) + 1):
            acc ^= g.mul(den[:, j], out[:, i - j])
        out[:, i] = g.mul(acc, d0inv)
    return out


def evaluate(g: GF, poly: np.ndarray, x: np.ndarray) -> np.ndarray:
    """poly(x) per shot, x [N, P] -> [N, P] (Horner)."""

    acc = np.zeros(x.shape, dtype=np.int64)
    for i in range(poly.shape[1] - 1, -1, -1):
        acc = g.mul(acc, x) ^ poly[:, i:i + 1]
    return acc


def highest(a: np.ndarray) -> np.ndarray:
    return np.where(a != 0, np.arange(a.shape[1])[None, :], -1).max(axis=1)


def euclid(g: GF, E: np.ndarray, O: np.ndarray, nu: np.ndarray, o: EuclidOptions, stats=None):
    """Reversed half-degree Euclid.  Returns dict(A, B, c, dirty, wrong_t, t, ...)."""

    Ns = E.shape[0]
    m = nu // 2
    odd = (nu % 2) == 1
    F = np.where(odd[:, None], O, E)
    G = np.where(odd[:, None], E, O)
    idx = m[:, None] - np.arange(HALF)[None, :]
    ok = idx >= 0
    fh = np.where(ok, np.take_along_axis(F, np.clip(idx, 0, HALF - 1), axis=1), 0)
    gh = np.where(ok, np.take_along_axis(G, np.clip(idx, 0, HALF - 1), axis=1), 0)
    lead = fh[:, 0].copy()
    linv = g.inv(lead)
    fh = g.mul(fh, linv[:, None])            # normalise: fh_0 = 1 (in-place scalar multiply)
    W = HALF + 2
    f_, g_ = fh.copy(), gh.copy()
    # cofactors: (uf, ug) of fh, (vf, vg) of gh; the circuit keeps only (vf, vg)
    uf = np.zeros((Ns, W), np.int64); ug = np.zeros((Ns, W), np.int64)
    vf = np.zeros((Ns, W), np.int64); vg = np.zeros((Ns, W), np.int64)
    uf[:, 0] = 1
    vg[:, 0] = 1
    delta = np.full(Ns, o.delta0, dtype=np.int64)
    lo, hi = -(1 << (o.dbits - 1)), (1 << (o.dbits - 1)) - 1
    stack = np.zeros((Ns, o.depth), np.int64)
    dirty = np.zeros(Ns, bool)
    dwrap = np.zeros(Ns, bool)
    live_rounds = np.zeros(Ns, np.int64)
    term = np.full(Ns, -1)
    freeze_mismatch = np.zeros(Ns, bool)
    pushes = np.zeros(Ns, np.int64)
    nzpush = np.zeros(Ns, np.int64)
    win_exceed = np.zeros(Ns, bool)
    rec = {k: np.zeros((o.rounds,), np.int64) for k in
           ("f_hi", "g_hi", "vf_hi", "vg_hi", "uf_hi", "swap_rem_hi", "swap_cof_hi")}
    for r in range(o.rounds):
        live = ~(g_ == 0).all(axis=1)
        term = np.where((term < 0) & ~live, r, term)
        if stats is not None and r == 0:
            stats["g_hi_at_2m"] = []
        alpha = g.mul(g_[:, 0], vg[:, 0])
        # invariant f0 * vg0 = 1 (fh normalised): alpha == g0 / f0
        dirty |= alpha != g.mul(g_[:, 0], g.inv(f_[:, 0]))
        dclip = np.clip(delta, lo, hi)
        dwrap |= dclip != delta
        s = ~(delta > o.theta)
        w = (alpha != 0) & ~s
        M = np.where(w, g.inv(alpha), alpha)
        # windows: highest indices that the swap / update must cover
        wd = windows(r, o.slack)
        win_exceed |= w & (np.maximum(highest(f_), highest(g_)) > wd["rem"])
        win_exceed |= w & (np.maximum(highest(vf), highest(vg)) > wd["cof"])
        rec["swap_rem_hi"][r] = max(rec["swap_rem_hi"][r], int(np.where(w, np.maximum(highest(f_), highest(g_)), -1).max()))
        rec["swap_cof_hi"][r] = max(rec["swap_cof_hi"][r], int(np.where(w, np.maximum(highest(vf), highest(vg)), -1).max()))
        for a, b in ((f_, g_), (uf, ug), (vf, vg)):
            t_ = np.where(w[:, None], a, b)
            a[:] = np.where(w[:, None], b, a)
            b[:] = t_
        delta = np.where(w, -delta, delta)
        nz = M != 0
        win_exceed |= nz & (highest(f_) > wd["f"])
        win_exceed |= nz & (highest(vf) > wd["vf"])
        rec["f_hi"][r] = max(rec["f_hi"][r], int(np.where(nz, highest(f_), -1).max()))
        rec["vf_hi"][r] = max(rec["vf_hi"][r], int(np.where(nz, highest(vf), -1).max()))
        rec["uf_hi"][r] = max(rec["uf_hi"][r], int(np.where(nz, highest(uf), -1).max()))
        g0_before = g_[:, 0].copy()
        g_ ^= g.mul(M[:, None], f_)
        ug ^= g.mul(M[:, None], uf)
        vg ^= g.mul(M[:, None], vf)
        dirty |= g_[:, 0] != 0
        # g0 was erased by MBU: g0 == M * f0 (bilinear) -- check it held
        dirty |= g0_before != g.mul(M, f_[:, 0])
        # push (retain rounds; zero rounds push 0)
        A = alpha.copy()
        pushes += s
        nzpush += s & (A != 0)
        rolled = np.roll(stack, 1, axis=1)
        stack = np.where(s[:, None], rolled, stack)
        old = stack[:, 0].copy()
        stack[:, 0] = np.where(s, A, old)
        A = np.where(s, old, A)
        # A erasure: A == f0 * vf0 (swap rounds) / 0 (others: vf0 == 0 after last shift)
        dirty |= A != g.mul(f_[:, 0], vf[:, 0])
        # w erasure: w == (vf0 != 0)
        dirty |= w != (vf[:, 0] != 0)
        delta = delta + 1
        # freeze
        if o.freeze == "exact":
            shift = live
        else:
            shift = (r < 2 * m) | ((r == 2 * m) & (alpha != 0))
        freeze_mismatch |= shift != live
        g_ = np.concatenate([g_[:, 1:], np.zeros((Ns, 1), np.int64)], axis=1)
        uf = np.where(shift[:, None], np.roll(uf, 1, axis=1), uf)
        vf = np.where(shift[:, None], np.roll(vf, 1, axis=1), vf)
        live_rounds += shift
        rec["g_hi"][r] = max(rec["g_hi"][r], int(highest(g_).max()))
        rec["vg_hi"][r] = max(rec["vg_hi"][r], int(highest(vg).max()))
    not_done = ~(g_ == 0).all(axis=1) | ~(f_[:, 1:] == 0).all(axis=1)
    # garbage cofactor vg: the circuit erases it using vg == vg_0 * fh (gcd(fh, gh) = 1)
    fhp = np.concatenate([fh, np.zeros((Ns, W - HALF), np.int64)], axis=1)
    vg_prop = (vg == g.mul(vg[:, :1], fhp)).all(axis=1)
    c = f_[:, 0]
    t = live_rounds
    # x^t c = uf fh + vf gh.  Back to the original orientation: A_X = rev_{t-m}(cofactor).
    deg_ok = (highest(uf) <= t - m) & (highest(vf) <= t - m)
    span = t - m
    ridx = span[:, None] - np.arange(W)[None, :]
    rv = ridx >= 0
    AF = np.where(rv, np.take_along_axis(uf, np.clip(ridx, 0, W - 1), axis=1), 0)
    AG = np.where(rv, np.take_along_axis(vf, np.clip(ridx, 0, W - 1), axis=1), 0)
    # fh was normalised by 1/lead: uf belongs to rev(F)/lead -> A_F (for F) = uf-part / lead
    AF = g.mul(AF, linv[:, None])
    Bcof = np.where(odd[:, None], AF, AG)   # cofactor of O
    Acof = np.where(odd[:, None], AG, AF)   # cofactor of E
    if stats is not None:
        stats.update({k: v.tolist() for k, v in rec.items()})
        stats["t_minus_2m"] = np.bincount(np.clip(t - 2 * m, 0, 5), minlength=6).tolist()
        stats["max_delta"] = int(delta.max())
        stats["pushes_hist"] = np.bincount(np.clip(pushes, 0, 9), minlength=10).tolist()
        stats["nzpush_hist"] = np.bincount(np.clip(nzpush, 0, 9), minlength=10).tolist()
        stats["span_max"] = int(span.max())
        stats["AG_hi"] = int(highest(AG).max())
        stats["AF_hi"] = int(highest(AF).max())
    return dict(A=Acof, B=Bcof, c=c, vf=vf, vg=vg, uf=uf, t=t, m=m, odd=odd,
                dirty=dirty | dwrap, not_done=not_done, vg_prop=vg_prop, deg_ok=deg_ok,
                freeze_mismatch=freeze_mismatch, nzpush=nzpush, win_exceed=win_exceed,
                stack_overflow=nzpush > o.depth)


def other_cofactor(g: GF, Bcof: np.ndarray, O: np.ndarray, E: np.ndarray, c: np.ndarray) -> np.ndarray:
    """The circuit's reconstruction of A from B: A = (c - B O) / E, exact; E_0 = 1 so it is the
    low-end series quotient mod z^18 (deg A <= 17)."""

    BO = polymul_trunc(g, Bcof, O, HALF)
    BO[:, 0] ^= c
    return series_div(g, BO, E, HALF)


def run(f: Field, S, pos, w, val, eo: EuclidOptions = EuclidOptions(),
        bo: SlotFreeOptions = SlotFreeOptions(), stats=None):
    """Whole pipeline; returns per-shot failure classes (bool arrays)."""

    g = GF(f)
    N = S.shape[0]
    res = forward(f, S, bo)
    bm_dirty = res["dirty"]
    bm_ok = decode_ok(f, res["lam"], pos, w)
    lam = res["lam"]
    lam0 = lam[:, 0]
    good = (lam0 != 0)
    sig = g.mul(lam, g.inv(np.where(good, lam0, 1))[:, None])
    # evaluator over 70 words
    Wd = polymul_trunc(g, sig, S, 70)
    upper_zero = (Wd[:, T:] == 0).all(axis=1)
    omega = Wd[:, :T]
    nu = highest(sig)
    E = g.sqrt(sig[:, 0::2])
    O = g.sqrt(sig[:, 1::2])
    if O.shape[1] < HALF:
        O = np.concatenate([O, np.zeros((N, HALF - O.shape[1]), np.int64)], axis=1)
    nu_c = np.maximum(nu, 1)  # nu = 0: no roots, Euclid result unused (still reversible)
    eu = euclid(g, E, O, nu_c, eo, stats)
    A, B, c = eu["A"], eu["B"], eu["c"]
    # Bezout check  A E + B O == c
    lhs = polymul_trunc(g, A, E, 2 * HALF) ^ polymul_trunc(g, B, O, 2 * HALF)
    target = np.zeros_like(lhs)
    target[:, 0] = c
    bez_ok = (lhs == target).all(axis=1)
    A2 = other_cofactor(g, B, O, E, c)
    recon_ok = (A2 == A[:, :HALF]).all(axis=1) & (highest(A) < HALF)
    # Psi = (B^2 + z A^2) / c^2 ; check e_j = omega(beta) Psi(beta) at error positions
    cinv2 = g.sq(g.inv(c))
    Bs = g.sq(B)
    As = g.sq(A)
    Psi = np.zeros((N, 2 * B.shape[1] + 2), np.int64)
    Psi[:, 0:2 * B.shape[1]:2] = Bs
    Psi[:, 1:2 * A.shape[1] + 1:2] ^= As
    Psi = g.mul(Psi, cinv2[:, None])
    live = pos >= 0
    beta = g.pow_alpha(-np.where(live, pos, 0))
    ev = g.mul(evaluate(g, omega, beta), evaluate(g, Psi, beta))
    val_ok = np.where(live, ev == val, True).all(axis=1)
    deg_ok_psi = highest(Psi) <= 2 * HALF  # fits the 35 A/B words
    bm_fail = bm_dirty | ~bm_ok
    eu_dirty = eu["dirty"] | eu["not_done"] | eu["win_exceed"] | eu["stack_overflow"]
    eu_wrong = ~bm_fail & ~eu_dirty & (w > 0) & ~(bez_ok & val_ok & recon_ok & eu["deg_ok"])
    return dict(bm_dirty=bm_dirty, bm_wrong=~bm_dirty & ~bm_ok, upper_nonzero=~bm_fail & ~upper_zero,
                eu_dirty=~bm_fail & eu_dirty, eu_wrong=eu_wrong,
                freeze_mismatch=~bm_fail & eu["freeze_mismatch"],
                win_exceed=~bm_fail & eu["win_exceed"], stack_overflow=~bm_fail & eu["stack_overflow"],
                recon_bad=~bm_fail & (w > 0) & ~recon_ok,
                vg_not_prop=~bm_fail & (w > 0) & ~eu["vg_prop"],
                o0_zero=~bm_fail & (w > 0) & (O[:, 0] == 0) & (nu % 2 == 1), psi_deg_bad=~deg_ok_psi,
                w=w)
