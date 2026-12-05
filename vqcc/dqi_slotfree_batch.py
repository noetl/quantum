"""Vectorised (numpy, many shots at once) copy of :mod:`vqcc.dqi_slotfree_model`'s forward pass.

Used only to MEASURE the approximation rates on >= 1e6 verifier-distributed shots
(``scripts/dqi_slotfree_rates.py``); ``tests/test_dqi_slotfree_model.py`` checks that it agrees
with the scalar model shot by shot.  A shot fails when an erasure identity breaks (the circuit
would leave an ancilla dirty: value error) or when the final ``Lam`` is not proportional to the
true locator (wrong decode: a phase error with probability 1/2, counted as a failure here).
"""

from __future__ import annotations

import numpy as np

from vqcc.dqi_decoder_model import Field
from vqcc.dqi_slotfree_model import SlotFreeOptions, dgeom, dwin, swin, uwin


class Tables:
    def __init__(self, f: Field):
        self.order = f.p.order
        self.exp = np.array(f.exp + f.exp[: 2], dtype=np.int64)
        self.log = np.array(f.log, dtype=np.int64)

    def mul(self, a, b):
        return np.where((a != 0) & (b != 0), self.exp[self.log[a] + self.log[b]], 0)

    def inv(self, a):
        return np.where(a != 0, self.exp[(self.order - self.log[a]) % self.order], 0)


def sample(f: Field, rng: np.random.Generator, probs, count: int, with_values: bool = False):
    """(syndromes [N, n], positions [N, t] padded with -1, weights [N]) from the DQI distribution;
    ``with_values``: also the error values [N, t] (0-padded).  The random stream is the same
    either way."""

    p = f.p
    tb = Tables(f)
    w = rng.choice(len(probs), size=count, p=probs)
    S = np.zeros((count, p.n), dtype=np.int64)
    pos = np.full((count, p.t), -1, dtype=np.int64)
    val = np.zeros((count, p.t), dtype=np.int64)
    rows = np.arange(1, p.n + 1, dtype=np.int64)[:, None]
    for k in np.flatnonzero(w).tolist():
        kk = int(w[k])
        ps = rng.choice(p.m, size=kk, replace=False)
        vals = rng.integers(1, 1 << p.degree, size=kk)
        ex = (tb.log[vals][None, :] + rows * ps[None, :]) % p.order
        S[k] = np.bitwise_xor.reduce(tb.exp[ex], axis=1)
        pos[k, :kk] = ps
        val[k, :kk] = vals
    return (S, pos, w, val) if with_values else (S, pos, w)


def forward(f: Field, S: np.ndarray, o: SlotFreeOptions):
    """Forward BM on all shots.  Returns dict of arrays (lam [N, t+1], dirty, pushes, ...)."""

    p = f.p
    t, W = p.t, p.t + 1
    tb = Tables(f)
    _, DOFF, DMASK = dgeom(p.n, o)
    N = S.shape[0]
    lam = np.zeros((N, W), dtype=np.int64)
    lam[:, 0] = 1
    bt = np.zeros((N, W), dtype=np.int64)
    bt[:, 1 % W] = 1
    dreg = np.full(N, DOFF, dtype=np.int64)
    stack = np.zeros((N, o.depth), dtype=np.int64)
    dirty = np.zeros(N, dtype=bool)
    pushes = np.zeros(N, dtype=np.int64)
    nz_pushes = np.zeros(N, dtype=np.int64)
    min_d = np.zeros(N, dtype=np.int64)
    max_d_replace = np.full(N, -999, dtype=np.int64)
    for r in range(p.n):
        dl = np.zeros(N, dtype=np.int64)
        for i in range(dwin(r, t, o) + 1):
            dl ^= tb.mul(lam[:, i], S[:, r - i])
        A = tb.mul(dl, lam[:, 0])
        s = dreg < DOFF - 1
        fl = (A != 0) & ~s
        max_d_replace = np.where(fl, np.maximum(max_d_replace, dreg - DOFF), max_d_replace)
        M = np.where(fl, tb.inv(A), A)
        sw = swin(r, t, o) + 1
        a, b = lam[:, :sw].copy(), bt[:, :sw].copy()
        lam[:, :sw] = np.where(fl[:, None], b, a)
        bt[:, :sw] = np.where(fl[:, None], a, b)
        up = uwin(r, t) + 1
        lam[:, :up] ^= tb.mul(M[:, None], bt[:, :up])
        pushes += s
        nz_pushes += s & (A != 0)
        rolled = np.roll(stack, 1, axis=1)
        stack = np.where(s[:, None], rolled, stack)
        old = stack[:, 0].copy()
        stack[:, 0] = np.where(s, A, old)
        A = np.where(s, old, A)
        G = np.where(fl, tb.inv(lam[:, 0]), 0)
        dirty |= A != tb.mul(bt[:, 0], G)
        dreg = np.where(fl, ~dreg & DMASK, (dreg + 1) & DMASK)
        dirty |= fl != ((bt[:, 0] != 0) & (dreg < DOFF + 1))
        min_d = np.minimum(min_d, dreg - DOFF)
        bt = np.roll(bt, 1, axis=1)
    return dict(lam=lam, bt=bt, dreg=dreg, stack=stack, dirty=dirty, pushes=pushes,
                nz_pushes=nz_pushes, min_d=min_d, max_d_replace=max_d_replace)


def decode_ok(f: Field, lam: np.ndarray, pos: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Lam(alpha^-j) == 0 at every error position, deg Lam == weight, Lam_0 != 0."""

    p = f.p
    tb = Tables(f)
    N, W = lam.shape
    ok = lam[:, 0] != 0
    nzidx = np.where(lam != 0, np.arange(W)[None, :], -1).max(axis=1)
    ok &= nzidx == weights
    loglam = tb.log[lam]
    for k in range(p.t):
        j = pos[:, k]
        live = j >= 0
        acc = np.zeros(N, dtype=np.int64)
        for i in range(W):
            e = (loglam[:, i] - i * np.where(live, j, 0)) % p.order
            acc ^= np.where(lam[:, i] != 0, tb.exp[e], 0)
        ok &= ~live | (acc == 0)
    return ok
