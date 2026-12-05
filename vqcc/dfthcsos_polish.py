"""Post-quantization polish of a grid (angle-word) compact dfthcsos factorization.

The two-body rows of a table are fixed angle words; the packed loss (= the official
``error_2**2``) is

    f = ||Xp Xp^T||_F^2 - 2 tr(Xp Mp Xp^T) + M2,      Xp_(rc) = sum_b w_rbc K(u_rb)

with ``K(u) = packed(u u^T)``.  Changing ONE word of row ``(r, b)`` changes ``K(u_rb)`` by
``d`` and therefore the ``C`` rows of group ``r`` by the rank-one ``w_rb (x) d``, so the exact
change of ``f`` only needs ``s = Xp d``, ``Mp d`` and the cached ``G = Xp Xp^T``,
``Y = Xp Mp`` (:func:`move_deltas`).  :func:`hard_grid_descent` is an exact greedy
coordinate descent on the words (rows visited in decreasing Gauss-Newton gradient order,
every ``+-1..radius`` LSB move of every angle word priced exactly against the current state,
best improving move kept, caches updated incrementally), alternated with weight-only LM
refits (:func:`vqcc.dfthcsos_compact.lm_fit` with every row frozen).  Deterministic for a
fixed BLAS build and thread count.  Our own code.
"""

from __future__ import annotations

import time

import numpy as np

from vqcc import dfthcsos_compact as cm
from vqcc import dfthcsos_words as wm


class GridState:
    """Words, decoded unit vectors, weights and the loss caches of a grid factorization."""

    def __init__(self, gn: cm.GNModel, words, tree, brot: int, w):
        self.gn = gn
        self.tree = np.asarray(tree, dtype=np.int64)
        self.brot = int(brot)
        self.words = np.asarray(words, dtype=np.int64).copy()
        r, b, k = self.words.shape
        self.R, self.B, self.N = r, b, k + 1
        self.C = int(np.asarray(w).shape[2])
        self.set_weights(w)

    def decode(self, words2d):
        return wm.words_to_vectors(np.asarray(words2d, dtype=np.int64), self.tree, self.brot)

    def set_weights(self, w) -> None:
        """(Re)build every cache from the words and new weights ``w`` (exact)."""

        self.w = np.asarray(w, dtype=np.float64).copy()
        self.uh = self.decode(self.words.reshape(-1, self.N - 1)).reshape(self.R, self.B, self.N)
        self.k = self.gn.atoms(self.uh)  # (R, B, P)
        self.xp = np.einsum("rbc,rbp->rcp", self.w, self.k, optimize=True).reshape(
            self.R * self.C, -1)
        self.g = self.xp @ self.xp.T
        self.y = self.xp @ self.gn.mp
        self.f = self.loss_exact()

    def loss_exact(self) -> float:
        return float(np.sum(self.g * self.g) - 2.0 * np.sum(self.y * self.xp) + self.gn.m2)

    @property
    def err2(self) -> float:
        return cm._err(self.f)  # noqa: SLF001

    def row_sensitivity(self) -> np.ndarray:
        """``(R, B)`` norm of the (tangent) loss gradient wrt each grid vector."""

        _, _, gx = self.gn.loss_grad(self.uh, self.w)
        gu, _ = self.gn.vjp(self.uh, self.w, self.k, gx)
        return np.linalg.norm(gu, axis=2)


def move_deltas(st: GridState, r: int, b: int, new_vectors) -> np.ndarray:
    """Exact change of ``f`` when row ``(r, b)`` becomes each of ``new_vectors`` (``n x N``)."""

    c = st.C
    sl = slice(r * c, (r + 1) * c)
    d = st.gn.atoms(np.asarray(new_vectors, dtype=np.float64)) - st.k[r, b][None, :]  # (n, P)
    a = st.w[r, b]  # (C,)
    aa = float(a @ a)
    s = d @ st.xp.T  # (n, RC)
    s_i = s[:, sl]  # (n, C)
    q = np.einsum("np,np->n", d, d)
    md = d @ st.gn.mp  # (n, P)
    qm = np.einsum("np,np->n", md, d)
    t = d @ st.y[sl].T  # (n, C): d . (Mp x_i)
    ga = st.g[sl]  # (C, RC)
    term1 = 4.0 * (s @ ga.T) @ a + 2.0 * q * float(a @ st.g[sl, sl] @ a)
    asi = s_i @ a
    term2 = (2.0 * aa * np.einsum("nj,nj->n", s, s) + 2.0 * asi * asi + q * q * aa * aa
             + 4.0 * q * asi * aa)
    term_m = -2.0 * (2.0 * (t @ a) + aa * qm)
    return term1 + term2 + term_m


def apply_move(st: GridState, r: int, b: int, new_word_row, new_vector, delta_f: float) -> None:
    """Commit a move: rank-one cache updates (``f`` advanced by the exact ``delta_f``)."""

    c = st.C
    sl = slice(r * c, (r + 1) * c)
    knew = st.gn.atoms(np.asarray(new_vector, dtype=np.float64)[None, :])[0]
    d = knew - st.k[r, b]
    a = st.w[r, b]
    st.xp[sl] += np.outer(a, d)
    rows = st.xp[sl] @ st.xp.T
    st.g[sl, :] = rows
    st.g[:, sl] = rows.T
    st.y[sl] += np.outer(a, d @ st.gn.mp)
    st.k[r, b] = knew
    st.uh[r, b] = new_vector
    st.words[r, b] = new_word_row
    st.f += float(delta_f)


def candidate_words(word_row, brot: int, radius: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """All single-word ``+-1..radius`` LSB variants of a row: ``(words n x K, (angle, step))``."""

    word_row = np.asarray(word_row, dtype=np.int64)
    k = word_row.shape[0]
    steps = [s for s in range(-int(radius), int(radius) + 1) if s]
    mod = 1 << int(brot)
    out = np.repeat(word_row[None, :], k * len(steps), axis=0)
    meta = np.empty((k * len(steps), 2), dtype=np.int64)
    i = 0
    for j in range(k):
        for s in steps:
            out[i, j] = (word_row[j] + s) % mod
            meta[i] = (j, s)
            i += 1
    return out, meta


def descent_sweep(st: GridState, *, radius: int = 1, row_frac: float = 1.0, tol: float = 0.0,
                  max_moves_per_row: int = 1, order=None) -> dict:
    """One exact greedy sweep over the rows (decreasing sensitivity, ties by index)."""

    if order is None:
        sens = st.row_sensitivity().ravel()
        order = np.lexsort((np.arange(sens.size), -sens))
    nrows = max(1, int(round(row_frac * len(order))))
    f0 = st.f
    moves = 0
    for flat in order[:nrows]:
        r, b = divmod(int(flat), st.B)
        for _ in range(int(max_moves_per_row)):
            cw, _ = candidate_words(st.words[r, b], st.brot, radius)
            cv = st.decode(cw)
            df = move_deltas(st, r, b, cv)
            i = int(np.argmin(df))
            if not df[i] < -abs(tol) * max(st.f, 1e-300):
                break
            apply_move(st, r, b, cw[i], cv[i], float(df[i]))
            moves += 1
    drift = st.f
    st.f = st.loss_exact()
    return {"rows": nrows, "moves": moves, "f0": f0, "f": st.f, "drift": drift - st.f}


def refit_weights(st: GridState, m, steps: int, *, cg_iters: int = 40, model=None,
                  lambda_penalty: float = 0.0) -> None:
    """Weight-only LM refit on the fixed grid vectors (every row frozen); keeps it if better."""

    if steps <= 0:
        return
    frozen = np.ones((st.R, st.B), dtype=bool)
    _, w2, _, _ = cm.lm_fit(m, st.uh, st.w, int(steps), cg_iters=cg_iters, frozen=frozen,
                            model=model, log=lambda *_: None, lambda_penalty=lambda_penalty,
                            every=max(int(steps), 1))
    old_w, old_f = st.w, st.f
    st.set_weights(w2)
    if st.f > old_f:  # LM with a penalty may trade a little fit error: never go back
        st.set_weights(old_w)


def lambda_h2(w) -> float:
    """``1/4 sum_rc (sum_b |w_rbc|)^2`` (the LCU two-body norm without offsets)."""

    return 0.25 * float(np.sum(np.abs(np.asarray(w)).sum(axis=1) ** 2))


def hard_grid_descent(m, words, w, tree, brot: int, *, rounds: int = 5, radius: int = 1,
                      row_frac: float = 1.0, refit_steps: int = 20, cg_iters: int = 40,
                      lambda_penalty: float = 0.0, model=None, log=print,
                      min_gain: float = 1e-4, ckpt=None) -> dict:
    """Alternate exact greedy word sweeps and weight-only refits.  Returns a dict with
    ``words, w, U (decoded), err2, history``; stops when a round gains < ``min_gain`` mHa."""

    w = np.asarray(w, dtype=np.float64)
    r, b, c = w.shape
    model = model or cm.FitModel(m, r, b, c)
    gn = cm.GNModel(cm.packed_target(model), model.M2, r, b, c)
    st = GridState(gn, words, tree, brot, w)
    hist = [(0, st.err2, 0, lambda_h2(st.w))]
    log(f"  polish start err2 {st.err2:.4f} mHa lam_h2 {lambda_h2(st.w):.1f}")
    t0 = time.time()
    for rnd in range(1, int(rounds) + 1):
        e_start = st.err2
        info = descent_sweep(st, radius=radius, row_frac=row_frac)
        e_sweep = st.err2
        refit_weights(st, m, refit_steps, cg_iters=cg_iters, model=model,
                      lambda_penalty=lambda_penalty)
        hist.append((rnd, st.err2, info["moves"], lambda_h2(st.w)))
        log(f"  polish round {rnd}: {info['moves']} word moves on {info['rows']} rows "
            f"{e_start:.4f} -> {e_sweep:.4f} -> refit {st.err2:.4f} mHa lam_h2 "
            f"{lambda_h2(st.w):.1f} (drift {info['drift']:.2e}, {time.time() - t0:.0f}s)")
        if ckpt:
            np.savez(ckpt, words=st.words, w=st.w, U=st.uh, err2=np.asarray(st.err2),
                     history=np.asarray(hist, dtype=np.float64))
        if e_start - st.err2 < min_gain:
            break
    return {"words": st.words.copy(), "w": st.w.copy(), "U": st.uh.copy(), "err2": st.err2,
            "history": hist}
