"""Compact dfthcsos factorizations: fitter, initializations, cost and sparsity tools.

Model (as in :mod:`vqcc.dfthcsos_fit`): ``X_rc = sum_b w[r,b,c] u_rb u_rb^T`` fitted so that
``sum_rc X_rc (x) X_rc ~ M`` (Frobenius, ``err2 = sqrt(loss)``).  This module targets the
*compact* shapes (few groups ``R``, many atoms ``B``, ``C`` columns), e.g. ``(10, 129, 44)``.

Pieces
------
* :func:`lbfgs_fit` / :func:`adam_fit`: joint optimizers on the packed loss of
  :class:`vqcc.dfthcsos_fit.FitModel` with checkpoint/resume (``.npz``) and deterministic
  behaviour (no random state except the explicit ``seed`` of :func:`perturb`).  Optional
  ``mask`` (``R x B x N`` booleans) pins vector components to zero (sparsity, star tree).
* :func:`solve_core`: the loss depends on ``w`` only through the per-group cores
  ``Z_r = w_r w_r^T`` (``B x B``, PSD, rank <= C) and is *quadratic* in ``Z``.  For fixed
  vectors the unconstrained block-diagonal least-squares core solves
  ``sum_s S_rs Z_s S_sr = H_rr`` (``S = (U U^T)**2`` the atom Gram, ``H = K M K^T`` the atom
  projections of the target), done by conjugate gradients; the rank-``C`` PSD part of each
  ``Z_r`` gives ``w_r``.
* :func:`merge_init`: merge-before-drop.  Groups of a larger fit are clustered greedily by the
  truncation loss of their merged PSD contribution ``sum_r X_r^T X_r`` (rank ``C'``); per
  cluster the top ``C'`` eigen-directions are kept and ``B'`` atoms are chosen from the
  members' vectors (plus the leading eigenvectors of each direction) by simultaneous
  orthogonal matching pursuit; the coefficients are the initial weights.
* :func:`df_init`: a DF/eigen seed (top ``R*C`` eigenvectors of the packed target, round-robin
  into groups, atoms by the same pursuit).
* :func:`offsets_from`: identity offsets ``Woff`` of a new shape by least squares on the
  one-body absorption ``sum_rc Woff_rc X_rc`` of an old factorization.
* :func:`rank_bound`: the error floor of any model with ``R*C`` terms (PSD truncation of M).
* :func:`predict_shape`: ``(T, Q, score)`` of a shape with the official heuristic and the
  calibrated dense loader (or an exact loader count).
* :func:`sparsity_report` and the ordering helpers: zero words, nonzero delta rows per file
  and the exact :func:`vqcc.dfthcsos_qrom.model_family` cost under a row/column ordering.

Credits: group dropping with refits and progressive quantization (Ahmed Berat Ozer), merging
groups so that ``B >= 129`` halves the inner-QROAM temporaries at brot 8 (Michael Rustad), the
per-group orthogonal column gauge (manwithacat / James Barlow, credited by him to Alex Chilton
and haideptry) are published technique descriptions; this is our own implementation.
Nothing here reads competition data except through the caller's ``M`` / ``data_dir``.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np

from vqcc import dfthcsos_lmstate as lmstate
from vqcc.dfthcsos_fit import FitModel

#: official reference score of the organisers' baseline (ratio denominator)
REFERENCE_SCORE = 3_355_599_588.3155


# --------------------------------------------------------------------------------------------
# Packed-space helpers
# --------------------------------------------------------------------------------------------


def _packing(n: int):
    iu = np.triu_indices(n)
    scale = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    return iu, scale


def unit_rows(u) -> np.ndarray:
    u = np.asarray(u, dtype=np.float64)
    return u / np.linalg.norm(u, axis=-1, keepdims=True)


def packed_atoms(uh) -> np.ndarray:
    """``(A, P)`` packed ``vec(u u^T)`` of unit rows ``uh`` (``A x N``); ``<K_a, K_b> = (u_a.u_b)^2``."""

    uh = np.asarray(uh, dtype=np.float64)
    iu, scale = _packing(uh.shape[1])
    return uh[:, iu[0]] * uh[:, iu[1]] * scale


def packed_x(u, w) -> np.ndarray:
    """``(R*C, P)`` packed ``X_rc`` rows (``r``-major)."""

    uh = unit_rows(u)
    r, b, n = uh.shape
    k = packed_atoms(uh.reshape(-1, n)).reshape(r, b, -1)
    return np.einsum("rbc,rbp->rcp", np.asarray(w, dtype=np.float64), k).reshape(
        r * w.shape[2], -1)


def unpack_sym(p, n: int) -> np.ndarray:
    """Symmetric ``N x N`` matrix of a packed (scaled) vector."""

    iu, scale = _packing(n)
    out = np.zeros((n, n))
    out[iu] = np.asarray(p) / scale
    return out + out.T - np.diag(np.diag(out))


def packed_target(model: FitModel) -> np.ndarray:
    return model._packed_target()  # noqa: SLF001 (same package, shared cache)


def rank_bound(mp, k: int) -> dict:
    """Error floor (mHa) of any ``sum_{i<k} Y_i (x) Y_i`` (PSD, rank ``k``) fit of packed ``mp``."""

    ev = np.linalg.eigvalsh(np.asarray(mp, dtype=np.float64))[::-1]
    pos = ev[ev > 0]
    neg = ev[ev <= 0]
    tail = float(np.sum(pos[k:] ** 2)) + float(np.sum(neg ** 2))
    return {"k": int(k), "err2_floor_mHa": 1e3 * math.sqrt(tail),
            "neg_part_mHa": 1e3 * math.sqrt(float(np.sum(neg ** 2))),
            "num_positive": int(len(pos))}


# --------------------------------------------------------------------------------------------
# Core (weights) solve for fixed vectors
# --------------------------------------------------------------------------------------------


def solve_core(mp, u, c: int, *, iters: int = 400, tol: float = 1e-10, ridge: float = 1e-12,
               m2: float | None = None, dense_max: int = 4000) -> dict:
    """Least-squares block cores for fixed vectors, then the rank-``c`` PSD part as weights.

    ``mp`` is the packed target (``FitModel._packed_target()``), ``u`` is ``(R, B, N)``.  Returns
    ``{"w", "Z", "loss_core", "eig"}``: ``w`` (``R x B x c``), the unconstrained cores ``Z``
    (``R x B x B``), the loss of the unconstrained cores (if ``m2`` is given, else ``nan``) and
    each core's eigenvalues (descending).  Deterministic (plain CG from zero).
    """

    uh = unit_rows(u)
    r, b, n = uh.shape
    flat = uh.reshape(-1, n)
    k = packed_atoms(flat)
    s = (flat @ flat.T) ** 2
    h = (k @ mp) @ k.T
    hb = np.stack([h[g * b:(g + 1) * b, g * b:(g + 1) * b] for g in range(r)])
    scale = float(np.mean(np.diagonal(s))) ** 2

    def op(z):
        sz = np.concatenate([s[:, g * b:(g + 1) * b] @ z[g] for g in range(r)], axis=1)
        # sz[:, block g] = S[:, g] Z_g ; out_g = sum_s S_gs Z_s S_sg = (S Zbd S)_gg
        out = np.empty_like(z)
        for g in range(r):
            rows = slice(g * b, (g + 1) * b)
            acc = np.zeros((b, b))
            for t in range(r):
                acc += sz[rows, t * b:(t + 1) * b] @ s[t * b:(t + 1) * b, rows]
            out[g] = acc
        return out + ridge * scale * z

    if r * b <= dense_max:
        def op(z):  # noqa: F811 (dense form is faster for compact shapes)
            zb = np.zeros((r * b, r * b))
            for g in range(r):
                zb[g * b:(g + 1) * b, g * b:(g + 1) * b] = z[g]
            y = s @ zb @ s
            return np.stack([y[g * b:(g + 1) * b, g * b:(g + 1) * b] for g in range(r)]) \
                + ridge * scale * z

    z = np.zeros_like(hb)
    res = hb - op(z)
    p = res.copy()
    rr = float(np.sum(res * res))
    r0 = rr
    for _ in range(int(iters)):
        if rr <= tol * tol * r0:
            break
        ap = op(p)
        alpha = rr / float(np.sum(p * ap))
        z += alpha * p
        res -= alpha * ap
        rr_new = float(np.sum(res * res))
        p = res + (rr_new / rr) * p
        rr = rr_new
    z = 0.5 * (z + np.swapaxes(z, 1, 2))
    w = np.zeros((r, b, int(c)))
    eigs = np.zeros((r, b))
    for g in range(r):
        ev, vec = np.linalg.eigh(z[g])
        order = np.argsort(-ev, kind="stable")
        ev, vec = ev[order], vec[:, order]
        eigs[g] = ev
        keep = min(int(c), b)
        w[g, :, :keep] = vec[:, :keep] * np.sqrt(np.maximum(ev[:keep], 0.0))
    loss = float("nan")
    if m2 is not None:
        loss = float(m2 - 2 * np.sum(z * hb) + np.sum(z * (op(z) - ridge * scale * z)))
    return {"w": w, "Z": z, "loss_core": loss, "eig": eigs}


# --------------------------------------------------------------------------------------------
# Atom selection (simultaneous orthogonal matching pursuit)
# --------------------------------------------------------------------------------------------


def somp_atoms(y, pool, nsel: int, *, rcond: float = 1e-8, min_angle: float = 0.995):
    """Pick ``nsel`` unit vectors of ``pool`` (``P0 x N``) whose projectors best span ``y``.

    ``y`` is ``(C, P)`` packed target directions.  Greedy: the candidate with the largest
    residual correlation ``||res K_a||`` is added (skipping near-duplicates with
    ``|u_a.u_b| > min_angle``), the coefficients are re-solved by least squares.  Returns
    ``(index list, coefficients (nsel x C))``.  Deterministic (ties by index).
    """

    pool = unit_rows(pool)
    kp = packed_atoms(pool)
    y = np.asarray(y, dtype=np.float64)
    res = y.copy()
    sel: list[int] = []
    coef = np.zeros((0, y.shape[0]))
    banned = np.zeros(len(pool), bool)
    for _ in range(min(int(nsel), len(pool))):
        score = np.sum((res @ kp.T) ** 2, axis=0)
        score[banned] = -1.0
        a = int(np.argmax(score))
        if score[a] < 0:
            break
        sel.append(a)
        banned |= np.abs(pool @ pool[a]) > min_angle
        ks = kp[sel]
        coef = np.linalg.lstsq(ks.T, y.T, rcond=rcond)[0]  # (|sel|, C)
        res = y - coef.T @ ks
    return sel, coef


def _eig_pool(y, n: int, per: int) -> np.ndarray:
    """Leading ``per`` eigenvectors (by |eigenvalue|) of each packed direction in ``y``."""

    out = []
    for row in y:
        ev, vec = np.linalg.eigh(unpack_sym(row, n))
        order = np.argsort(-np.abs(ev), kind="stable")[:per]
        out.append(vec[:, order].T)
    return np.concatenate(out) if out else np.zeros((0, n))


def _pad_atoms(u_sel, coef, b: int, n: int, fill_pool):
    """Pad a short selection to ``b`` atoms with unused pool vectors (zero weights)."""

    if len(u_sel) >= b:
        return u_sel[:b], coef[:b]
    extra = []
    for v in fill_pool:
        if len(u_sel) + len(extra) >= b:
            break
        if all(abs(float(v @ q)) < 0.995 for q in u_sel) and all(
                abs(float(v @ q)) < 0.995 for q in extra):
            extra.append(v)
    j = 0
    while len(u_sel) + len(extra) < b:  # deterministic fallback: coordinate vectors
        e = np.zeros(n)
        e[j % n] = 1.0
        e[(j * 7 + 3) % n] += 0.5
        extra.append(unit_rows(e[None])[0])
        j += 1
    u_out = np.concatenate([u_sel, np.array(extra)])
    coef_out = np.concatenate([coef, np.zeros((len(extra), coef.shape[1]))])
    return u_out, coef_out


# --------------------------------------------------------------------------------------------
# Initializations
# --------------------------------------------------------------------------------------------


def cluster_groups(xp_groups, n_clusters: int, c_keep: int, max_size: int | None = None):
    """Greedy agglomerative clustering of groups by merged rank-``c_keep`` truncation loss.

    ``xp_groups`` is a list of ``(C0, P)`` packed ``X`` blocks.  The loss of a cluster is the
    squared Frobenius norm of the part of ``sum_r X_r^T X_r`` beyond its top ``c_keep``
    eigenvalues; each step merges the pair with the smallest loss increase.  Returns a list of
    sorted member lists (deterministic order: by first member).
    """

    blocks = [np.asarray(x, dtype=np.float64) for x in xp_groups]
    allx = np.concatenate(blocks)
    gram = allx @ allx.T
    offs = np.cumsum([0] + [len(x) for x in blocks])
    rows = [list(range(offs[i], offs[i + 1])) for i in range(len(blocks))]

    def tloss(members) -> float:
        idx = [j for m in members for j in rows[m]]
        ev = np.linalg.eigvalsh(gram[np.ix_(idx, idx)])[::-1]
        return float(np.sum(ev[c_keep:] ** 2))

    clusters = [[i] for i in range(len(blocks))]
    loss = [tloss(cl) for cl in clusters]
    cache: dict[tuple, float] = {}
    while len(clusters) > n_clusters:
        best = None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                if max_size and len(clusters[i]) + len(clusters[j]) > max_size:
                    continue
                key = (tuple(clusters[i]), tuple(clusters[j]))
                if key not in cache:
                    cache[key] = tloss(clusters[i] + clusters[j])
                d = cache[key] - loss[i] - loss[j]
                if best is None or d < best[0] - 1e-18:
                    best = (d, i, j)
        if best is None:
            raise ValueError("max_size too small for the requested cluster count")
        _, i, j = best
        merged = sorted(clusters[i] + clusters[j])
        ml = cache[(tuple(clusters[i]), tuple(clusters[j]))]
        clusters = [cl for k, cl in enumerate(clusters) if k not in (i, j)] + [merged]
        loss = [ls for k, ls in enumerate(loss) if k not in (i, j)] + [ml]
    order = sorted(range(len(clusters)), key=lambda k: clusters[k][0])
    return [clusters[k] for k in order]


def merge_init(u, w, r2: int, b2: int, c2: int, *, eig_per_dir: int = 3,
               max_size: int | None = None, clusters=None) -> dict:
    """Merge-before-drop initialization of shape ``(r2, b2, c2)`` from a fit ``(u, w)``.

    The atom pool of a cluster is its members' vectors; when it has fewer than ``b2`` vectors
    (or ``eig_per_dir < 0``) the leading ``|eig_per_dir|`` eigenvectors of each kept direction
    are added.  Returns ``{"U", "w", "clusters"}``; the weights are the per-cluster pursuit coefficients
    (refit them globally with :func:`solve_core` / ``refit_weights`` before the joint fit).
    """

    uh = unit_rows(u)
    w = np.asarray(w, dtype=np.float64)
    r, b, n = uh.shape
    c0 = w.shape[2]
    xp = packed_x(uh, w).reshape(r, c0, -1)
    if clusters is None:
        clusters = cluster_groups(list(xp), r2, c2, max_size=max_size)
    if len(clusters) != r2:
        raise ValueError(f"expected {r2} clusters, got {len(clusters)}")
    u2 = np.zeros((r2, b2, n))
    w2 = np.zeros((r2, b2, c2))
    for g, members in enumerate(clusters):
        xs = np.concatenate([xp[m] for m in members])
        ev, q = np.linalg.eigh(xs @ xs.T)
        order = np.argsort(-ev, kind="stable")[:c2]
        y = q[:, order].T @ xs  # (<=c2, P): sqrt(lambda) * eigen-direction
        if len(y) < c2:
            y = np.concatenate([y, np.zeros((c2 - len(y), y.shape[1]))])
        pool = np.concatenate([uh[m] for m in members])
        if len(pool) < b2 or eig_per_dir < 0:  # short pools also draw eigenvectors of y
            pool = np.concatenate([pool, _eig_pool(y, n, abs(eig_per_dir) or 3)])
        sel, coef = somp_atoms(y, pool, b2)
        us, cf = _pad_atoms(unit_rows(pool[sel]), coef, b2, n, unit_rows(pool))
        u2[g], w2[g] = us, cf
    return {"U": u2, "w": w2, "clusters": [list(map(int, c)) for c in clusters]}


def df_init(mp, r: int, b: int, c: int, *, eig_per_dir: int = 6) -> dict:
    """DF/eigen seed: top ``r*c`` eigen-directions of ``mp`` round-robin into ``r`` groups."""

    ev, vec = np.linalg.eigh(np.asarray(mp, dtype=np.float64))
    order = np.argsort(-ev, kind="stable")[: r * c]
    ev, vec = ev[order], vec[:, order]
    n = int(round((math.sqrt(8 * mp.shape[0] + 1) - 1) / 2))
    u = np.zeros((r, b, n))
    w = np.zeros((r, b, c))
    for g in range(r):
        ks = list(range(g, r * c, r))
        y = (vec[:, ks] * np.sqrt(np.maximum(ev[ks], 0.0))).T
        pool = _eig_pool(y, n, eig_per_dir)
        sel, coef = somp_atoms(y, pool, b)
        us, cf = _pad_atoms(unit_rows(pool[sel]), coef, b, n, _eig_pool(y, n, n))
        u[g], w[g] = us, cf
    return {"U": u, "w": w}


def offsets_from(u_old, w_old, woff_old, u_new, w_new, ridge: float = 1e-10) -> np.ndarray:
    """``Woff`` (``R' x C'``) whose ``sum Woff_rc X'_rc`` best matches the old one-body absorption."""

    x_old = packed_x(u_old, w_old)
    t0 = np.asarray(woff_old, dtype=np.float64).ravel() @ x_old
    x_new = packed_x(u_new, w_new)
    g = x_new @ x_new.T
    g += ridge * max(float(np.trace(g)) / len(g), 1e-30) * np.eye(len(g))
    sol = np.linalg.solve(g, x_new @ t0)
    return sol.reshape(np.asarray(w_new).shape[0], np.asarray(w_new).shape[2])


def perturb(u, w, scale: float, seed: int):
    """Seeded multiplicative noise on ``(u, w)`` (for multi-seed runs)."""

    rng = np.random.default_rng(int(seed))
    u = np.asarray(u, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    return (u + scale * rng.standard_normal(u.shape) * np.linalg.norm(u, axis=2, keepdims=True)
            / math.sqrt(u.shape[2]),
            w * (1.0 + scale * rng.standard_normal(w.shape)))


# --------------------------------------------------------------------------------------------
# Optimizers with checkpoints
# --------------------------------------------------------------------------------------------


class MaskedModel:
    """``FitModel`` restricted to ``mask`` (pinned-zero vector components) and/or w-only."""

    def __init__(self, model: FitModel, mask=None):
        self.model = model
        self.mask = None if mask is None else np.asarray(mask, bool)
        self.nu = model.nu

    def project(self, x):
        if self.mask is not None:
            x = x.copy()
            x[: self.nu] *= self.mask.ravel()
        return x

    def fg(self, x):
        f, g = self.model.fg(self.project(x))
        if self.mask is not None:
            g = g.copy()
            g[: self.nu] *= self.mask.ravel()
        return f, g


def _err(f) -> float:
    return 1e3 * math.sqrt(max(float(f), 0.0))


def normalize_state(u, w):
    """Unit vectors with a fixed sign (largest component of each row positive)."""

    uh = unit_rows(u)
    idx = np.argmax(np.abs(uh), axis=2)
    sgn = np.sign(np.take_along_axis(uh, idx[..., None], axis=2))
    sgn[sgn == 0] = 1.0
    return uh * sgn, np.asarray(w, dtype=np.float64)


def save_state(path, u, w, woff, err2, history, extra=None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    payload = {"U": u, "w": w, "Woff": woff, "err2": err2,
               "history": np.asarray([] if history is None else history,
                                     dtype=np.float64).reshape(-1, 3)}
    if extra:
        payload.update(extra)
    np.savez(tmp, **payload)
    os.replace(tmp, path)


def _with_mask(extra, mask):
    """Checkpoint extras plus the top-level ``mask`` key (booleans) when there is a mask: the
    key every masked CPU and GPU checkpoint carries (:func:`vqcc.dfthcsos_lmstate.state_mask`)."""

    if mask is None:
        return extra
    return {**(extra or {}), "mask": np.asarray(mask) != 0}


def lbfgs_fit(m, u, w, iters: int, *, chunk: int = 500, mask=None, woff=None,
              ckpt=None, history=None, log=print, maxcor: int = 30,
              min_rel_gain: float = 0.0, model: FitModel | None = None):
    """Joint L-BFGS in chunks of ``chunk`` iterations (state saved to ``ckpt`` after each).

    Returns ``(U, w, err2_mHa, history)``; ``history`` rows are ``(iteration, err2, seconds)``.
    Stops early when a chunk improves err2 by less than ``min_rel_gain`` (relative).

    Resume is a *warm restart*, not a continuation: the checkpoint holds the parameters (signs
    normalized) and the history, but not SciPy's curvature pairs, so every chunk (and a run
    resumed from ``ckpt``) starts L-BFGS-B with an empty memory.  A resumed run therefore
    follows a different trajectory than an uninterrupted one (it is still deterministic).
    """

    from scipy.optimize import minimize

    r, b, c = np.asarray(w).shape
    model = model or FitModel(m, r, b, c)
    mm = MaskedModel(model, mask)
    hist = [] if history is None else [tuple(h) for h in np.asarray(history).reshape(-1, 3)]
    it0 = int(hist[-1][0]) if hist else 0
    t_off = float(hist[-1][2]) if hist else 0.0
    woff = np.zeros((r, c)) if woff is None else np.asarray(woff)
    u, w = normalize_state(u, w)
    x = mm.project(model.pack(u, w))
    e = _err(mm.fg(x)[0])
    t0 = time.time()
    done = 0
    while done < iters:
        n_it = min(chunk, iters - done)
        res = minimize(mm.fg, x, jac=True, method="L-BFGS-B",
                       options={"maxiter": n_it, "maxcor": maxcor, "ftol": 1e-16,
                                "gtol": 1e-14})
        x = mm.project(res.x)
        uu, ww = model.unpack(x)
        uu, ww = normalize_state(uu, ww)
        x = mm.project(model.pack(uu, ww))
        e_new = _err(res.fun)
        done += max(int(res.nit), 1)
        hist.append((it0 + done, e_new, t_off + time.time() - t0))
        log(f"  lbfgs it {it0 + done} err2 {e_new:.4f} mHa ({t_off + time.time() - t0:.0f}s)")
        if ckpt:
            save_state(ckpt, uu, ww, woff, e_new, hist, extra=_with_mask(None, mask))
        gain = (e - e_new) / max(e, 1e-30)
        e = e_new
        if res.nit < n_it or gain < min_rel_gain:
            break
    uu, ww = normalize_state(*model.unpack(x))
    return uu, ww, e, hist


def adam_fit(m, u, w, steps: int, *, lr: float = 2e-3, lr_end: float = 1e-4,
             ckpt=None, every: int = 500, mask=None, woff=None, history=None, log=print,
             state=None, model: FitModel | None = None, state_out: dict | None = None):
    """Adam on ``(U, w)`` with cosine-decayed step ``lr -> lr_end`` (``U`` rows renormalized each
    step; the ``w`` step is scaled by the RMS of ``w``).  Returns the best point seen.

    Checkpoints (every ``every`` steps and at the end) hold the CURRENT iterate as ``U``/``w``/
    ``err2`` plus the optimizer state ``adam_m1``, ``adam_m2``, ``adam_t``, ``adam_total`` (the
    schedule horizon), ``adam_wscale`` and ``adam_x`` (the raw packed iterate), and the best point
    separately (``adam_best_x``/``adam_best_f`` and, sign-normalized, ``best_U``/``best_w``/
    ``best_err2``).  ``state`` is such a checkpoint dict (or a legacy ``(m1, m2, t)`` tuple):
    with the new keys the run continues exactly where it stopped (same iterate, moments, step
    scale, best point and schedule; an unfinished schedule is resumed up to its own horizon,
    at most ``steps`` more steps), so an interrupted-and-resumed run equals an uninterrupted one.
    Legacy states start a new schedule of ``steps`` steps from ``(u, w)``.  ``state_out``, if
    given, is filled with the final checkpoint's optimizer keys."""

    r, b, c = np.asarray(w).shape
    model = model or FitModel(m, r, b, c)
    mm = MaskedModel(model, mask)
    hist = [] if history is None else [tuple(h) for h in np.asarray(history).reshape(-1, 3)]
    it0 = int(hist[-1][0]) if hist else 0
    t_off = float(hist[-1][2]) if hist else 0.0
    woff = np.zeros((r, c)) if woff is None else np.asarray(woff)
    if isinstance(state, (tuple, list)):
        state = {"adam_m1": state[0], "adam_m2": state[1], "adam_t": state[2]}
    exact = state is not None and "adam_x" in state
    if exact:
        x = np.asarray(state["adam_x"], dtype=np.float64).copy()
        wscale = float(state["adam_wscale"])
    else:
        u, w = normalize_state(u, w)
        x = mm.project(model.pack(u, w))
        wscale = float(np.sqrt(np.mean(np.asarray(w) ** 2))) or 1.0
    m1 = np.zeros_like(x) if state is None else np.asarray(state["adam_m1"], np.float64).copy()
    m2 = np.zeros_like(x) if state is None else np.asarray(state["adam_m2"], np.float64).copy()
    t = 0 if state is None else int(state["adam_t"])
    t_start = t
    step_scale = np.concatenate([np.ones(model.nu), np.full(x.size - model.nu, wscale)])
    beta1, beta2, eps = 0.9, 0.999, 1e-12
    t0 = time.time()
    best = (float("inf"), x)
    total = t + int(steps)
    stop = total
    if exact:
        best = (float(state["adam_best_f"]), np.asarray(state["adam_best_x"], np.float64).copy())
        horizon = int(state["adam_total"])
        if t < horizon:  # interrupted schedule: finish it (never more than ``steps`` steps)
            total, stop = horizon, min(horizon, t + int(steps))
    f = float("nan")

    def resume_keys(fx):
        # adam_best_* is the optimizer's own record (points evaluated before a step); best_* is
        # the better of it and the current iterate ``x`` (loss ``fx``), i.e. what a run that
        # ended here would return
        fb, xb = (fx, x) if fx < best[0] else best
        bu, bw = normalize_state(*model.unpack(xb))
        return {"adam_m1": m1, "adam_m2": m2, "adam_t": t, "adam_total": total,
                "adam_wscale": wscale, "adam_x": x, "adam_best_x": best[1],
                "adam_best_f": best[0], "best_U": bu, "best_w": bw, "best_err2": _err(fb)}

    while t < stop:
        f, g = mm.fg(x)
        if f < best[0]:
            best = (f, x.copy())
        t += 1
        m1 = beta1 * m1 + (1 - beta1) * g
        m2 = beta2 * m2 + (1 - beta2) * g * g
        mh = m1 / (1 - beta1 ** t)
        vh = m2 / (1 - beta2 ** t)
        frac = min(1.0, t / max(total, 1))
        a = lr_end + 0.5 * (lr - lr_end) * (1 + math.cos(math.pi * frac))
        x = x - a * step_scale * mh / (np.sqrt(vh) + eps * np.maximum(step_scale, 1e-30))
        uu, ww = model.unpack(x)
        uu = unit_rows(uu)
        x = mm.project(model.pack(uu, ww))
        if t % every == 0 or t == stop:
            fx = mm.fg(x)[0]
            fb = min(best[0], fx)
            hist.append((it0 + t - t_start, _err(fb), t_off + time.time() - t0))
            log(f"  adam step {t} err2 {_err(f):.4f} best {_err(fb):.4f} mHa "
                f"({t_off + time.time() - t0:.0f}s)")
            if ckpt:
                save_state(ckpt, *normalize_state(*model.unpack(x)), woff, _err(fx), hist,
                           extra=_with_mask(resume_keys(fx), mask))
    fl = mm.fg(x)[0]
    if state_out is not None:
        state_out.clear()
        state_out.update(resume_keys(fl))
    if fl < best[0]:
        best = (fl, x)
    bu, bw = normalize_state(*model.unpack(best[1]))
    return bu, bw, _err(best[0]), hist


class GNModel:
    """Gauss-Newton pieces of the packed loss ``||Xp^T Xp - Mp||^2`` (``Xp``: ``R*C x P``).

    Variables are unit vectors ``uh`` (``R x B x N``, steps tangent to the sphere) and ``w``.
    ``jvp`` maps a step to ``dXp``, ``vjp`` maps an ``Xp``-gradient back, and the GN Hessian
    action in ``Xp`` space is ``4 (Xp dXp^T Xp + Xp Xp^T dXp)``: only ``R*C x R*C`` products,
    so a GN matvec costs a fraction of one loss evaluation (whose cost is ``Xp Mp``).
    """

    def __init__(self, mp, m2: float, r: int, b: int, c: int):
        self.mp, self.m2 = np.asarray(mp), float(m2)
        self.R, self.B, self.C = int(r), int(b), int(c)
        p = self.mp.shape[0]
        self.N = int(round((math.sqrt(8 * p + 1) - 1) / 2))
        self.iu, self.scale = _packing(self.N)

    def atoms(self, uh):
        return uh[..., self.iu[0]] * uh[..., self.iu[1]] * self.scale

    def xp(self, uh, w):
        return np.einsum("rbc,rbp->rcp", w, self.atoms(uh), optimize=True)

    def loss_grad(self, uh, w):
        """``(loss, Xp, gradient wrt Xp)``."""

        xp = self.xp(uh, w).reshape(self.R * self.C, -1)
        xm = xp @ self.mp
        g = xp @ xp.T
        f = float(np.sum(g * g) - 2.0 * np.sum(xm * xp) + self.m2)
        return f, xp, 4.0 * (g @ xp - xm)

    def loss(self, uh, w) -> float:
        xp = self.xp(uh, w).reshape(self.R * self.C, -1)
        g = xp @ xp.T
        return float(np.sum(g * g) - 2.0 * np.sum((xp @ self.mp) * xp) + self.m2)

    def jvp(self, uh, w, k, du, dw):
        dk = (du[..., self.iu[0]] * uh[..., self.iu[1]]
              + uh[..., self.iu[0]] * du[..., self.iu[1]]) * self.scale
        return (np.einsum("rbc,rbp->rcp", dw, k, optimize=True)
                + np.einsum("rbc,rbp->rcp", w, dk, optimize=True)).reshape(self.R * self.C, -1)

    def vjp(self, uh, w, k, gx):
        r, c, n = self.R, self.C, self.N
        gx = gx.reshape(r, c, -1)
        gw = np.einsum("rcp,rbp->rbc", gx, k, optimize=True)
        gm = np.zeros((r, c, n, n))
        half = gx / self.scale
        gm[:, :, self.iu[0], self.iu[1]] = half
        gm[:, :, self.iu[1], self.iu[0]] = half
        t = np.einsum("rcpq,rbq->rcbp", gm, uh, optimize=True)
        gu = 2.0 * np.einsum("rcbp,rbc->rbp", t, w, optimize=True)
        gu -= uh * np.sum(uh * gu, axis=2, keepdims=True)
        return gu, gw


# The versioned LM checkpoint schema lives in vqcc.dfthcsos_lmstate (shared with the GPU fitter).
LM_STATE_VERSION = lmstate.LM_STATE_VERSION
_lm_config = lmstate.lm_config
_check_lm_config = lmstate.check_lm_config
_short = lmstate._short


def lm_fit(m, u, w, iters: int, *, cg_iters: int = 40, lam: float = 1e-2, ckpt=None,
           every: int = 10, woff=None, history=None, log=print, mask=None,
           model: FitModel | None = None, max_seconds: float | None = None,
           state=None, state_out: dict | None = None,
           lambda_penalty: float = 0.0, penalty_eps: float = 1e-8, frozen=None):
    """Levenberg-Marquardt (Gauss-Newton + CG inner solves) on ``(unit U, w)``.

    ``lambda_penalty`` (``mu``) adds ``mu/4 * sum_rc (sum_b sqrt(w_rbc^2 + eps))^2`` (a smooth
    proxy of the LCU norm ``Lambda_h2`` without the offset term) as an extra residual block;
    err2 in the log/history is the fit error alone, ``lam_h2`` the proxy.

    Each outer step solves ``(H_GN + lam diag(H_GN)) v = -g`` by ``cg_iters`` Jacobi-
    preconditioned conjugate-gradient steps (diagonal: exact for ``w``, a per-atom scalar for
    ``U``), takes ``U <- normalize(U + dU)``,
    ``w <- w + dw`` if the loss decreases (``lam`` /3) or rejects it (``lam`` x4).  ``mask``
    pins vector components to zero.  Deterministic.  Returns ``(U, w, err2, history)``.

    Checkpoints (every ``every`` steps and when the loop ends) also hold the damping
    ``lm_lam``, the cumulative step counter ``lm_step``, the raw iterate ``lm_U``/``lm_w`` and
    (state version ``lm_version`` = :data:`LM_STATE_VERSION`) the objective/configuration the
    damping belongs to: ``lm_lambda_penalty``, ``lm_penalty_eps``, ``lm_cg_iters``, the
    ``lm_frozen`` row mask and the ``lm_mask`` component mask.  ``state`` (such a checkpoint
    dict) resumes from them, so an interrupted-and-resumed run equals an uninterrupted one; the
    resume raises ``ValueError`` if the call's configuration differs from the stored one (a
    different objective must start a new LM run: pass ``state=None``, e.g. ``--lm-restart``) or
    if the LM keys carry no version (pre-versioning files cannot be validated).  Without LM keys
    (older state files) the run starts from ``(u, w)`` with the ``lam`` argument, as before.
    The schema (write and validation) is :mod:`vqcc.dfthcsos_lmstate`, shared with the GPU
    ``lm_fit_gpu``: a checkpoint from either fitter resumes on the other.
    ``state_out``, if given, is filled with the final optimizer keys.  With a ``mask`` the
    checkpoints also carry it as the top-level ``mask`` key (as the GPU fitters' do).
    """

    r, b, c = np.asarray(w).shape
    model = model or FitModel(m, r, b, c)
    gn = GNModel(packed_target(model), model.M2, r, b, c)
    msk = None if mask is None else np.asarray(mask, dtype=np.float64)
    fz = None if frozen is None else (~np.asarray(frozen, bool))[..., None].astype(np.float64)
    hist = [] if history is None else [tuple(h) for h in np.asarray(history).reshape(-1, 3)]
    it0 = int(hist[-1][0]) if hist else 0
    t_off = float(hist[-1][2]) if hist else 0.0
    woff = np.zeros((r, c)) if woff is None else np.asarray(woff)
    step0 = 0
    cfg = _lm_config(r, b, np.shape(u)[-1], lambda_penalty, penalty_eps, cg_iters, frozen, mask)
    if lmstate.has_lm_state(state):
        _check_lm_config(state, cfg)
        uh = np.asarray(state["lm_U"], dtype=np.float64).copy()
        w = np.asarray(state["lm_w"], dtype=np.float64).copy()
        lam = float(state["lm_lam"])
        step0 = int(state["lm_step"])
    else:
        uh, w = normalize_state(u, w)
        if msk is not None:
            uh = unit_rows(uh * msk)
        w = np.asarray(w, dtype=np.float64).copy()
    mu = float(lambda_penalty)

    def pen(wv):
        phi = np.sqrt(wv * wv + penalty_eps)
        sc = phi.sum(axis=1)  # (r, c)
        return 0.25 * mu * float(np.sum(sc * sc)), sc, wv / phi

    f, xp, gx = gn.loss_grad(uh, w)
    pf, ps, pd = pen(w)
    t0 = time.time()

    def resume_keys(done):
        return lmstate.lm_resume_keys(lam, step0 + done, uh, w, cfg)

    step = 0
    for step in range(1, int(iters) + 1):
        k = gn.atoms(uh)
        gram = xp @ xp.T
        gu, gw = gn.vjp(uh, w, k, gx)
        if mu:
            gw = gw + 0.5 * mu * ps[:, None, :] * pd
        if msk is not None:
            gu = gu * msk
        if fz is not None:
            gu = gu * fz
        # Jacobi preconditioner = diagonal of the GN Hessian: exact for w,
        # 4[(Xp_rc.K_rb)^2 + |Xp_rc|^2]; for u a per-atom scalar 8 sum_c w^2 |Xp_rc|^2
        xr = xp.reshape(r, c, -1)
        xn = np.sum(xr * xr, axis=2)  # (r, c)
        xk = np.einsum("rcp,rbp->rbc", xr, k, optimize=True)
        dw_diag = 4.0 * (xk * xk + xn[:, None, :]) + 0.5 * mu * pd * pd
        du_diag = 8.0 * np.einsum("rbc,rc->rb", w * w, xn)[..., None] * np.ones_like(uh)
        floor = 1e-12 * max(float(dw_diag.max()), float(du_diag.max()), 1e-300)
        dw_diag = np.maximum(dw_diag, floor)
        du_diag = np.maximum(du_diag, floor)

        def hv(du, dw):
            if msk is not None:
                du = du * msk
            if fz is not None:
                du = du * fz
            dx = gn.jvp(uh, w, k, du, dw)
            hx = 4.0 * ((xp @ dx.T) @ xp + gram @ dx)
            hu, hw = gn.vjp(uh, w, k, hx)
            if msk is not None:
                hu = hu * msk
            if fz is not None:
                hu = hu * fz
            if mu:
                hw = hw + 0.5 * mu * pd * np.sum(pd * dw, axis=1, keepdims=True)
            return hu + lam * du_diag * du, hw + lam * dw_diag * dw

        if fz is not None:
            du_diag = np.where(fz > 0, du_diag, 1.0)
        while True:
            # preconditioned CG on (H + lam diag(H)) v = -g
            vu, vw = np.zeros_like(uh), np.zeros_like(w)
            ru, rw = -gu, -gw
            pre_u, pre_w = 1.0 / ((1.0 + lam) * du_diag), 1.0 / ((1.0 + lam) * dw_diag)
            zu, zw = ru * pre_u, rw * pre_w
            pu, pw = zu.copy(), zw.copy()
            rz = float(np.sum(ru * zu) + np.sum(rw * zw))
            rz0 = rz
            for _ in range(int(cg_iters)):
                au, aw = hv(pu, pw)
                pap = float(np.sum(pu * au) + np.sum(pw * aw))
                if pap <= 0:
                    break
                alpha = rz / pap
                vu += alpha * pu
                vw += alpha * pw
                ru -= alpha * au
                rw -= alpha * aw
                zu, zw = ru * pre_u, rw * pre_w
                rz_new = float(np.sum(ru * zu) + np.sum(rw * zw))
                if rz_new < 1e-14 * rz0:
                    break
                pu = zu + (rz_new / rz) * pu
                pw = zw + (rz_new / rz) * pw
                rz = rz_new
            if fz is not None:
                vu = vu * fz
            uh_t = unit_rows(uh + vu)
            if fz is not None:  # frozen rows keep their exact (grid) values
                uh_t = np.where(fz > 0, uh_t, uh)
            w_t = w + vw
            f_t = gn.loss(uh_t, w_t)
            pf_t = pen(w_t)[0] if mu else 0.0
            if f_t + pf_t < f + pf:
                uh, w = uh_t, w_t
                f, xp, gx = gn.loss_grad(uh, w)
                pf, ps, pd = pen(w)
                lam = max(lam / 3.0, 1e-9)
                break
            lam *= 4.0
            if lam > 1e6:
                break
        stopping = lam > 1e6 or bool(max_seconds and time.time() - t0 > max_seconds)
        if step % every == 0 or step == iters or stopping:
            hist.append((it0 + step, _err(f), t_off + time.time() - t0))
            lam_h2 = 0.25 * float(np.sum(np.abs(w).sum(axis=1) ** 2))
            log(f"  lm step {it0 + step} err2 {_err(f):.4f} mHa lam_h2 {lam_h2:.1f} "
                f"lam {lam:.2e} ({t_off + time.time() - t0:.0f}s)")
            if ckpt:
                save_state(ckpt, *normalize_state(uh, w), woff, _err(f), hist,
                           extra=_with_mask(resume_keys(step), mask))
        if stopping:
            break
    if state_out is not None:
        state_out.clear()
        state_out.update(resume_keys(step))
    uu, ww = normalize_state(uh, w)
    return uu, ww, _err(f), hist


def grid_vectors(u, tree, brot: int, gauge: bool = True, aware: int = 0):
    """Decoded angle-grid vectors and words (root sign gauge if ``gauge``).

    ``aware=0``: nearest words; ``aware=k > 0``: the error-aware projector quantizer
    ``quantize_vectors(radius=k)`` (never worse than nearest rounding per row).
    """

    from vqcc import dfthcsos_words as wm

    uh = sign_gauge_root(unit_rows(u)) if gauge else unit_rows(u)
    r, b, n = uh.shape
    if aware:
        words = wm.quantize_vectors(uh.reshape(-1, n), tree, int(brot), radius=int(aware),
                                    try_global_sign=False)
    else:
        words = wm.angles_to_words(wm.vectors_to_angles(uh.reshape(-1, n), tree), int(brot))
    vec = wm.words_to_vectors(words, tree, int(brot)).reshape(r, b, n)
    return vec, words.reshape(r, b, n - 1)


LMQ_STATE_VERSION = 1


def intended_zero_words(u, tree, tol: float = 1e-12) -> np.ndarray:
    """``(R, B, N-1)`` booleans: angles of ``u`` (rows, verifier decoder convention on
    ``tree``) that are exactly zero (``|theta/pi| <= tol``), the explicit-tree sparsity contract
    of ``build_table`` (zero component on a star tree <=> zero word)."""

    from vqcc import dfthcsos_words as wm

    u = np.asarray(u, dtype=np.float64)
    r, b, n = u.shape
    ang = wm.vectors_to_angles(u.reshape(-1, n), tree).reshape(r, b, n - 1)
    return np.abs(ang) <= float(tol)


def zero_word_component_mask(zero_words, tree) -> np.ndarray:
    """``(R, B, N)`` component mask (False = pinned to zero) implied by intended zero words.

    Undoing the Givens rotations in reverse tree order folds the whole subtree of ``child`` into
    it before edge ``(parent, child)`` is undone (parents precede children), so that angle is
    zero only if every component of the child's subtree is zero: those components are pinned
    (exactly the zero component of a star tree)."""

    zw = np.asarray(zero_words, bool)
    edges = np.asarray(tree, dtype=np.int64)
    n = edges.shape[0] + 1
    kids: dict[int, list[int]] = {}
    for par, ch in edges:
        kids.setdefault(int(par), []).append(int(ch))
    sub = np.zeros((n - 1, n), bool)
    for e in range(n - 2, -1, -1):  # children's edges come later: fill bottom-up
        ch = int(edges[e, 1])
        sub[e, ch] = True
        for gc in kids.get(ch, []):
            sub[e] |= sub[int(np.flatnonzero(edges[:, 1] == gc)[0])]
    pinned = (zw[..., :, None] & sub[None, None]).any(axis=2)
    return ~pinned


def _sha(*arrays) -> str:
    import hashlib

    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str((a.dtype.str, a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def lm_quantize(m, u, w, tree, brot: int, *, stages: int = 8, steps: int = 15,
                cg_iters: int = 40, lambda_penalty: float = 0.0, log=print, ckpt=None,
                woff=None, model: FitModel | None = None, polish_rounds: int = 0,
                polish_frac: float = 0.05, polish_steps: int = 15, gauge: bool = True,
                aware: int = 0, keep_zeros: bool | None = None, state=None):
    """Progressive row quantization with LM refits on the exact packed loss (= error_2).

    Rows (vectors) are snapped to their nearest angle-grid vectors in ``stages`` batches,
    most sensitive first (``|u_grid - u| * |w_rb|``); after each batch the unfrozen vectors
    and all weights are refitted by :func:`lm_fit` (``steps`` LM steps) and the remaining rows'
    grid points recomputed.  Returns ``(U_grid, w, words (R x B x N-1), err2, log rows)``.
    Progressive freezing with refits is Ahmed Berat Ozer's published technique; our code.

    ``polish_rounds`` then repeats: unfreeze the ``polish_frac`` not yet tried rows with the
    largest loss gradient, refit them (``polish_steps`` LM steps) and re-snap; kept only if the grid error
    decreases (deterministic).  ``gauge=False`` skips the root sign gauge (keeps vectors that
    are already on a non-star grid exactly on it); ``aware`` selects the row quantizer of
    :func:`grid_vectors`.

    ``keep_zeros`` (default: ``gauge``, i.e. an explicit tree, the ``build_table`` contract)
    captures the intended zero words of the input once (:func:`intended_zero_words`), pins the
    implied vector components in every continuous LM refit (:func:`zero_word_component_mask`),
    forces those words to zero at every snap, and asserts they are zero at the end.

    ``ckpt`` (saved after every stage and polish round) holds the usual ``U, w, frozen, words``
    plus a versioned resume state (``lmq_*``: configuration, source fingerprint, stage/polish
    cursor and the exact iterate); ``state`` (that checkpoint as a dict) resumes it, so an
    interrupted-and-resumed run equals an uninterrupted one (``ValueError`` on a different
    configuration or source).  Each stage's LM refit starts fresh, so no inner LM state is
    needed.
    """

    from vqcc import dfthcsos_words as wm

    r, b, c = np.asarray(w).shape
    model = model or FitModel(m, r, b, c)
    sg = sign_gauge_root if gauge else (lambda v: v)
    tree = np.asarray(tree, dtype=np.int64)
    keep_zeros = bool(gauge) if keep_zeros is None else bool(keep_zeros)
    uh = sg(unit_rows(u))
    w = np.asarray(w, dtype=np.float64).copy()
    n = uh.shape[2]
    zero_words = intended_zero_words(uh, tree) if keep_zeros else np.zeros((r, b, n - 1), bool)
    has_zeros = bool(zero_words.any())
    cmask = zero_word_component_mask(zero_words, tree) if has_zeros else None
    if cmask is not None:
        uh = unit_rows(uh * cmask)
    cfg = {"lmq_version": np.asarray(LMQ_STATE_VERSION), "lmq_brot": np.asarray(int(brot)),
           "lmq_stages": np.asarray(int(stages)), "lmq_steps": np.asarray(int(steps)),
           "lmq_cg_iters": np.asarray(int(cg_iters)),
           "lmq_lambda_penalty": np.asarray(float(lambda_penalty)),
           "lmq_polish_rounds": np.asarray(int(polish_rounds)),
           "lmq_polish_frac": np.asarray(float(polish_frac)),
           "lmq_polish_steps": np.asarray(int(polish_steps)),
           "lmq_gauge": np.asarray(bool(gauge)), "lmq_aware": np.asarray(int(aware)),
           "lmq_keep_zeros": np.asarray(keep_zeros), "lmq_tree": tree,
           "lmq_zero_words": zero_words,
           "lmq_source_sha256": np.asarray(_sha(np.asarray(u, np.float64),
                                                np.asarray(w, np.float64)))}

    def lm(uu, ww, nsteps, fr):
        return lm_fit(m, uu, ww, nsteps, cg_iters=cg_iters, frozen=fr, mask=cmask,
                      lambda_penalty=lambda_penalty, log=lambda *_: None, model=model)

    def snap(v):
        grid, words = grid_vectors(v, tree, brot, gauge, aware)
        if has_zeros:
            words = np.where(zero_words, 0, words)
            grid = wm.words_to_vectors(words.reshape(-1, n - 1), tree, int(brot)).reshape(v.shape)
        return grid, words

    frozen = np.zeros((r, b), bool)
    store_v = np.zeros_like(uh)
    store_w = np.zeros(uh.shape[:2] + (uh.shape[2] - 1,), dtype=np.int64)
    tried = np.zeros((r, b), bool)
    per = int(math.ceil(r * b / max(1, int(stages))))
    rows: list = []
    st0 = pr0 = 0
    e_cur = None
    if state is not None:
        _check_lmq_state(state, cfg)
        uh = np.asarray(state["lmq_uh"], np.float64).copy()
        w = np.asarray(state["lmq_w"], np.float64).copy()
        frozen = np.asarray(state["lmq_frozen"], bool).copy()
        store_v = np.asarray(state["lmq_store_v"], np.float64).copy()
        store_w = np.asarray(state["lmq_store_w"], np.int64).copy()
        tried = np.asarray(state["lmq_tried"], bool).copy()
        st0, pr0 = int(state["lmq_stage"]), int(state["lmq_polish"])
        rows = [tuple(x) for x in np.asarray(state["lmq_rows"]).reshape(-1, 4).tolist()]
        rows = [(int(a), int(bb), float(cc), float(d)) for a, bb, cc, d in rows]
        if int(state["lmq_stages_done"]):
            e_cur = float(state["lmq_e_cur"])
        log(f"  quantize b{brot}: resume at stage {st0}, polish round {pr0} "
            f"(frozen {int(frozen.sum())}/{r * b})")

    def save(stage_done, polish_done, stages_done, cur_u, err, frozen_out):
        if not ckpt:
            return
        extra = {"frozen": frozen_out, "words": store_w, **cfg,
                 "lmq_stage": np.asarray(stage_done), "lmq_polish": np.asarray(polish_done),
                 "lmq_stages_done": np.asarray(bool(stages_done)),
                 "lmq_e_cur": np.asarray(np.nan if e_cur is None else e_cur),
                 "lmq_uh": uh, "lmq_w": w, "lmq_frozen": frozen, "lmq_store_v": store_v,
                 "lmq_store_w": store_w, "lmq_tried": tried,
                 "lmq_rows": np.asarray(rows, dtype=np.float64).reshape(-1, 4)}
        save_state(ckpt, cur_u, w, np.zeros((r, c)) if woff is None else woff, err, [],
                   extra=extra)

    stages_done = state is not None and bool(int(state["lmq_stages_done"]))
    if not stages_done:
        for st in range(st0, int(stages)):
            grid, words = snap(uh)
            sens = np.linalg.norm(grid - uh, axis=2) * np.linalg.norm(w, axis=2)
            sens[frozen] = -1.0
            order = np.argsort(-sens.ravel(), kind="stable")
            pick = [i for i in order if not frozen.flat[i]][:per]
            if not pick:
                break
            new = np.zeros((r, b), bool)
            new.flat[pick] = True
            store_v[new], store_w[new] = grid[new], words[new]
            frozen |= new
            uh = np.where(frozen[..., None], store_v, uh)
            e_snap = model.err_mha(uh, w)
            if steps:
                uh, w, _, _ = lm(uh, w, steps, frozen)
            # exact grid values for frozen rows; the root gauge for the others
            uh = np.where(frozen[..., None], store_v, sg(uh))
            e = model.err_mha(uh, w)
            rows.append((st + 1, int(frozen.sum()), e_snap, e))
            save(st + 1, 0, False, uh, e, frozen)
            log(f"  quantize b{brot} stage {st + 1}: frozen {int(frozen.sum())}/{r * b} "
                f"snap {e_snap:.3f} -> refit {e:.3f} mHa")
        e_cur = model.err_mha(store_v, w)
        save(int(stages), 0, True, store_v, e_cur, np.ones((r, b), bool))
    gn = GNModel(packed_target(model), model.M2, r, b, c)
    nfree = max(1, int(round(polish_frac * r * b)))
    for pr in range(pr0, int(polish_rounds)):
        _, _, gx = gn.loss_grad(store_v, w)
        gu, _ = gn.vjp(store_v, w, gn.atoms(store_v), gx)
        score = np.linalg.norm(gu, axis=2)
        if (~tried).sum() < nfree:
            tried[:] = False
        score[tried] = -1.0  # rejected / used rows wait until every row had a turn
        pick = np.argsort(-score.ravel(), kind="stable")[:nfree]
        tried.flat[pick] = True
        fr = np.ones((r, b), bool)
        fr.flat[pick] = False
        uu, ww, _, _ = lm(store_v, w, polish_steps, fr)
        uu = np.where(fr[..., None], store_v, sg(uu))
        grid, words = snap(uu)
        trial_v = np.where(fr[..., None], store_v, grid)
        trial_w = np.where(fr[..., None], store_w, words)
        uu2, ww2, _, _ = lm(trial_v, ww, 3, np.ones((r, b), bool))
        e_new = model.err_mha(trial_v, ww2)
        ok = e_new < e_cur - 1e-9
        if ok:
            store_v, store_w, w, e_cur = trial_v, trial_w, ww2, e_new
        rows.append((int(stages) + pr + 1, int(r * b), e_new, e_cur))
        save(int(stages), pr + 1, True, store_v, e_cur, np.ones((r, b), bool))
        log(f"  polish b{brot} round {pr + 1}: {nfree} rows -> {e_new:.3f} "
            f"({'kept' if ok else 'rejected'}), best {e_cur:.3f} mHa")
    if has_zeros and np.any(store_w[zero_words] != 0):
        raise AssertionError("lm_quantize changed an intended zero word")
    return store_v, w, store_w, model.err_mha(store_v, w), rows


def _check_lmq_state(state, cfg: dict) -> None:
    if "lmq_version" not in state:
        raise ValueError("not an lm_quantize resume state (no lmq_version)")
    ver = int(np.asarray(state["lmq_version"]))
    if ver != LMQ_STATE_VERSION:
        raise ValueError(f"lm_quantize state version {ver}, this code reads {LMQ_STATE_VERSION}")
    bad = [k[4:] for k, v in cfg.items() if k != "lmq_version"
           and (np.shape(state[k]) != np.shape(v) or not np.array_equal(np.asarray(state[k]), v))]
    if bad:
        raise ValueError("lm_quantize state was written with a different configuration or "
                         "source (" + ", ".join(bad) + "); rerun from scratch or use the same "
                         "arguments and input")


# --------------------------------------------------------------------------------------------
# Cost prediction
# --------------------------------------------------------------------------------------------


def predict_shape(heur: dict, r: int, b: int, brot: int, *, lambda_eff: float = 49.05,
                  n: int = 76, j: int | None = None, words=None, loader_per_circuit=None,
                  limit: int = 3) -> list[dict]:
    """Best ``(J, anc)`` rows for a shape at ``brot`` with ``heur = plan.heuristic(...)``.

    The loader is the calibrated dense model scaled to ``L = n + r*b`` addresses, the exact
    count of ``words`` if given, or ``loader_per_circuit`` (a callable ``(J, anc) -> list`` of
    per-circuit Toffolis, e.g. a sparsity model).  Adds ``score`` and ``ratio``.
    """

    from vqcc import dfthcsos_plan as plan

    num = n + r * b
    if loader_per_circuit is None:
        rows = plan.table(brot, num, j=j, heur=heur, words=words, exact_top=4 if words is not None else 0)
    else:
        rows = []
        sel = plan.selection_bits(num)
        for jj in ([j] if j else range(1, plan.NUM_ANGLES + 1)):
            for anc in range(plan.MIN_ANCILLA, 12):
                if sel + jj * brot + anc > plan.QUBIT_CAP:
                    continue
                per = loader_per_circuit(jj, anc)
                if per is None:
                    continue
                t_total = 2 * float(sum(per)) + heur["T"]
                q_total = heur["persistent"] + jj * brot + max(heur["temporary"], anc)
                rows.append({"J": jj, "anc": anc, "K": math.ceil(plan.NUM_ANGLES / jj),
                             "qubits": sel + jj * brot + anc, "T": t_total, "Q": q_total,
                             "product": t_total * q_total})
        rows.sort(key=lambda x: (x["product"], x["anc"], x["J"]))
    out = []
    for row in rows[:limit]:
        row = dict(row)
        row["score"] = lambda_eff * row["product"]
        row["ratio"] = REFERENCE_SCORE / row["score"]
        row["heuristic_T"] = heur["T"]
        out.append(row)
    return out


# --------------------------------------------------------------------------------------------
# Sparsity diagnostics and orderings
# --------------------------------------------------------------------------------------------


def sign_gauge_root(u, root: int = 0):
    """Flip each row so that its ``root`` component is >= 0 (zero angle <=> zero component on a
    star tree rooted at ``root``)."""

    u = np.asarray(u, dtype=np.float64)
    sgn = np.where(u[..., root:root + 1] < 0, -1.0, 1.0)
    return u * sgn


def file_activity(words, batch_size: int) -> np.ndarray:
    """``(K, L)`` booleans: delta row of address ``a`` in file ``k`` is nonzero."""

    from vqcc.dfthcsos_qrom import delta_tables

    d = delta_tables(np.asarray(words, dtype=np.int64), batch_size)
    return np.any(d != 0, axis=2)


def _runs(active) -> int:
    a = np.asarray(active, bool).astype(np.int8)
    return int(np.sum(np.diff(np.concatenate([[0], a])) == 1))


def sparsity_report(words, brot: int, batch_size: int, *, max_anc: int | None = None,
                    exact: bool = True) -> dict:
    """Zero-word fraction, per-file nonzero delta rows ``m_i``, runs, distinct rows and the exact
    loader model (``model_family``) of an ``(L, 75)`` word table in its given order."""

    from vqcc import dfthcsos_qrom as qrom

    words = np.asarray(words, dtype=np.int64)
    d = qrom.delta_tables(words, batch_size)
    act = np.any(d != 0, axis=2)
    files = []
    for k in range(d.shape[0]):
        rows = d[k][act[k]]
        files.append({"m": int(act[k].sum()), "runs": _runs(act[k]),
                      "distinct": int(len({tuple(rw) for rw in rows.tolist()}))})
    out = {"L": int(words.shape[0]), "brot": int(brot), "J": int(batch_size),
           "zero_word_fraction": float(np.mean(words == 0)),
           "zero_word_fraction_two_body": float(np.mean(words[76:] == 0)) if len(words) > 76 else None,
           "sum_m": int(sum(f["m"] for f in files)), "files": files}
    if exact:
        fam = qrom.model_family(words, batch_size, brot, max_anc=max_anc)
        out["toffoli_per_circuit"] = [float(t) for t in fam["toffoli_per_circuit"]]
        out["toffoli_one_pass"] = float(fam["toffoli_one_pass"])
        out["ancilla"] = int(fam["ancilla"])
        out["qubits"] = int(fam["qubits"])
    return out


def order_rows(words, n_one: int, r: int, b: int, batch_size: int):
    """A verifier-legal row permutation that clusters file-activity signatures.

    One-body rows (first ``n_one``) may be permuted freely; two-body rows may be permuted within
    a group and groups may be permuted (the caller must permute ``U``/``w`` the same way).  Rows
    are sorted by their activity bitmask in reflected Gray order so consecutive rows share
    files.  Returns ``(perm, group_perm, within)``: ``perm`` indexes the new table rows,
    ``group_perm`` the new group order and ``within[g]`` the new atom order of new group ``g``.
    """

    act = file_activity(words, batch_size).T  # (L, K)
    # rank of every row's activity bitmask (bit k = file k) in reflected Gray order: the inverse
    # Gray code, compared most significant file first; done bitwise so any K works (no int64)
    inv = np.bitwise_xor.accumulate(act[:, ::-1].astype(np.int8), axis=1)[:, ::-1]
    rank = np.empty(len(act), dtype=np.int64)
    srt = (np.lexsort(tuple(inv[:, k] for k in range(inv.shape[1]))) if inv.shape[1]
           else np.arange(len(act)))
    uniq = np.ones(len(srt), dtype=bool)
    if len(srt) > 1:
        uniq[1:] = np.any(inv[srt[1:]] != inv[srt[:-1]], axis=1)
    rank[srt] = np.cumsum(uniq) - 1  # equal bitmasks share a rank

    def key(rows):
        return rank[rows]

    one = np.arange(n_one)
    one = one[np.lexsort((one, key(one)))]
    gkeys = []
    within = []
    for g in range(r):
        rows = n_one + g * b + np.arange(b)
        kk = key(rows)
        o = np.lexsort((np.arange(b), kk))
        within.append(o)
        gkeys.append((float(np.median(kk)), g))
    group_perm = [g for _, g in sorted(gkeys)]
    perm = list(one)
    for g in group_perm:
        perm += list(n_one + g * b + within[g])
    return np.asarray(perm), np.asarray(group_perm), [within[g] for g in group_perm]


def prune_mask(u, w, mask, frac: float, *, root: int = 0, chunks=None) -> np.ndarray:
    """One magnitude-pruning round: zero the weakest ``frac`` of the active entries.

    Score of entry ``(r, b, p)``: ``u_rbp^2 * |w_rb|^2`` (its share of the atom's weight).  The
    ``root`` orbital (no angle on a star tree) is never pruned and every row keeps its largest
    entry.  With ``chunks`` (an int array mapping orbital -> chunk, e.g. the angle file of each
    orbital on a star tree) whole ``(row, chunk)`` blocks are pruned by their summed score
    (group sparsity on angle chunks).  Returns the new boolean mask (``R x B x N``).
    """

    uh = unit_rows(u)
    mask = np.ones(uh.shape, bool) if mask is None else np.asarray(mask, bool).copy()
    wn = np.sum(np.asarray(w, dtype=np.float64) ** 2, axis=2, keepdims=True)
    score = uh * uh * wn
    protect = np.zeros(uh.shape, bool)
    protect[..., root] = True
    top = np.argmax(np.where(mask, np.abs(uh), -1.0), axis=2)
    np.put_along_axis(protect, top[..., None], True, axis=2)
    if chunks is None:
        cand = mask & ~protect
        vals = score[cand]
        k = int(round(frac * cand.sum()))
        if k <= 0:
            return mask
        thr = np.partition(vals, k - 1)[k - 1]
        idx = np.argwhere(cand & (score <= thr))[:k]
        mask[tuple(idx.T)] = False
        return mask
    chunks = np.asarray(chunks)
    nch = int(chunks.max()) + 1
    csc = np.zeros(uh.shape[:2] + (nch,))
    cact = np.zeros(uh.shape[:2] + (nch,), bool)
    cprot = np.zeros(uh.shape[:2] + (nch,), bool)
    for ch in range(nch):
        cols = np.flatnonzero(chunks == ch)
        csc[..., ch] = np.sum(np.where(mask[..., cols], score[..., cols], 0.0), axis=2)
        cact[..., ch] = np.any(mask[..., cols] & ~protect[..., cols], axis=2)
        cprot[..., ch] = np.any(protect[..., cols] & (np.arange(uh.shape[2])[cols] != root), axis=2)
    cand = cact & ~cprot
    k = int(round(frac * cand.sum()))
    if k <= 0:
        return mask
    order = np.argsort(np.where(cand, csc, np.inf).ravel(), kind="stable")[:k]
    for flat in order:
        g, b, ch = np.unravel_index(flat, csc.shape)
        cols = np.flatnonzero(chunks == ch)
        cols = cols[cols != root]
        mask[g, b, cols] = False
    return mask


def chunks_for_star(order, batch_size: int) -> np.ndarray:
    """Orbital -> angle-file index for a star tree with child order ``order[1:]``."""

    order = list(order)
    out = np.zeros(len(order), dtype=np.int64)
    out[order[0]] = 0
    for slot, orb in enumerate(order[1:]):
        out[orb] = slot // int(batch_size)
    return out


def star_order_by_cosupport(u, root: int = 0, tol: float = 1e-12,
                            weighted: bool = False) -> list[int]:
    """Orbital order (root first) for a star tree: spectral (Fiedler) order of the orbital
    co-support graph of the rows of ``u`` (``... x N``), so orbitals used together share files.
    ``weighted`` uses ``|u|`` instead of the support indicator (for dense vectors)."""

    u = np.asarray(u, dtype=np.float64).reshape(-1, np.shape(u)[-1])
    n = u.shape[1]
    s = np.abs(u) if weighted else (np.abs(u) > tol).astype(np.float64)
    co = s.T @ s
    others = [i for i in range(n) if i != root]
    a = co[np.ix_(others, others)]
    np.fill_diagonal(a, 0.0)
    deg = a.sum(1)
    if not np.any(deg):
        return [root] + others
    lap = np.diag(deg) - a
    ev, vec = np.linalg.eigh(lap)
    fied = vec[:, 1] if len(ev) > 1 else np.zeros(len(others))
    if fied[np.argmax(np.abs(fied))] < 0:
        fied = -fied
    order = sorted(range(len(others)), key=lambda i: (fied[i], others[i]))
    return [root] + [others[i] for i in order]


# --------------------------------------------------------------------------------------------
# Command line driver (research; outputs outside the repository)
# --------------------------------------------------------------------------------------------


def _load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: np.array(z[k]) for k in z.files}


def _parser():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    ap.add_argument("--data-dir", default=os.environ.get("VQCC_DATA_DIR") or os.environ.get("DATA"))
    ap.add_argument("--shape", required=True, help="R,B,C")
    ap.add_argument("--init", choices=["merge", "df", "resume"], required=True,
                    help="resume: continue from <out>/state.npz.  Adam and LM checkpoints "
                         "carry their optimizer state (moments/schedule/best point; damping "
                         "lam/step counter) and continue exactly; L-BFGS is a warm restart "
                         "(parameters only, empty curvature memory)")
    ap.add_argument("--src", help="source factorization npz (merge, offsets)")
    ap.add_argument("--out", required=True, help="output directory (outside the repository)")
    ap.add_argument("--weights", choices=["somp", "core", "best"], default="best")
    ap.add_argument("--w-iters", type=int, default=300, help="w-only L-BFGS after init")
    ap.add_argument("--adam-steps", type=int, default=0,
                    help="Adam steps; on --init resume of an interrupted Adam run, at most this "
                         "many more steps up to the interrupted run's own schedule horizon")
    ap.add_argument("--adam-lr", type=float, default=2e-3)
    ap.add_argument("--lm-steps", type=int, default=0, help="LM outer steps before L-BFGS")
    ap.add_argument("--prune-rounds", type=int, default=0, help="S3: magnitude-prune rounds")
    ap.add_argument("--prune-frac", type=float, default=0.15)
    ap.add_argument("--prune-refit", type=int, default=20, help="LM steps after each prune")
    ap.add_argument("--prune-chunk-j", type=int, default=0, help="prune (row, file) chunks for J")
    ap.add_argument("--lm-cg", type=int, default=40)
    ap.add_argument("--lambda-penalty", type=float, default=0.0,
                    help="mu of the LM LCU-norm penalty mu/4 sum_rc (sum_b |w|)^2")
    ap.add_argument("--lm-restart", action="store_true",
                    help="--init resume: start a new LM run (damping 1e-2) from the state's U/w "
                         "instead of continuing its LM optimizer state; required when the "
                         "objective changes (e.g. a new --lambda-penalty), since a continued "
                         "state is validated against the stored objective/configuration")
    ap.add_argument("--lbfgs-iters", type=int, default=20000,
                    help="L-BFGS iterations in --chunk chunks; resuming is a warm restart (the "
                         "curvature history is not checkpointed)")
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--seed", type=int, default=-1, help=">= 0: perturb the init with this seed")
    ap.add_argument("--noise", type=float, default=0.02)
    ap.add_argument("--max-size", type=int, default=0)
    ap.add_argument("--maxcor", type=int, default=30)
    ap.add_argument("--keep-woff", action="store_true",
                    help="final save keeps the state's Woff instead of re-deriving it from --src "
                         "(what the intermediate checkpoints hold; used by the compact pipeline)")
    ap.add_argument("--drop-mask", action="store_true",
                    help="--init resume: ignore the state's component mask (mask / lm_mask "
                         "keys) and unpin those components; continuing its LM state then "
                         "needs --lm-restart")
    return ap


def _prepare_resume(args, ckpt):
    """``(state, mask, lm_state)`` of ``--init resume`` from ``ckpt`` (no target, no data).

    ``mask`` is the state's component mask (top-level ``mask`` or the LM state's ``lm_mask``,
    :func:`vqcc.dfthcsos_lmstate.state_mask`; ``None`` with ``--drop-mask``): every optimizer
    phase and the pruning rounds start from it.  ``lm_state`` is the LM state ``--lm-steps``
    continues (``None``: a new LM run), validated here against this run's objective, so a
    mismatch fails before the target is loaded.  Without ``--init resume`` all three are
    ``None``."""

    if args.init != "resume":
        return None, None, None
    st = _load_npz(ckpt)
    try:
        mask = lmstate.state_mask(st, np.shape(st["U"]))
        if args.drop_mask:
            mask = None
        lm_state = None
        if args.lm_steps:
            r, b, n = np.shape(st["U"])
            cfg = _lm_config(r, b, n, args.lambda_penalty, 1e-8, args.lm_cg, None, mask)
            # the LM keys describe the file's own iterate: only if no Adam phase runs first
            lm_state = lmstate.select_lm_state(st, resume=not args.adam_steps,
                                               restart=args.lm_restart, cfg=cfg)
    except ValueError as exc:
        raise SystemExit(f"--init resume {ckpt}: {exc}") from None
    return st, mask, lm_state


def main(argv=None) -> int:
    args = _parser().parse_args(argv)

    r2, b2, c2 = (int(v) for v in args.shape.split(","))
    out = Path(args.out).expanduser()
    ckpt = out / "state.npz"
    resumed, mask, lm_state = _prepare_resume(args, ckpt)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "fit.log", "a", buffering=1)
    try:

        def log(msg):
            line = f"[{time.strftime('%H:%M:%S')}] {msg}"
            print(line, flush=True)
            logf.write(line + "\n")

        from vqcc.dfthcsos_fit import load_target, refit_weights

        _, _, m = load_target(args.data_dir)
        model = FitModel(m, r2, b2, c2)
        mp = packed_target(model)
        log(f"args {vars(args)}")
        src = _load_npz(args.src) if args.src else None
        history = None
        if resumed is not None:
            st = resumed
            u, w, woff, history = st["U"], st["w"], st["Woff"], st["history"]
            log(f"resume from {ckpt}: err2 {float(st['err2']):.4f}")
            if "best_U" in st and not args.adam_steps:  # Adam checkpoint: U/w is the current iterate
                u, w = st["best_U"], st["best_w"]
                log(f"  not continuing Adam: starting from its best point, err2 "
                    f"{float(st['best_err2']):.4f}")
            if mask is not None:
                log(f"  mask: {int((~mask).sum())} of {mask.size} vector components pinned to "
                    f"zero (density {float(mask.mean()):.3f})")
            elif args.drop_mask and ("mask" in st or "lm_mask" in st):
                log("  mask dropped (--drop-mask)")
        else:
            t0 = time.time()
            if args.init == "merge":
                init = merge_init(src["U"], src["w"], r2, b2, c2, max_size=args.max_size or None)
                log(f"merge clusters {init['clusters']}")
            else:
                init = df_init(mp, r2, b2, c2)
            u, w = init["U"], init["w"]
            if args.seed >= 0:
                u, w = perturb(u, w, args.noise, args.seed)
            e_somp = model.err_mha(u, w)
            log(f"init {args.init} err2 (pursuit weights) {e_somp:.3f} mHa ({time.time() - t0:.0f}s)")
            if args.weights in ("core", "best"):
                core = solve_core(mp, u, c2, m2=model.M2)
                e_core = model.err_mha(u, core["w"])
                log(f"core solve: unconstrained {_err(core['loss_core']):.3f}, rank-{c2} {e_core:.3f} mHa")
                if args.weights == "core" or e_core < e_somp:
                    w = core["w"]
            if args.w_iters:
                w, e = refit_weights(m, u, w, args.w_iters, verbose=False)
                log(f"w-only refit {args.w_iters}it -> {e:.3f} mHa")
            woff = np.zeros((r2, c2))
            if src is not None and "Woff" in src:
                woff = offsets_from(src["U"], src["w"], src["Woff"], u, w)
            save_state(out / "init.npz", *normalize_state(u, w), woff, model.err_mha(u, w), [])
        meta = {"shape": [r2, b2, c2], "args": vars(args)}
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
        opt_state: dict = {}  # resume keys of the last optimizer phase, kept in the final save
        if args.adam_steps:
            st = resumed if resumed is not None and "adam_t" in resumed else None
            u, w, e, history = adam_fit(m, u, w, args.adam_steps, lr=args.adam_lr, ckpt=ckpt,
                                        woff=woff, history=history, log=log, state=st, model=model,
                                        state_out=opt_state, mask=mask)
        if args.lm_steps:
            opt_state = {}  # lm_state: selected and validated by _prepare_resume
            u, w, e, history = lm_fit(m, u, w, args.lm_steps, cg_iters=args.lm_cg, ckpt=ckpt,
                                      woff=woff, history=history, log=log, model=model,
                                      state=lm_state, state_out=opt_state,
                                      lambda_penalty=args.lambda_penalty, mask=mask)
        if args.lbfgs_iters:
            opt_state = {}
            u, w, e, history = lbfgs_fit(m, u, w, args.lbfgs_iters, chunk=args.chunk, woff=woff,
                                         ckpt=ckpt, history=history, log=log, maxcor=args.maxcor,
                                         model=model, mask=mask)
        chunks = None
        if args.prune_rounds and args.prune_chunk_j:  # fixed star order for every round
            star = star_order_by_cosupport(u, weighted=True)
            chunks = chunks_for_star(star, args.prune_chunk_j)
            log(f"star order {star}")
            (out / "star_order.json").write_text(json.dumps(star))
        for rnd in range(args.prune_rounds):
            mask = prune_mask(u, w, mask, args.prune_frac, chunks=chunks)
            u = unit_rows(u * mask)
            e0 = model.err_mha(u, w)
            u, w, e, history = lm_fit(m, u, w, args.prune_refit, cg_iters=args.lm_cg, woff=woff,
                                      history=history, log=lambda *_: None, mask=mask, model=model)
            dens = float(mask[..., 1:].mean())
            log(f"prune round {rnd + 1}: density {dens:.3f} err2 pruned {e0:.3f} -> refit {e:.3f}")
            save_state(out / f"prune_{rnd + 1:02d}.npz", u, w, woff, e, history,
                       extra={"mask": mask})
        e = model.err_mha(u, w)
        if src is not None and "Woff" in src and not args.keep_woff:
            woff = offsets_from(src["U"], src["w"], src["Woff"], u, w)
        extra = {} if args.prune_rounds else dict(opt_state)
        if mask is not None:
            extra["mask"] = mask
        save_state(ckpt, u, w, woff, e, history, extra=extra or None)
        log(f"done err2 {e:.4f} mHa -> {ckpt}")
    finally:
        logf.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
