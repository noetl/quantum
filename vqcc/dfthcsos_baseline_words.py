"""Angle-word provider for the dfthcsos generator, derived from the organisers' baseline.

``get_words(data_dir, brot, method)`` returns ``(words, tree_edges, weights)``:

* ``words``     ``(76 + R*B, 75)`` int64 table, each word in ``[0, 2**brot)``, meaning
                ``theta / pi = word / 2**(brot - 1)`` on ``tree_edges``;
* ``tree_edges`` the ``(75, 2)`` Givens tree the words are decoded on;
* ``weights``   the arrays the submission ``.npz`` is written with (``U``, ``W``, ``H2_I``,
                ``H1_I``, ``Hsym_lower``), copied from the baseline factorization.

Methods
-------
``baseline12``  the baseline's own 12-bit ``angle_words`` (brot must be 12).  Only the circuits
                differ from the reference submission, so scores compare apples to apples.
``nearest``     plain nearest rounding at ``brot`` of the exact vectors: the two-body rows are
                the baseline's float ``U`` vectors; the one-body rows are the eigenvectors of
                ``h1_prime`` built (as the verifier does) from the *decoded* two-body rows.  The
                angles come from the exact inverse of the verifier's decode (reverse-order
                ``atan2`` on the tree).  No error-aware rounding and no weight refit; that is
                ``vqcc/dfthcsos_words.py`` (``--words codex``).
``codex``       delegates to ``vqcc.dfthcsos_words`` when that module exists.

Data provenance: the baseline factorization ``<data>/sample_submission/dfthcsos/submission.npz``
is the organisers' provided starting point and is read at run time from ``--data-dir``; nothing
derived from it is stored in this repository.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

METHODS = ("baseline12", "nearest", "codex")
WEIGHT_KEYS = ("U", "W", "H2_I", "H1_I", "Hsym_lower")


def baseline_npz(data_dir: Path) -> Path:
    return Path(data_dir) / "sample_submission" / "dfthcsos" / "submission.npz"


def load_baseline(data_dir: Path) -> dict[str, np.ndarray]:
    with np.load(baseline_npz(data_dir), allow_pickle=False) as z:
        return {k: np.array(z[k]) for k in z.files}


def vectors_to_angles(vectors, tree_edges) -> np.ndarray:
    """Exact inverse of the verifier's decode: ``theta/pi`` in ``(-1, 1]`` per tree edge.

    The decode applies the Givens rotation of edge ``t`` after edges ``0..t-1``; the child of
    edge ``t`` is untouched (zero) before it, so undoing the rotations last-first, the angle of
    edge ``t`` is ``atan2(v[child], v[parent])`` of the partially undone vector.
    """

    v = np.array(vectors, dtype=np.float64)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    edges = np.asarray(tree_edges, dtype=np.int64)
    theta = np.zeros((v.shape[0], len(edges)))
    for t in reversed(range(len(edges))):
        p, c = int(edges[t, 0]), int(edges[t, 1])
        theta[:, t] = np.arctan2(v[:, c], v[:, p])
        v[:, p] = np.hypot(v[:, p], v[:, c])
        v[:, c] = 0.0
    return theta / np.pi


def angles_to_words(theta_over_pi, brot: int) -> np.ndarray:
    """Nearest ``brot``-bit words (``theta/pi = word / 2**(brot-1)``, modulo ``2**brot``)."""

    scaled = np.rint(np.asarray(theta_over_pi) * float(1 << (brot - 1))).astype(np.int64)
    return scaled % (1 << brot)


def decode_words(words, tree_edges, brot: int) -> np.ndarray:
    """The verifier's decode (own implementation, used only to build one-body targets)."""

    words = np.asarray(words)
    edges = np.asarray(tree_edges, dtype=np.int64)
    v = np.zeros((words.shape[0], words.shape[1] + 1))
    v[:, 0] = 1.0
    for t, (p, c) in enumerate(edges):
        th = np.pi * words[:, t] / float(1 << (brot - 1))
        pv, cv = v[:, p].copy(), v[:, c].copy()
        v[:, p] = np.cos(th) * pv - np.sin(th) * cv
        v[:, c] = np.sin(th) * pv + np.cos(th) * cv
    return v


def _official_modules(data_dir: Path):
    """Import the official verifier's math from ``<data>/verifiers`` (not copied anywhere)."""

    root = str(Path(data_dir) / "verifiers")
    if root not in sys.path:
        sys.path.insert(0, root)
    from dfthcsos import verify as official  # type: ignore
    from dfthcsos.scoreinfra import dfthc_math  # type: ignore
    return official, dfthc_math


def nearest_words(data_dir: Path, brot: int, base: dict[str, np.ndarray]) -> np.ndarray:
    official, math_ = _official_modules(data_dir)
    tree = base["tree_edges"]
    u = np.asarray(base["U"], dtype=np.float64)
    rank, bases, n = u.shape
    two_body = angles_to_words(vectors_to_angles(u.reshape(rank * bases, n), tree), brot)
    inputs = official.load_inputs(baseline_npz(data_dir))
    decoded = math_.reconstruct_u_vectors(two_body / float(1 << (brot - 1)), tree)
    decoded = decoded / np.linalg.norm(decoded, axis=1, keepdims=True)
    x = math_.reconstruct_x(decoded.reshape(rank, bases, n), inputs.w)
    x = np.tril(x) + np.swapaxes(np.tril(x, k=-1), -1, -2)
    ref = inputs.ref
    h1_thc = np.asarray(ref["oei"], dtype=np.float64) - 0.5 * np.einsum(
        "prrq->pq", np.asarray(ref["tei"], dtype=np.float64))
    h1_prime = math_.build_h1_prime(h1_thc, inputs.S, inputs.beta_1, ref["electrons"],
                                    inputs.W, x)
    _, vecs = np.linalg.eigh(h1_prime)
    one_body = angles_to_words(vectors_to_angles(vecs.T, tree), brot)
    return np.concatenate([one_body, two_body], axis=0)


def get_words(data_dir, brot: int, method: str = "baseline12"):
    """``(words, tree_edges, weights)`` for ``brot``-bit angle words (see the module doc)."""

    data_dir = Path(data_dir)
    if method not in METHODS:
        raise ValueError(f"unknown words method {method!r}; choose from {METHODS}")
    if method == "codex":
        try:
            from vqcc import dfthcsos_words  # type: ignore
        except ImportError as exc:
            raise NotImplementedError(
                "--words codex needs vqcc/dfthcsos_words.py (the separate quantizer job); it is "
                "not in this checkout") from exc
        return dfthcsos_words.get_words(data_dir, brot)
    base = load_baseline(data_dir)
    tree = base["tree_edges"].astype(np.int64)
    weights = {k: base[k] for k in WEIGHT_KEYS}
    if method == "baseline12":
        if brot != 12:
            raise ValueError("--words baseline12 is the baseline's 12-bit table; use --brot 12")
        words = np.asarray(base["angle_words"], dtype=np.int64)
    else:
        words = nearest_words(data_dir, brot, base)
    return words, tree, weights
