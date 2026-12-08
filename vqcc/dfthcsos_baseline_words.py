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
``codex``       ``vqcc.dfthcsos_words.build_table(data_dir, brot, profile)`` (lazy import; the
                table is validated, fail closed); ``--words-npz`` loads a prebuilt table instead.

Data provenance: the baseline factorization ``<data>/sample_submission/dfthcsos/submission.npz``
is the organisers' provided starting point and is read at run time from ``--data-dir``; nothing
derived from it is stored in this repository.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

from vqcc.formulas import E_GAP_FLOOR_HA, FROBENIUS_TOLERANCE_HA, LAMBDA_FLOOR_HA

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


TABLE_KEYS = ("words", "tree_edges", "W", "H2_I")
NUM_ANGLES = 75


def table_fingerprint(words, tree_edges, w, h2_i) -> dict[str, str]:
    """sha256 of the words (int64) and of the weights (W, H2_I float32, tree_edges int64)."""

    def h(*arrays):
        d = hashlib.sha256()
        for a, dt in arrays:
            d.update(np.ascontiguousarray(a, dtype=dt).tobytes())
        return d.hexdigest()

    return {"words_sha256": h((words, np.int64)),
            "weights_sha256": h((w, np.float32), (h2_i, np.float32), (tree_edges, np.int64))}


def validate_table(table: dict, brot: int, base: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Fail closed (ValueError) unless ``table`` is a consistent factorization of any shape.

    ``W`` is ``(R, B, C)``, ``H2_I`` ``(R, C)``, ``words`` ``(76 + R*B, 75)``; the shape is read
    from ``W`` (the baseline only fixes the tree size and orbital count).

    Returns the normalised arrays ``words`` (int64), ``tree_edges`` (int64), ``W``/``H2_I``
    (float32).
    """

    try:
        words = np.asarray(table["words"])
        tree = np.asarray(table["tree_edges"])
        w = np.asarray(table["W"])
        h2 = np.asarray(table["H2_I"])
    except KeyError as exc:
        raise ValueError(f"words table lacks key {exc}") from exc
    for name, a in (("words", words), ("tree_edges", tree)):
        if a.dtype.kind not in "iu":
            raise ValueError(f"{name} must be an integer array, got {a.dtype}")
    for name, a in (("W", w), ("H2_I", h2)):
        if a.dtype.kind != "f":
            raise ValueError(f"{name} must be a float array, got {a.dtype}")
        if not np.isfinite(a).all():
            raise ValueError(f"{name} has non-finite entries")
    if tree.shape != (NUM_ANGLES, 2):
        raise ValueError(f"tree_edges shape {tree.shape} != ({NUM_ANGLES}, 2)")
    if tree.min() < 0 or tree.max() > NUM_ANGLES:
        raise ValueError(f"tree_edges must index {NUM_ANGLES + 1} nodes")
    visited = {0}  # rooted spanning tree, parents listed before children, no repeated child
    for parent, child in tree.tolist():
        if parent not in visited or child in visited:
            raise ValueError("tree_edges must be a spanning tree rooted at 0 listing parents "
                             "before children")
        visited.add(child)
    if tree.shape != base["tree_edges"].shape:
        raise ValueError("tree_edges shape differs from the baseline")
    if w.ndim != 3 or min(w.shape) < 1:
        raise ValueError(f"W must be a non-empty (R, B, C) array, got shape {w.shape}")
    if h2.shape != (w.shape[0], w.shape[2]):
        raise ValueError(f"H2_I shape {h2.shape} != (R, C) = {(w.shape[0], w.shape[2])}")
    rank, bases = w.shape[0], w.shape[1]
    expected_rows = NUM_ANGLES + 1 + rank * bases
    if words.shape != (expected_rows, NUM_ANGLES):
        raise ValueError(f"words shape {words.shape} != ({expected_rows}, {NUM_ANGLES})")
    if words.min() < 0 or words.max() >= (1 << brot):
        raise ValueError(f"words must lie in [0, 2**{brot})")
    return {"words": words.astype(np.int64), "tree_edges": tree.astype(np.int64),
            "W": w.astype(np.float32), "H2_I": h2.astype(np.float32)}


def factorization_info(w, h2_i) -> dict:
    """Shape ``(R, B, C)`` and the sha256 of the (float32) factorization weights."""

    shape = [int(v) for v in np.shape(w)]
    d = hashlib.sha256()
    for a in (w, h2_i):
        d.update(np.ascontiguousarray(a, dtype=np.float32).tobytes())
    return {"shape_RBC": shape, "factorization_sha256": d.hexdigest()}


def load_words_npz(path, brot: int) -> dict:
    """Load a prebuilt table npz (keys ``words, tree_edges, W, H2_I, brot``); brot must match."""

    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        files = set(z.files)
        # Codex's save_candidate layout calls the words ``angle_words`` (extra keys U, H1_I,
        # Hsym_lower are ignored: the submission's U is decoded from the words).
        if "words" in files and "angle_words" in files and not np.array_equal(
                z["words"], z["angle_words"]):
            raise ValueError(f"{path} has both 'words' and 'angle_words' and they differ")
        keys = [k for k in (*TABLE_KEYS, "brot") if k != "words"]
        missing = [k for k in keys if k not in files]
        if "words" not in files and "angle_words" not in files:
            missing.append("words")
        if missing:
            raise ValueError(f"{path} lacks keys {missing}")
        table = {k: np.array(z[k]) for k in keys}
        table["words"] = np.array(z["words" if "words" in files else "angle_words"])
    file_brot = int(np.asarray(table.pop("brot")).reshape(-1)[0])
    if file_brot != brot:
        raise ValueError(f"{path} was built for brot {file_brot}, but --brot is {brot}")
    table["metrics"] = {"source": "words-npz"}
    return table


def load_factorization_npz(path, brot: int, data_dir=None, profile: str = "thorough",
                           quantize=None) -> dict:
    """Load an arbitrary-shape factorization npz for ``generate.py --factorization``.

    Accepted keys: the weights as ``W`` (R, B, C) + ``H2_I`` (R, C) (submission coordinates) or
    ``w`` + ``Woff`` (research coordinates of ``vqcc.dfthcsos_compact``; ``H2_I = Woff + sum_b w``);
    ``tree_edges`` (75, 2); optionally ``words``/``angle_words`` (76 + R*B, 75) and ``brot``
    (must equal ``brot`` when present); ``U`` (R, B, 76); ``H1_I``/``Hsym_lower`` are ignored
    (the verifier uses the baseline's shift).  With words the table is used as is; without, the
    two-body vectors ``U`` are quantized by ``quantize(fac, tree_edges)`` (default
    ``vqcc.dfthcsos_words.build_table(data_dir, brot, profile, factorization=..., tree_edges=...)``,
    the official tree when the file has none).  Returns the ``load_words_npz`` layout plus
    ``source`` and, when quantized, the table metrics.
    """

    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        files = set(z.files)
        arr = {k: np.array(z[k]) for k in files}
    if "words" in arr and "angle_words" in arr and not np.array_equal(arr["words"],
                                                                       arr["angle_words"]):
        raise ValueError(f"{path} has both 'words' and 'angle_words' and they differ")
    if "brot" in arr:
        file_brot = int(np.asarray(arr["brot"]).reshape(-1)[0])
        if file_brot != brot:
            raise ValueError(f"{path} was built for brot {file_brot}, but --brot is {brot}")
    if "W" in arr and "H2_I" in arr:
        w = np.asarray(arr["W"], dtype=np.float64)
        h2 = np.asarray(arr["H2_I"], dtype=np.float64)
    elif "w" in arr and "Woff" in arr:
        w = np.asarray(arr["w"], dtype=np.float64)
        h2 = np.asarray(arr["Woff"], dtype=np.float64) + w.sum(axis=1)
    else:
        raise ValueError(f"{path} needs W + H2_I (or w + Woff)")
    if w.ndim != 3 or h2.shape != (w.shape[0], w.shape[2]):
        raise ValueError(f"{path}: W shape {w.shape} / H2_I shape {h2.shape} are not (R,B,C)/(R,C)")
    words = arr.get("words", arr.get("angle_words"))
    tree = arr.get("tree_edges")
    if words is not None:
        if tree is None:
            raise ValueError(f"{path} has words but no tree_edges")
        return {"words": np.asarray(words), "tree_edges": np.asarray(tree),
                "W": w.astype(np.float32), "H2_I": h2.astype(np.float32),
                "metrics": {"source": "factorization-npz (words given)"},
                "source": "words"}
    if "U" not in arr:
        raise ValueError(f"{path} has neither words nor U (nothing to quantize)")
    u = np.asarray(arr["U"], dtype=np.float64)
    if u.shape != (w.shape[0], w.shape[1], NUM_ANGLES + 1):
        raise ValueError(f"{path}: U shape {u.shape} != (R, B, {NUM_ANGLES + 1})")
    fac = {"U": u, "w": w, "Woff": h2 - w.sum(axis=1)}
    if quantize is None:
        from vqcc import dfthcsos_words  # lazy: heavy

        def quantize(fac, tree_edges):
            return dfthcsos_words.build_table(data_dir, brot, profile, factorization=fac,
                                              tree_edges=tree_edges)
    table = quantize(fac, None if tree is None else np.asarray(tree, dtype=np.int64))
    return {"words": np.asarray(table["words"]), "tree_edges": np.asarray(table["tree_edges"]),
            "W": np.asarray(table["W"], dtype=np.float32),
            "H2_I": np.asarray(table["H2_I"], dtype=np.float32),
            "metrics": dict(table.get("metrics", {}), source="factorization-npz (quantized)"),
            "source": "quantized"}


def build_submission_weights(table: dict, brot: int, base: dict[str, np.ndarray]) -> dict:
    """Submission arrays from a validated table: decoded ``U`` plus the baseline's one-body data."""

    rank, bases = table["W"].shape[:2]
    decoded = decode_words(table["words"], table["tree_edges"], brot)
    two_body = decoded[NUM_ANGLES + 1:].reshape(rank, bases, NUM_ANGLES + 1)
    return {"U": two_body.astype(np.float32), "W": table["W"], "H2_I": table["H2_I"],
            "H1_I": base["H1_I"], "Hsym_lower": base["Hsym_lower"]}


def get_table(data_dir, brot: int, method: str = "baseline12", profile: str = "default",
              words_npz=None, c_truncate=None, c_refit_iters: int = 600,
              factorization=None, quantize=None) -> dict:
    """``get_words`` plus provenance: ``words``, ``tree_edges``, ``weights``, ``info`` dict.

    ``factorization`` (a path, see :func:`load_factorization_npz`) replaces ``method`` and
    ``words_npz``; ``quantize`` is its optional quantizer (tests)."""

    data_dir = Path(data_dir)
    if factorization is not None:
        if words_npz is not None or c_truncate is not None:
            raise ValueError("--factorization excludes --words-npz and --c-truncate")
        base = load_baseline(data_dir)
        table = load_factorization_npz(factorization, brot, data_dir, profile, quantize)
        info = {"method": "factorization", "factorization_npz": str(factorization),
                "factorization_source": table["source"]}
        if table["source"] == "quantized":
            info["profile"] = profile
        clean = validate_table(table, brot, base)
        info["metrics"] = _jsonable(table.get("metrics", {}))
        info.update(table_fingerprint(clean["words"], clean["tree_edges"], clean["W"],
                                      clean["H2_I"]))
        info.update(factorization_info(clean["W"], clean["H2_I"]))
        weights = build_submission_weights(clean, brot, base)
        return {"words": clean["words"], "tree_edges": clean["tree_edges"],
                "weights": weights, "info": info}
    if method not in METHODS:
        raise ValueError(f"unknown words method {method!r}; choose from {METHODS}")
    if words_npz is not None and method == "codex":
        raise ValueError("--words-npz and --words codex are mutually exclusive")
    if c_truncate is not None and (method != "codex" or words_npz is not None):
        raise ValueError("--c-truncate needs --words codex (and no --words-npz)")
    info: dict = {"method": "words-npz" if words_npz is not None else method}
    if words_npz is not None or method == "codex":
        base = load_baseline(data_dir)
        if words_npz is not None:
            table = load_words_npz(words_npz, brot)
            info["words_npz"] = str(words_npz)
        else:
            try:
                from vqcc import dfthcsos_words  # type: ignore
            except ImportError as exc:
                raise ValueError(
                    "--words codex needs vqcc/dfthcsos_words.py (the separate quantizer job); "
                    "it is not in this checkout") from exc
            if c_truncate is not None:
                from vqcc import dfthcsos_fit  # type: ignore
                table = dfthcsos_fit.c_truncate_table(data_dir, brot, int(c_truncate),
                                                      int(c_refit_iters), profile)
                met = table.get("metrics", {})
                # the competition limits (the table's own `feasible` flag is stricter:
                # dfthcsos_words.is_feasible)
                if not (met.get("error_1", 1.0) <= FROBENIUS_TOLERANCE_HA
                        and met.get("error_2", 1.0) <= FROBENIUS_TOLERANCE_HA
                        and met.get("E_gap", 0.0) > E_GAP_FLOOR_HA
                        and met.get("Lambda", 0.0) > LAMBDA_FLOOR_HA):
                    raise ValueError("the C-truncated table violates a competition limit "
                                     f"(metrics {_jsonable(met)})")
                info["c_truncate"] = _jsonable(table["c_truncate"])
            else:
                table = dfthcsos_words.build_table(data_dir, brot, profile)
            info["profile"] = profile
        clean = validate_table(table, brot, base)
        info["metrics"] = _jsonable(table.get("metrics", {}))
        info.update(table_fingerprint(clean["words"], clean["tree_edges"], clean["W"],
                                      clean["H2_I"]))
        info.update(factorization_info(clean["W"], clean["H2_I"]))
        weights = build_submission_weights(clean, brot, base)
        return {"words": clean["words"], "tree_edges": clean["tree_edges"],
                "weights": weights, "info": info}
    words, tree, weights = get_words(data_dir, brot, method)
    info.update(table_fingerprint(words, tree, weights["W"], weights["H2_I"]))
    info.update(factorization_info(weights["W"], weights["H2_I"]))
    return {"words": words, "tree_edges": tree, "weights": weights, "info": info}


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def get_words(data_dir, brot: int, method: str = "baseline12"):
    """``(words, tree_edges, weights)`` for ``brot``-bit angle words (see the module doc)."""

    data_dir = Path(data_dir)
    if method not in METHODS:
        raise ValueError(f"unknown words method {method!r}; choose from {METHODS}")
    if method == "codex":
        table = get_table(data_dir, brot, "codex")
        return table["words"], table["tree_edges"], table["weights"]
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
