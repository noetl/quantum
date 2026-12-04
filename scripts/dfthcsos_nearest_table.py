#!/usr/bin/env python3
"""Nearest-rounding words table for ANY-shape continuous factorization (smoke / baseline quantizer).

    python scripts/dfthcsos_nearest_table.py --data-dir $DATA --fit comp_R56_C30.npz --brot 11 \\
        --out ~/scratch/dfth2/tables/nearest_R56_C30_b11.npz

``--fit`` is an npz from ``scripts/dfthcsos_compress.py`` (``U (R,B,76), w (R,B,C), Woff (R,C)``).
The two-body rows are the vectors rounded to ``brot``-bit angle words on the baseline's Givens
tree; ``H2_I = Woff + w.sum(1)``; the one-body rows are the eigenvectors of ``h1_prime`` built (as
the verifier does) from the decoded two-body rows.  Plain nearest rounding: no error-aware search,
no weight refit.  The output is the ``generate.py --words-npz`` layout (keys ``words, tree_edges,
W, H2_I, brot``) and goes outside the repository.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def build(data_dir, fit_path, brot: int) -> dict:
    import numpy as np

    from vqcc import dfthcsos_baseline_words as bw

    base = bw.load_baseline(data_dir)
    tree = base["tree_edges"].astype(np.int64)
    with np.load(fit_path, allow_pickle=False) as z:
        u, w, woff = (np.array(z[k], dtype=np.float64) for k in ("U", "w", "Woff"))
    rank, bases, n = u.shape
    h2_i = woff + w.sum(axis=1)
    two_body = bw.angles_to_words(bw.vectors_to_angles(u.reshape(rank * bases, n), tree), brot)
    decoded = bw.decode_words(two_body, tree, brot)
    official, math_ = bw._official_modules(data_dir)
    mapping = {"U": decoded.reshape(rank, bases, n), "W": w, "H2_I": h2_i,
               "H1_I": base["H1_I"], "Hsym_lower": base["Hsym_lower"], "tree_edges": tree}
    inputs = official.load_inputs(mapping)
    x = math_.reconstruct_x(decoded.reshape(rank, bases, n), inputs.w)
    x = np.tril(x) + np.swapaxes(np.tril(x, k=-1), -1, -2)
    ref = inputs.ref
    h1_thc = np.asarray(ref["oei"], dtype=np.float64) - 0.5 * np.einsum(
        "prrq->pq", np.asarray(ref["tei"], dtype=np.float64))
    h1_prime = math_.build_h1_prime(h1_thc, inputs.S, inputs.beta_1, ref["electrons"],
                                    inputs.W, x)
    _, vecs = np.linalg.eigh(h1_prime)
    one_body = bw.angles_to_words(bw.vectors_to_angles(vecs.T, tree), brot)
    words = np.concatenate([one_body, two_body], axis=0)
    return {"words": words, "tree_edges": tree, "W": w.astype(np.float32),
            "H2_I": h2_i.astype(np.float32), "brot": np.array(brot)}


def main(argv=None) -> int:
    from vqcc.generate_common import _data_dir

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir")
    ap.add_argument("--fit", required=True)
    ap.add_argument("--brot", type=int, required=True)
    ap.add_argument("--out", required=True, help="output npz (outside the repository)")
    a = ap.parse_args(argv)
    import numpy as np

    root = _data_dir(a.data_dir, ROOT)
    table = build(root, os.path.expanduser(a.fit), a.brot)
    out = Path(os.path.expanduser(a.out))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **table)
    print(f"wrote {out}: words {table['words'].shape}, W {table['W'].shape}, brot {a.brot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
