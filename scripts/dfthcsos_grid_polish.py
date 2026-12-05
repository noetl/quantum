"""Post-quantization polish of a saved compact table (research, MS-A2).

    python scripts/dfthcsos_grid_polish.py TABLE.npz --out POLISHED.npz [--rounds 6]
        [--radius 1] [--row-frac 1.0] [--refit-steps 20] [--lambda-penalty 0]
        [--one-body 4,6] [--profile thorough] [--grid-out GRID.npz] [--no-table]
        [--keep-zero-words auto|on|off]

TABLE.npz is a saved table (``words, tree_edges, W, H2_I, brot``; ``generate.py --words-npz``
layout).  Its two-body words are polished by :func:`vqcc.dfthcsos_polish.hard_grid_descent`
(exact greedy +-LSB word moves on the packed loss = error_2, weight-only LM refits), then the
grid factorization goes through ``build_table(factorization=...)`` (weight refit with the
official two-body error, float32 rounding, identity-offset refit for Lambda/E_gap, per-group
orthogonal gauge, one-body word search) and the official ``evaluate`` metrics are printed.
The table's stored tree is kept.  ``--keep-zero-words`` (default ``auto``: on for a
non-official, i.e. explicit, tree, the ``build_table`` sparsity contract) treats every zero
two-body word of the input as an intended zero: the polish never moves it and asserts it is
still zero.  Deterministic.  Outputs must be outside the repository (derived from competition
data).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from vqcc import dfthcsos_polish as pol
from vqcc import dfthcsos_words as words_mod

REPO = Path(__file__).resolve().parents[1]


def _outside_repo(path: Path) -> Path:
    path = path.expanduser().resolve()
    if REPO in path.parents:
        raise SystemExit(f"{path} is inside the repository; write derived tables elsewhere")
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    ap.add_argument("table")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--radius", type=int, default=1)
    ap.add_argument("--row-frac", type=float, default=1.0)
    ap.add_argument("--refit-steps", type=int, default=20)
    ap.add_argument("--lm-cg", type=int, default=40)
    ap.add_argument("--lambda-penalty", type=float, default=0.0)
    ap.add_argument("--min-gain", type=float, default=1e-3, help="mHa per round to continue")
    ap.add_argument("--one-body", default="4,6")
    ap.add_argument("--profile", default="thorough", choices=("fast", "balanced", "thorough"))
    ap.add_argument("--grid-out", help="also save the polished grid factorization (U,w,Woff,words)")
    ap.add_argument("--no-table", action="store_true", help="polish only (no build_table)")
    ap.add_argument("--keep-zero-words", default="auto", choices=("auto", "on", "off"),
                    help="freeze the input's zero two-body words (auto: on for an explicit tree)")
    ap.add_argument("--data-dir", default=os.environ.get("VQCC_DATA_DIR") or os.environ.get("DATA"))
    args = ap.parse_args(argv)

    out = _outside_repo(Path(args.out))
    with np.load(args.table, allow_pickle=False) as z:
        tab = {k: np.array(z[k]) for k in z.files}
    brot = int(tab["brot"])
    wz = np.asarray(tab["W"], dtype=np.float64)
    r, b, c = wz.shape
    n = tab["words"].shape[1] + 1
    tree = np.asarray(tab["tree_edges"], dtype=np.int64)
    two = np.asarray(tab["words"][n:], dtype=np.int64).reshape(r, b, n - 1)
    woff = np.asarray(tab["H2_I"], dtype=np.float64) - wz.sum(axis=1)

    from vqcc.dfthcsos_fit import load_target

    _, _, m = load_target(args.data_dir)
    official = words_mod._build_inputs(args.data_dir)[4]  # noqa: SLF001
    explicit = None if np.array_equal(official, tree) else tree
    keep = args.keep_zero_words == "on" or (args.keep_zero_words == "auto" and explicit is not None)
    zero_words = (two == 0) if keep else None
    if keep:
        print(f"intended zero words frozen: {int(zero_words.sum())}", flush=True)
    t0 = time.time()
    res = pol.hard_grid_descent(m, two, wz, tree, brot, rounds=args.rounds, radius=args.radius,
                                row_frac=args.row_frac, refit_steps=args.refit_steps,
                                cg_iters=args.lm_cg, lambda_penalty=args.lambda_penalty,
                                min_gain=args.min_gain, zero_words=zero_words,
                                ckpt=str(out.with_suffix(".ckpt.npz")),
                                log=lambda s_: print(s_, flush=True))
    print(f"grid polish: err2 {res['err2']:.4f} mHa, word changes "
          f"{int(np.sum(res['words'] != two))} ({time.time() - t0:.0f}s)", flush=True)
    fac = {"U": res["U"], "w": res["w"], "Woff": woff}
    if args.grid_out:
        np.savez(_outside_repo(Path(args.grid_out)), words=res["words"], **fac)
    if args.no_table:
        return 0
    ob = tuple(int(v) for v in args.one_body.split(","))
    t1 = time.time()
    table = words_mod.build_table(args.data_dir, brot, args.profile, factorization=fac,
                                  tree_edges=explicit, one_body=ob)
    met = table["metrics"]
    kept = int(np.sum(table["words"][n:].reshape(r, b, n - 1) != res["words"]))
    print(f"table: error_1 {1e3 * met['error_1']:.4f} error_2 {1e3 * met['error_2']:.4f} mHa, "
          f"Lambda {met['Lambda']:.4f}, E_gap {met['E_gap']:.4f}, lambda_eff "
          f"{met['lambda_eff']:.4f}, feasible {table['feasible']}, two-body words changed by "
          f"build_table {kept} ({time.time() - t1:.0f}s)", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, words=table["words"], tree_edges=table["tree_edges"], W=table["W"],
             H2_I=table["H2_I"], brot=np.asarray(brot))
    rep = {"source": str(Path(args.table).resolve()), "table": str(out), "args": vars(args),
           "polish_history": res["history"], "polish_err2": res["err2"],
           "polish_cache_drift": res["drift"],
           "zero_words_frozen": None if zero_words is None else int(zero_words.sum()),
           "metrics": {k: (float(v) if not isinstance(v, bool) else v) for k, v in met.items()},
           "feasible": bool(table["feasible"]), "diagnostics": table.get("diagnostics")}
    out.with_suffix(".json").write_text(json.dumps(rep, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
