"""Quantize a compact factorization into a verifier table and price it (research, MS-A2).

    python scripts/dfthcsos_compact_table.py STATE.npz --brot 8 --out TABLE.npz \
        [--profile thorough] [--tree official|star|star-cosupport] [--report REPORT.json]

``STATE.npz`` holds research coordinates ``U, w, Woff`` (``vqcc.dfthcsos_compact`` output) or
is a saved table (``words, tree_edges, W, H2_I, brot``; its two-body rows are decoded, e.g. to
polish an LM-quantized table with ``--lm-quantize 1 --lm-steps 0 --polish-rounds N``).
Runs ``build_table(data_dir, brot, profile, factorization=..., tree_edges=...)`` (progressive
quantization, global refits, offsets, gauge; official ``evaluate`` metrics, not the circuit
verifier), saves the table in the ``generate.py --words-npz`` layout (``words, tree_edges, W,
H2_I, brot``) and prints the official-heuristic cost prediction with the exact loader model
of the table (dense: the table as built; ``sparsity_report`` fields for the best J).  TABLE and
REPORT must be outside the repository (they are derived from competition data).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from vqcc import dfthcsos_compact as cm
from vqcc import dfthcsos_plan as plan
from vqcc import dfthcsos_words as words_mod

REPO = Path(__file__).resolve().parents[1]


def _outside_repo(path: Path) -> Path:
    path = path.expanduser().resolve()
    if REPO in path.parents:
        raise SystemExit(f"{path} is inside the repository; write derived tables elsewhere")
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    ap.add_argument("state")
    ap.add_argument("--brot", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--profile", default="thorough", choices=("fast", "balanced", "thorough"))
    ap.add_argument("--tree", default="official", choices=("official", "star", "star-cosupport"))
    ap.add_argument("--report")
    ap.add_argument("--data-dir", default=os.environ.get("VQCC_DATA_DIR") or os.environ.get("DATA"))
    ap.add_argument("--no-price", action="store_true")
    ap.add_argument("--lm-quantize", type=int, default=0, metavar="STAGES",
                    help="first snap rows to the grid in STAGES batches with LM refits "
                         "(vqcc.dfthcsos_compact.lm_quantize), then build_table on the result")
    ap.add_argument("--lm-steps", type=int, default=15)
    ap.add_argument("--polish-rounds", type=int, default=0)
    ap.add_argument("--aware", type=int, default=0, help="error-aware row quantizer radius")
    ap.add_argument("--polish-frac", type=float, default=0.05)
    ap.add_argument("--save-grid", help="also save the LM-quantized factorization (U,w,Woff,words)")
    ap.add_argument("--one-body", default="4,6", help="one-body word search radius,passes")
    ap.add_argument("--lambda-penalty", type=float, default=0.0)
    args = ap.parse_args(argv)

    out = _outside_repo(Path(args.out))
    report_path = _outside_repo(Path(args.report)) if args.report else out.with_suffix(".json")
    with np.load(args.state, allow_pickle=False) as z:
        if "words" in z.files and "W" in z.files:  # a saved table: decode its two-body rows
            wz = np.asarray(z["W"], dtype=np.float64)
            nn = z["words"].shape[1] + 1
            vec = words_mod.words_to_vectors(z["words"][nn:], z["tree_edges"], int(z["brot"]))
            fac = {"U": vec.reshape(wz.shape[0], wz.shape[1], nn), "w": wz,
                   "Woff": np.asarray(z["H2_I"], dtype=np.float64) - wz.sum(axis=1)}
        else:
            fac = {k: np.array(z[k], dtype=np.float64) for k in ("U", "w", "Woff")}
    r, b, c = fac["w"].shape
    n = fac["U"].shape[2]
    tree = None
    if args.tree == "star":
        tree = words_mod.star_tree(n)
    elif args.tree == "star-cosupport":
        tree = words_mod.star_tree(n, cm.star_order_by_cosupport(fac["U"]))
    t0 = time.time()
    if args.lm_quantize:
        from vqcc.dfthcsos_fit import load_target

        qtree = tree if tree is not None else words_mod._build_inputs(args.data_dir)[4]
        _, _, m = load_target(args.data_dir)
        gv, gw, _, e, _ = cm.lm_quantize(m, fac["U"], fac["w"], qtree, args.brot,
                                         stages=args.lm_quantize, steps=args.lm_steps,
                                         lambda_penalty=args.lambda_penalty,
                                         polish_rounds=args.polish_rounds,
                                         polish_frac=args.polish_frac,
                                         gauge=tree is not None, aware=args.aware,
                                         log=lambda s_: print(s_, flush=True))
        print(f"lm_quantize: grid err2 {e:.3f} mHa ({time.time() - t0:.0f}s)", flush=True)
        fac = {"U": gv, "w": gw, "Woff": fac["Woff"]}
        if args.save_grid:
            np.savez(_outside_repo(Path(args.save_grid)), **fac)
    ob = tuple(int(v) for v in args.one_body.split(","))
    table = words_mod.build_table(args.data_dir, args.brot, args.profile, factorization=fac,
                                  tree_edges=tree, one_body=ob)
    met = table["metrics"]
    print(f"shape {(r, b, c)} brot {args.brot} tree {args.tree}: error_1 {1e3 * met['error_1']:.3f} "
          f"error_2 {1e3 * met['error_2']:.3f} mHa, Lambda {met['Lambda']:.4f}, E_gap "
          f"{met['E_gap']:.4f}, lambda_eff {met['lambda_eff']:.4f}, feasible {table['feasible']} "
          f"({time.time() - t0:.0f}s)", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, words=table["words"], tree_edges=table["tree_edges"], W=table["W"],
             H2_I=table["H2_I"], brot=np.asarray(args.brot))
    rep = {"state": str(Path(args.state).resolve()), "table": str(out), "shape": [r, b, c],
           "brot": args.brot, "tree": args.tree, "profile": args.profile,
           "metrics": {k: (float(v) if not isinstance(v, bool) else v) for k, v in met.items()},
           "feasible": bool(table["feasible"]), "diagnostics": table.get("diagnostics"),
           "runtime_s": table["runtime_s"]}
    if not args.no_price:
        heur = plan.heuristic(args.data_dir, r, b, c, args.brot)
        lam = float(met["lambda_eff"]) if np.isfinite(met["lambda_eff"]) else 49.05
        rows = cm.predict_shape(heur, r, b, args.brot, lambda_eff=lam, words=table["words"],
                                limit=3)
        best = rows[0]
        sp = cm.sparsity_report(table["words"], args.brot, best["J"], max_anc=best["anc"],
                                exact=False)
        rep.update(heuristic=heur, prediction=rows,
                   sparsity={k: v for k, v in sp.items() if k != "files"},
                   files_m=[f["m"] for f in sp["files"]])
        print(f"  best J {best['J']} anc {best['anc']} K {best['K']}: T {best['T']:.0f} Q {best['Q']} "
              f"score {best['score']:.4e} ratio {best['ratio']:.3f}; zero words "
              f"{sp['zero_word_fraction']:.3f}, sum m {sp['sum_m']}", flush=True)
    report_path.write_text(json.dumps(rep, indent=1, default=str))
    print(f"  table {out}\n  report {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
