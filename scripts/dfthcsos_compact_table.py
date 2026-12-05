"""Quantize a compact factorization into a verifier table and price it (research, MS-A2).

    python scripts/dfthcsos_compact_table.py STATE.npz --brot 8 --out TABLE.npz \
        [--profile thorough] [--tree auto|input|official|star|star-cosupport|star-assign]
        [--assign-j J] [--report REPORT.json] [--lmq-ckpt CKPT.npz [--lmq-resume]]
    python scripts/dfthcsos_compact_table.py --price-only TABLE.npz --brot 8   # E1+E2 price

``STATE.npz`` holds research coordinates ``U, w, Woff`` (``vqcc.dfthcsos_compact`` output) or
is a saved table (``words, tree_edges, W, H2_I, brot``; its two-body rows are decoded, e.g. to
polish an LM-quantized table with ``--lm-quantize 1 --lm-steps 0 --polish-rounds N``).
``--tree auto`` (default) is ``input`` for a saved table (its stored tree and ordering are kept)
and ``official`` for research coordinates; moving a table to another tree needs an explicit
``--tree official|star|...``.  ``--lmq-ckpt`` checkpoints ``--lm-quantize`` after every stage
and polish round (versioned: configuration, source fingerprint, stage/polish cursor);
``--lmq-resume`` continues an interrupted run from it exactly.
Runs ``build_table(data_dir, brot, profile, factorization=..., tree_edges=...)`` (progressive
quantization, global refits, offsets, gauge; official ``evaluate`` metrics, not the circuit
verifier), saves the table in the ``generate.py --words-npz`` layout (``words, tree_edges, W,
H2_I, brot``) and prints the official-heuristic cost prediction with the exact loader model
of the table (dense: the table as built; ``sparsity_report`` fields for the best J), then the
full E1+E2 prediction (``vqcc.dfthcsos_assign.predict_full``: exact planner over every J, address
order, per-file m / runs / Toffolis, T, Q, score, ratio).  ``--tree star-assign`` picks the star
child order with ``vqcc.dfthcsos_assign.star_assign_order`` (slot -> file grouping on the
nearest-rounded support, at ``--assign-j`` or the exact planner's J on that estimate) before
quantizing.  ``--price-only TABLE.npz`` skips quantization and prices a saved table (its metrics
come from the official ``evaluate``).  TABLE and REPORT must be outside the repository (they
are derived from competition data).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from vqcc import dfthcsos_assign as assign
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
    ap.add_argument("--tree", default="auto",
                    choices=("auto", "input", "official", "star", "star-cosupport", "star-assign"),
                    help="auto: input for a saved table, official for U/w/Woff states")
    ap.add_argument("--assign-j", type=int, default=None, dest="assign_j",
                    help="J for --tree star-assign (default: exact planner on the estimate)")
    ap.add_argument("--price-only", action="store_true", dest="price_only",
                    help="STATE is a saved table (words-npz layout): evaluate and price only")
    ap.add_argument("--gauge-starts", type=int, default=0, dest="gauge_starts",
                    help="--price-only: also price after the global column gauge with this many "
                         "starts per group (what generate.py --gauge global would submit)")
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
    ap.add_argument("--lmq-ckpt", help="--lm-quantize checkpoint (after every stage/round)")
    ap.add_argument("--lmq-resume", action="store_true",
                    help="resume --lm-quantize from --lmq-ckpt (same arguments and input)")
    args = ap.parse_args(argv)
    if args.lmq_resume and not args.lmq_ckpt:
        ap.error("--lmq-resume needs --lmq-ckpt")

    if args.price_only:
        return _price_only(args)
    out = _outside_repo(Path(args.out))
    report_path = _outside_repo(Path(args.report)) if args.report else out.with_suffix(".json")
    source_tree = None
    with np.load(args.state, allow_pickle=False) as z:
        if "words" in z.files and "W" in z.files:  # a saved table: decode its two-body rows
            wz = np.asarray(z["W"], dtype=np.float64)
            nn = z["words"].shape[1] + 1
            source_tree = np.asarray(z["tree_edges"], dtype=np.int64)
            vec = words_mod.words_to_vectors(z["words"][nn:], source_tree, int(z["brot"]))
            fac = {"U": vec.reshape(wz.shape[0], wz.shape[1], nn), "w": wz,
                   "Woff": np.asarray(z["H2_I"], dtype=np.float64) - wz.sum(axis=1)}
        else:
            fac = {k: np.array(z[k], dtype=np.float64) for k in ("U", "w", "Woff")}
    r, b, c = fac["w"].shape
    n = fac["U"].shape[2]
    tree_mode = args.tree
    if tree_mode == "auto":
        tree_mode = "input" if source_tree is not None else "official"
    if tree_mode == "input" and source_tree is None:
        raise SystemExit("--tree input needs a saved table (words, tree_edges, W, H2_I, brot)")
    tree = None
    if tree_mode == "input":
        official = words_mod._build_inputs(args.data_dir)[4]  # noqa: SLF001
        tree = None if np.array_equal(official, source_tree) else source_tree
        print(f"tree: the table's stored tree ({'official' if tree is None else 'explicit'})",
              flush=True)
    elif tree_mode == "star":
        tree = words_mod.star_tree(n)
    elif tree_mode == "star-cosupport":
        tree = words_mod.star_tree(n, cm.star_order_by_cosupport(fac["U"]))
    assign_info = None
    if tree_mode == "star-assign":
        start = cm.star_order_by_cosupport(fac["U"])
        j = args.assign_j
        if j is None:
            heur0 = plan.heuristic(args.data_dir, r, b, c, args.brot)
            est = assign.estimated_words(fac["U"], args.brot, start)
            j = plan.table_exact(args.brot, est, heur=heur0, exact_top=3)[0]["J"]
        order, assign_info = assign.star_assign_order(fac["U"], args.brot, j, start_order=start)
        tree = words_mod.star_tree(n, order)
        print(f"star-assign J {j}: sum m (estimate) {assign_info['rounds'][0]['sum_m_before']} -> "
              f"{assign_info['rounds'][-1]['sum_m_after']}", flush=True)
    t0 = time.time()
    if args.lm_quantize:
        from vqcc.dfthcsos_fit import load_target

        qtree = tree if tree is not None else words_mod._build_inputs(args.data_dir)[4]
        _, _, m = load_target(args.data_dir)
        ckpt = str(_outside_repo(Path(args.lmq_ckpt))) if args.lmq_ckpt else None
        lmq_state = None
        if args.lmq_resume and Path(ckpt).exists():
            lmq_state = cm._load_npz(ckpt)  # noqa: SLF001
        gv, gw, _, e, _ = cm.lm_quantize(m, fac["U"], fac["w"], qtree, args.brot,
                                         stages=args.lm_quantize, steps=args.lm_steps,
                                         lambda_penalty=args.lambda_penalty,
                                         polish_rounds=args.polish_rounds,
                                         polish_frac=args.polish_frac,
                                         gauge=tree is not None, aware=args.aware,
                                         ckpt=ckpt, state=lmq_state,
                                         log=lambda s_: print(s_, flush=True))
        print(f"lm_quantize: grid err2 {e:.3f} mHa ({time.time() - t0:.0f}s)", flush=True)
        fac = {"U": gv, "w": gw, "Woff": fac["Woff"]}
        if args.save_grid:
            np.savez(_outside_repo(Path(args.save_grid)), **fac)
    ob = tuple(int(v) for v in args.one_body.split(","))
    table = words_mod.build_table(args.data_dir, args.brot, args.profile, factorization=fac,
                                  tree_edges=tree, one_body=ob)
    met = table["metrics"]
    print(f"shape {(r, b, c)} brot {args.brot} tree {tree_mode}: error_1 {1e3 * met['error_1']:.3f} "
          f"error_2 {1e3 * met['error_2']:.3f} mHa, Lambda {met['Lambda']:.4f}, E_gap "
          f"{met['E_gap']:.4f}, lambda_eff {met['lambda_eff']:.4f}, feasible {table['feasible']} "
          f"({time.time() - t0:.0f}s)", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, words=table["words"], tree_edges=table["tree_edges"], W=table["W"],
             H2_I=table["H2_I"], brot=np.asarray(args.brot))
    rep = {"state": str(Path(args.state).resolve()), "table": str(out), "shape": [r, b, c],
           "brot": args.brot, "tree": tree_mode, "profile": args.profile,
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
        full = assign.predict_full(table["words"], table["W"], table["H2_I"], args.brot, heur, lam)
        rep["full_prediction"] = full
        rep["star_assign"] = assign_info
        _print_full(full)
    report_path.write_text(json.dumps(rep, indent=1, default=str))
    print(f"  table {out}\n  report {report_path}", flush=True)
    return 0


def _print_full(full: dict) -> None:
    print(f"  E1+E2: J {full['J']} anc {full['anc']} (used {full['ancilla_used']}) K {full['K']} "
          f"qubits {full['qubits']}: T {full['T']:,.1f} Q {full['Q']} lambda_eff "
          f"{full['lambda_eff']:.4f} score {full['score']:.6e} ratio {full['ratio']:.4f}; "
          f"address order {full['address_order'].get('kept')}", flush=True)
    print("  files m/runs/toffoli: " + ", ".join(
        f"{f['m']}/{f['runs']}/{f['toffoli']:.0f}" for f in full["files"]), flush=True)


def _price_only(args) -> int:
    with np.load(args.state, allow_pickle=False) as z:
        tab = {k: np.array(z[k]) for k in ("words", "tree_edges", "W", "H2_I")}
    r, b, c = tab["W"].shape
    # U as generate.py submits it: the decoded two-body rows (the words carry the vectors)
    from vqcc.dfthcsos_baseline_words import decode_words
    u_dec = decode_words(tab["words"], tab["tree_edges"], args.brot)[76:].reshape(r, b, 76)
    params = {"U": u_dec.astype(np.float32), "W": tab["W"], "H2_I": tab["H2_I"]}
    met = words_mod.evaluate(params, tab["words"], tab["tree_edges"], args.brot,
                             verifier_root=Path(args.data_dir) / "verifiers")
    heur = plan.heuristic(args.data_dir, r, b, c, args.brot)
    lam = float(met["lambda_eff"]) if np.isfinite(met["lambda_eff"]) else 49.05
    print(f"shape {(r, b, c)} brot {args.brot}: error_1 {1e3 * met['error_1']:.3f} error_2 "
          f"{1e3 * met['error_2']:.3f} mHa, Lambda {met['Lambda']:.4f}, E_gap {met['E_gap']:.4f}, "
          f"lambda_eff {met['lambda_eff']:.4f}", flush=True)
    full = assign.predict_full(tab["words"], tab["W"], tab["H2_I"], args.brot, heur, lam)
    _print_full(full)
    gauged = None
    if args.gauge_starts > 0:
        from vqcc import dfthcsos_gauge as gauge

        t0 = time.time()
        w32 = np.asarray(tab["W"], np.float32)
        native = np.asarray(tab["H2_I"], np.float64) - np.sum(np.asarray(w32, np.float64), axis=1)
        lam_h1 = float(met["Lambda"]) - gauge.lambda_h2(w32, native)
        fit = gauge.global_gauge_polish(w32, native, starts=args.gauge_starts, seed=0,
                                        min_lambda_h2=49.02 - lam_h1)
        gw, gh, _ = words_mod.round_submitted_weights(fit.weights, fit.offsets)
        met2 = words_mod.evaluate(dict(params, W=gw, H2_I=gh), tab["words"], tab["tree_edges"],
                                  args.brot, verifier_root=Path(args.data_dir) / "verifiers")
        lam2 = float(met2["lambda_eff"])
        print(f"  gauge ({args.gauge_starts} starts, {time.time() - t0:.0f}s): Lambda "
              f"{met['Lambda']:.4f} -> {met2['Lambda']:.4f}, lambda_eff {lam:.4f} -> {lam2:.4f}, "
              f"error_2 {1e3 * met2['error_2']:.3f} mHa", flush=True)
        gauged = {"metrics": {k: (float(v) if not isinstance(v, bool) else v)
                              for k, v in met2.items()},
                  "score": full["score"] * lam2 / lam, "ratio": full["ratio"] * lam / lam2}
        print(f"  gauged score {gauged['score']:.6e} ratio {gauged['ratio']:.4f}", flush=True)
    if args.report:
        rp = _outside_repo(Path(args.report))
        rp.write_text(json.dumps({"table": str(Path(args.state).resolve()), "metrics": {
            k: (float(v) if not isinstance(v, bool) else v) for k, v in met.items()},
            "full_prediction": full, "gauged": gauged}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
