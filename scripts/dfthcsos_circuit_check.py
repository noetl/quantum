"""Build the ANGLE family of any table and check it with the OFFICIAL circuit simulator (MS-A2).

    python scripts/dfthcsos_circuit_check.py TABLE.npz --brot 8 [--batch-size auto|J]
        [--ancillas auto|A] [--address-order optimize|given] [--shots 64] [--report R.json]

For tables that are not yet feasible (error_2 > 20 mHa the verifier rejects before it prints
costs): the circuits are built exactly as ``tasks/dfthcsos/generate.py --factorization`` builds
them (exact planner, address order, ``vqcc.dfthcsos_qrom.family_from_words``), then the official
``recover_words_from_circuits`` (``<data>/verifiers/dfthcsos/scoreinfra/circuits.py``, imported at
run time) simulates every address, and the script checks that the loaded words equal the table,
compares the simulated Toffoli count with the model, and prints the official resource costs
(``resource_costs``) and the score ``lambda_eff * T * Q`` the verifier would give once the
accuracy gates pass.  Writes nothing but the optional report (outside the repository).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from vqcc import dfthcsos_assign as assign  # noqa: E402
from vqcc import dfthcsos_plan as plan  # noqa: E402
from vqcc import dfthcsos_qrom as qrom  # noqa: E402

REFERENCE_SCORE = 3_355_599_588.3155


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    ap.add_argument("table")
    ap.add_argument("--brot", type=int, required=True)
    ap.add_argument("--batch-size", default="auto", dest="batch_size")
    ap.add_argument("--ancillas", default="auto")
    ap.add_argument("--address-order", default="optimize", choices=("optimize", "given"),
                    dest="address_order")
    ap.add_argument("--shots", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report")
    ap.add_argument("--data-dir", default=os.environ.get("VQCC_DATA_DIR") or os.environ.get("DATA"))
    args = ap.parse_args(argv)

    root = Path(args.data_dir)
    sys.path.insert(0, str(root / "verifiers"))
    from dfthcsos import verify as V  # official, at run time
    from dfthcsos.scoreinfra import circuits as C

    with np.load(args.table, allow_pickle=False) as z:
        tab = {k: np.array(z[k]) for k in z.files}
    words = np.asarray(tab.get("words", tab.get("angle_words")), dtype=np.int64)
    tree = np.asarray(tab["tree_edges"], dtype=np.int64)
    w, h2 = np.asarray(tab["W"], np.float32), np.asarray(tab["H2_I"], np.float32)
    r, b, c = w.shape
    heur = plan.heuristic(root, r, b, c, args.brot)
    t0 = time.time()
    j = None if args.batch_size == "auto" else int(args.batch_size)
    anc = None if args.ancillas == "auto" else int(args.ancillas)
    entry = {"kept": "given"}
    if j is None or anc is None:
        orders: dict = {}

        def reorder(jj):
            orders[jj] = assign.order_addresses(words, r, b, jj)
            return assign.apply_address_order(words, w, h2, orders[jj])[0]

        j, anc, rows = plan.choose_exact(
            args.brot, words, heur=heur, j=j, anc=anc,
            reorder=reorder if args.address_order == "optimize" else None)
        print(f"planner: J {j} anc {anc} (exact, {time.time() - t0:.0f}s)", flush=True)
        if args.address_order == "optimize":
            entry = {"kept": rows[0]["order"], "given_product": rows[0]["given_product"],
                     "ordered_product": rows[0]["ordered_product"]}
            if rows[0]["order"] == "ordered":
                words, w, h2 = assign.apply_address_order(words, w, h2, orders[j])
            print(f"address order (priced for every J): {entry}", flush=True)
    elif args.address_order == "optimize":
        words, w, h2, entry = assign.best_address_order(words, w, h2, j, args.brot, max_anc=anc)
        print(f"address order: {entry}", flush=True)
    t1 = time.time()
    circuits, plans = qrom.family_from_words(words, j, args.brot, max_anc=anc, return_plans=True)
    model = sum(p.toffoli for p in plans)
    print(f"built K={len(circuits)} circuits ({time.time() - t1:.0f}s), qubits "
          f"{max(int(ci.num_qubits) for ci in circuits)}, model one pass {model:,.1f}", flush=True)
    t2 = time.time()
    got, layout, toffoli = C.recover_words_from_circuits(
        circuits, num_vectors=len(words), num_angles=75, shots_per_address=args.shots,
        seed=args.seed)
    same = bool(np.array_equal(got, words))
    print(f"official simulation ({time.time() - t2:.0f}s): words equal table: {same}; Toffoli "
          f"(both passes) {toffoli:,.3f} vs model {2 * model:,.1f}", flush=True)
    from vqcc.dfthcsos_baseline_words import decode_words

    u_dec = decode_words(got, tree, args.brot)[76:].reshape(r, b, 76).astype(np.float32)
    params = {"U": u_dec, "W": w, "H2_I": h2,
              "H1_I": np.float32(0.0), "Hsym_lower": np.zeros(76 * 77 // 2, np.float32)}
    inputs = V.load_inputs(params)
    met = V.evaluate_words(inputs, got, tree, args.brot)
    res = V.resource_costs(inputs, circuits, args.brot, toffoli)
    lam = float(met["lambda_eff"])
    score = lam * float(res["toffoli"]) * int(res["qubits"])
    reason = V.rejection_reason(met, res)
    print(f"metrics: error_1 {1e3 * met['error_1']:.3f} error_2 {1e3 * met['error_2']:.3f} mHa, "
          f"Lambda {met['Lambda']:.4f}, E_gap {met['E_gap']:.4f}, lambda_eff {lam:.4f}", flush=True)
    print(f"official costs: T {res['toffoli']:,.3f} (angles {res['angles_toffoli']:,.3f} + "
          f"heuristic {res['heuristic_toffoli']}), Q {res['qubits']} (persistent "
          f"{res['persistent_qubits']}, temporary {res['temporary_qubits']}), angle qubits "
          f"{res['angles_qubits']}; score if accepted {score:.6e} = "
          f"{REFERENCE_SCORE / score:.4f}x reference; verifier verdict: "
          f"{'PASS' if reason is None else 'REJECT (' + reason + ')'}", flush=True)
    if args.report:
        rp = Path(args.report).expanduser().resolve()
        if REPO in rp.parents:
            raise SystemExit("write the report outside the repository")
        rp.write_text(json.dumps({
            "table": str(Path(args.table).resolve()), "J": j, "anc": anc,
            "address_order": entry, "words_equal": same, "toffoli_sim": toffoli,
            "toffoli_model_two_pass": 2 * model, "metrics": {k: (float(v) if not isinstance(
                v, bool) else v) for k, v in met.items()},
            "resources": {k: (v if isinstance(v, (bool, str)) else float(v))
                          for k, v in res.items()},
            "score_if_accepted": score, "ratio": REFERENCE_SCORE / score,
            "rejection_reason": reason}, indent=1))
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
