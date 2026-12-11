"""Spike driver for the cached-product ANGLE loader (``vqcc/dfthcsos_cploader.py``), run on MS-A2.

    python scripts/dfthcsos_cploader_spike.py TABLE.npz --brot 8 --j 5 --col 31 --b 6 \
        [--share] [--verify] [--out OUT.json] [--bounds]

Takes a ``J``-word slice (columns ``col .. col+J-1``) of the table's ``words``, prints the counting
model / lower bounds (``--bounds``), plans the loader for each ``--b``, and with ``--verify``
builds the kickmix circuit and runs the OFFICIAL ``recover_words_from_circuits``
(``<data>/verifiers/dfthcsos/scoreinfra/circuits.py``, imported at run time, not copied) on the
single file (``num_angles = J``): every address, forward and reverse, phase / workspace /
selection checks, the loaded words compared with the slice, and the mean Toffolis per pass.
The repository's unary loader (``vqcc.dfthcsos_qrom``) on the same slice is priced for reference.
Reads the table only; writes nothing but the optional JSON report (outside the repository).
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

from vqcc import dfthcsos_cploader as cp  # noqa: E402
from vqcc import dfthcsos_qrom as qrom  # noqa: E402


def verify_file(circ, table, data_dir, shots: int, seed: int) -> dict:
    sys.path.insert(0, str(Path(data_dir) / "verifiers"))
    from dfthcsos.scoreinfra import circuits as C  # official, at run time

    t0 = time.time()
    words, layout, toffoli = C.recover_words_from_circuits(
        [circ], num_vectors=table.shape[0], num_angles=table.shape[1],
        shots_per_address=shots, seed=seed)
    return {"words_match": bool(np.array_equal(words, table)), "toffoli_fwd_rev": float(toffoli),
            "toffoli_per_pass": float(toffoli) / 2, "qubits": int(circ.num_qubits),
            "within_cap": int(circ.num_qubits) <= C_QUBIT_CAP, "brot": layout.brot,
            "J": layout.batch_size, "seconds": round(time.time() - t0, 1)}


C_QUBIT_CAP = 128


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    ap.add_argument("table")
    ap.add_argument("--brot", type=int, default=8)
    ap.add_argument("--j", type=int, required=True)
    ap.add_argument("--col", type=int, default=0)
    ap.add_argument("--b", type=int, nargs="+", default=[6])
    ap.add_argument("--no-share", action="store_true")
    ap.add_argument("--max-share-depth", type=int)
    ap.add_argument("--tries", type=int, default=4)
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--order", default="top", choices=("top", "bottom"))
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--unary", action="store_true", help="also price the repo's unary loader")
    ap.add_argument("--bounds", action="store_true")
    ap.add_argument("--shots", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--data-dir", default=os.environ.get("VQCC_DATA_DIR"))
    args = ap.parse_args(argv)

    with np.load(args.table, allow_pickle=False) as z:
        words = np.asarray(z["words"], dtype=np.int64)
    table = words[:, args.col: args.col + args.j]
    if table.shape[1] != args.j:
        raise SystemExit("slice out of range")
    L = table.shape[0]
    report: dict = {"col": args.col, "J": args.j, "rows": L, "brot": args.brot,
                    "entropy_bits_per_row": round(cp.row_entropy_bits(table, args.brot), 2)}
    if args.bounds:
        report["bounds"] = cp.bounds(L, args.j, args.brot,
                                     bits_per_row=report["entropy_bits_per_row"])
        report["bounds_uniform"] = cp.bounds(L, args.j, args.brot)
    if args.unary:
        n = qrom.selection_bits(L)
        max_anc = cp.QUBIT_CAP - n - args.j * args.brot
        lp = qrom.plan_loader(table, args.brot, n, max_anc)
        report["unary"] = {"toffoli": lp.toffoli, "ancilla": lp.ancilla, "max_anc": max_anc}
    runs = []
    for b in args.b:
        t0 = time.time()
        p = cp.plan(table, args.brot, b, share=not args.no_share, seed=args.seed,
                    max_share_depth=args.max_share_depth, tries=args.tries,
                    passes=args.passes, order=args.order)
        c = cp.count(p)
        row = {"b": b, "share": not args.no_share, **c, "plan_seconds": round(time.time() - t0, 1)}
        if args.verify:
            if c["qubits"] > cp.QUBIT_CAP:
                row["verify"] = "skipped: over the qubit cap"
            else:
                t1 = time.time()
                circ = cp.build_circuit(table, args.brot, b, p=p)
                row["build_seconds"] = round(time.time() - t1, 1)
                row["verify"] = verify_file(circ, table, args.data_dir, args.shots, args.seed)
        runs.append(row)
        print(json.dumps(row), flush=True)
    report["runs"] = runs
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps({k: v for k, v in report.items() if k != "runs"}, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
