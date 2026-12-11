"""De-risk driver for the linear shared-pool ANGLE loader (``vqcc/dfthcsos_linloader.py``), cpl5.

    python scripts/dfthcsos_linloader_derisk.py count  TABLE.npz --j 5 --file 7 --tries 8 [--circ-out C.json]
    python scripts/dfthcsos_linloader_derisk.py verify TABLE.npz --j 5 --file 7 --circ C.json
    python scripts/dfthcsos_linloader_derisk.py score  OUT_DIR/*.json

``count``: builds the table file ``k`` really loads (``delta_k = batch_k XOR batch_{k-1}``,
``vqcc.dfthcsos_qrom.delta_tables``, generate.py's column order), runs the linear constructor
(best of ``--tries`` seeds, every candidate verified on all rows), and prints ANDs, Toffolis per
pass after degenerate gates, live / non-constant bits, peak live and qubits.

``verify``: emits the kickmix circuit of the saved construction and runs the OFFICIAL
``recover_words_from_circuits`` (``<data>/verifiers/dfthcsos/scoreinfra/circuits.py``, imported
at run time, not copied) on every address, forward and reverse.  For ``k > 0`` the family is
``[repo unary loader of batch_{k-1}, linear loader of delta_k]`` so the word registers hold batch
``k-1`` on entry, as in the real family; the recovered words must equal ``[batch_{k-1},
batch_k]``.  The unary file is also run alone and its Toffolis subtracted.

``score``: sums per-file counts into a pass total and prices it (official resource formula).
Reads the table only; writes only the optional JSON outputs (keep them outside the repository).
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

from vqcc import dfthcsos_linloader as ll  # noqa: E402
from vqcc import dfthcsos_mcsearch as ms  # noqa: E402
from vqcc import dfthcsos_qrom as qrom  # noqa: E402

BASELINE = {"pass": 10_446, "T": 28_676, "Q": 495, "x": 5.0008}


def _outside_repo(path: str) -> Path:
    p = Path(path).expanduser().resolve()
    if REPO == p or REPO in p.parents:
        raise SystemExit("write outputs outside the repository")
    return p


def _words(path: str) -> np.ndarray:
    with np.load(path, allow_pickle=False) as z:
        return np.asarray(z["words"], dtype=np.int64)


def cmd_count(a) -> int:
    words = _words(a.table)
    n = qrom.selection_bits(words.shape[0])
    F = ll.file_bits(words, a.j, a.brot)[a.file]
    K = ll.pool_width(n, a.j, a.brot)
    t0 = time.time()
    c = ll.construct(F, n, K, tries=a.tries, seed=a.seed + 1000 * a.file)
    v = ms.verify(c, F)
    cnt = ll.count(c, F.shape[1])
    nonconst = int(((F != F[:1]).any(axis=0)).sum())
    row = {"J": a.j, "file": a.file, "m": int(F.shape[1]), "K": K, "nonzero_bits": int(F.any(axis=0).sum()),
           "live_bits": nonconst, "ands": c.num_ands, "pool": cnt["pool"], "products": cnt["products"],
           "degenerate": cnt["degenerate"], "toffoli": cnt["toffoli"], "peak_live": v["peak_live"],
           "qubits": cnt["qubits"], "ok": v["ok"], "tries": a.tries, "seconds": round(time.time() - t0, 1)}
    if a.circ_out:
        _outside_repo(a.circ_out).write_text(json.dumps(c.to_json()))
    if a.out:
        _outside_repo(a.out).write_text(json.dumps(row))
    print(json.dumps(row), flush=True)
    return 0 if v["ok"] else 1


def cmd_verify(a) -> int:
    data_dir = a.data_dir or os.environ.get("VQCC_DATA_DIR")
    sys.path.insert(0, str(Path(data_dir) / "verifiers"))
    from dfthcsos.scoreinfra import circuits as C  # official, at run time

    words = _words(a.table)
    n = qrom.selection_bits(words.shape[0])
    deltas = ll.file_tables(words, a.j)
    k = a.file
    acc = np.zeros_like(deltas[0])
    batches = []
    for d in deltas:
        acc = acc ^ d
        batches.append(acc.copy())
    c = ms.Circuit.from_json(json.loads(Path(a.circ).read_text()))
    F = ms.table_bits(deltas[k], a.brot)
    chk = ms.verify(c, F)
    if not chk["ok"]:
        raise SystemExit("saved construction does not load this file")
    cnt = ll.count(c, F.shape[1])
    t0 = time.time()
    lin = ll.build_circuit(c, a.j, a.brot)
    build_s = round(time.time() - t0, 1)
    rep = {"J": a.j, "file": k, "ands": c.num_ands, "model_toffoli": cnt["toffoli"],
           "degenerate": cnt["degenerate"], "qubits": int(lin.num_qubits),
           "within_cap": int(lin.num_qubits) <= ll.QUBIT_CAP, "build_seconds": build_s}
    t0 = time.time()
    if k == 0:
        fam, expect, pre_toff = [lin], batches[0], 0.0
    else:
        max_anc = ll.QUBIT_CAP - n - a.j * a.brot
        pre = qrom.build_angle_circuit(batches[k - 1], a.brot, n, max_anc=max_anc)
        _, _, pre_t = C.recover_words_from_circuits(
            [pre], num_vectors=words.shape[0], num_angles=a.j, shots_per_address=a.shots,
            seed=a.seed)
        pre_toff = float(pre_t)
        fam = [pre, lin]
        expect = np.concatenate([batches[k - 1], batches[k]], axis=1)
        rep["prefix_qubits"] = int(pre.num_qubits)
    try:
        got, layout, toff = C.recover_words_from_circuits(
            fam, num_vectors=words.shape[0], num_angles=expect.shape[1],
            shots_per_address=a.shots, seed=a.seed)
        rep["words_match"] = bool(np.array_equal(got, expect))
        rep["toffoli_fwd_rev_family"] = float(toff)
        rep["toffoli_fwd_rev_prefix"] = pre_toff
        rep["toffoli_per_pass"] = (float(toff) - pre_toff) / 2
        rep["toffoli_equals_ands"] = abs(rep["toffoli_per_pass"] - cnt["toffoli"]) < 1e-9
        rep["brot"], rep["layout_J"] = layout.brot, layout.batch_size
        rep["verdict"] = "PASS" if rep["words_match"] and rep["within_cap"] and rep["toffoli_equals_ands"] else "FAIL"
    except Exception as exc:  # noqa: BLE001  report the official rejection verbatim
        rep["verdict"] = "FAIL"
        rep["error"] = f"{type(exc).__name__}: {exc}"
    rep["verify_seconds"] = round(time.time() - t0, 1)
    rep["shots_per_address"] = a.shots
    if a.out:
        _outside_repo(a.out).write_text(json.dumps(rep))
    print(json.dumps(rep), flush=True)
    return 0 if rep["verdict"] == "PASS" else 1


def cmd_score(a) -> int:
    rows = [json.loads(Path(p).read_text()) for p in a.files]
    by_j: dict = {}
    for r in rows:
        by_j.setdefault(r["J"], []).append(r)
    for j, rs in sorted(by_j.items()):
        rs.sort(key=lambda r: r["file"])
        p = sum(r["toffoli"] for r in rs)
        s = ll.score(p, j, a.brot)
        print(json.dumps({"J": j, "files": len(rs), "pass": p, "ands": sum(r["ands"] for r in rs),
                          "max_peak": max(r["peak_live"] for r in rs),
                          "max_qubits": max(r["qubits"] for r in rs), **s,
                          "vs_baseline": s["x"] / BASELINE["x"] - 1}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("count", "verify"):
        s = sub.add_parser(name)
        s.add_argument("table")
        s.add_argument("--j", type=int, required=True)
        s.add_argument("--file", type=int, required=True)
        s.add_argument("--brot", type=int, default=8)
        s.add_argument("--seed", type=int, default=0)
        s.add_argument("--out")
    sub.choices["count"].add_argument("--tries", type=int, default=8)
    sub.choices["count"].add_argument("--circ-out")
    sub.choices["verify"].add_argument("--circ", required=True)
    sub.choices["verify"].add_argument("--shots", type=int, default=64)
    sub.choices["verify"].add_argument("--data-dir")
    sc = sub.add_parser("score")
    sc.add_argument("files", nargs="+")
    sc.add_argument("--brot", type=int, default=8)
    a = ap.parse_args(argv)
    return {"count": cmd_count, "verify": cmd_verify, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
