"""cpl3 scale-model gap test: chained / shared-pool / two-pool AND loaders vs counting bounds.

    python scripts/dfthcsos_gaptest.py TABLE.npz --suite main --out OUT.jsonl [--workers 16]
        [--budget 900] [--seeds 2] [--circuits DIR]

For each sub-instance (``2^n`` consecutive rows, ``J`` word columns of the table, or a uniform
random control of the same shape) it computes

* (a) cpl1's planner cost (``vqcc.dfthcsos_cploader.plan`` with ``sel_bits = n``, best ``b``
  whose ancilla fits the spare budget ``W``), checked by the exact basis simulator of the tests;
* (b) the two-pool class by local search (``vqcc.dfthcsos_mcsearch``, class ``twopool``);
* (c) shared-pool (``pool``) and ``chained`` by local search, and SAT exact synthesis
  (``sat``) for the small calibration sizes;
* the counting bounds (:func:`vqcc.dfthcsos_mcsearch.lower_bounds`).

Every reported circuit is re-verified on all rows (``verify``).  Width budget: ``W =
round(77/40 * m)`` spare qubits (production: 128 = 11 select + 40 targets + 77), ``S = n + W``.
``H`` = rows x the per-column empirical entropy over the FULL column (all table rows); random
controls use ``H = rows * 8 J``.  Reads the table only; writes the JSONL report and optional
circuit JSONs outside the repository.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from vqcc import dfthcsos_mcsearch as ms  # noqa: E402

BROT = 8


def spare(m: int) -> int:
    return int(round(77 / 40 * m))


def suite(name: str) -> list:
    """Instance list: dicts (kind, n, J, col, row0, seed)."""

    out = []
    if name in ("sat", "sat5"):  # calibration: tiny, bit-slices of one word (m = mbits)
        for n in ((4, 5) if name == "sat" else (5,)):
            for mb in ((2, 3, 4) if name == "sat" else (3, 4)):
                for col, r0 in ((3, 0), (40, 0), (40, 512)):
                    out.append({"kind": "real", "n": n, "J": 1, "col": col, "row0": r0, "mbits": mb})
                out.append({"kind": "random", "n": n, "J": 1, "seed": 7, "mbits": mb})
        return out
    if name == "satdesc":  # SAT as a heuristic, larger sizes
        for col, r0 in ((40, 0), (3, 0)):
            out.append({"kind": "real", "n": 6, "J": 1, "col": col, "row0": r0, "mbits": 4})
            out.append({"kind": "real", "n": 7, "J": 1, "col": col, "row0": r0})
        out.append({"kind": "random", "n": 6, "J": 1, "seed": 7, "mbits": 4})
        out.append({"kind": "random", "n": 7, "J": 1, "seed": 1})
        return out
    if name in ("main", "n7"):
        for col in (3, 12, 40, 55):
            for r0 in ((0, 640, 1280) if col in (3, 40) else (896,)):
                out.append({"kind": "real", "n": 7, "J": 1, "col": col, "row0": r0})
        for s in (1, 2):
            out.append({"kind": "random", "n": 7, "J": 1, "seed": s})
    if name in ("main", "n8"):  # n = 8 needs m = 16 (W = 31): R / S^2 production-like
        for col, r0 in ((3, 0), (3, 1024), (40, 0), (40, 1024), (55, 512)):
            out.append({"kind": "real", "n": 8, "J": 2, "col": col, "row0": r0})
        for s in (1, 2):
            out.append({"kind": "random", "n": 8, "J": 2, "seed": s})
    if name in ("main", "m16"):
        for col, r0 in ((3, 0), (40, 512), (55, 1280)):
            out.append({"kind": "real", "n": 7, "J": 2, "col": col, "row0": r0})
        out.append({"kind": "random", "n": 7, "J": 2, "seed": 1})
    return out


def instance_data(inst: dict, words) -> tuple:
    """``(F bits (R, m), words (R, J) or None, H)``."""

    R = 1 << inst["n"]
    J = inst["J"]
    if inst["kind"] == "real":
        w = np.asarray(words[inst["row0"]: inst["row0"] + R, inst["col"]: inst["col"] + J])
        H = R * sum(ms.entropy_bits(words[:, inst["col"] + j], BROT) for j in range(J))
    else:
        rng = np.random.default_rng(inst["seed"])
        w = rng.integers(0, 1 << BROT, size=(R, J))
        H = float(R * BROT * J)
    F = ms.table_bits(w, BROT)
    if "mbits" in inst:  # calibration bit slice: the LOW mbits bits of the word
        F = F[:, : inst["mbits"]]
        H = H * inst["mbits"] / BROT if inst["kind"] == "real" else float(R * inst["mbits"])
        w = None
    return F, w, H


def tag(inst: dict) -> str:
    if inst["kind"] == "real":
        s = f"n{inst['n']}_J{inst['J']}_c{inst['col']}_r{inst['row0']}"
    else:
        s = f"n{inst['n']}_J{inst['J']}_rand{inst['seed']}"
    return s + (f"_mb{inst['mbits']}" if "mbits" in inst else "")


def run_cpl1(w, n: int, W: int) -> dict:
    from tests.test_dfthcsos_cploader import run_basis
    from vqcc import dfthcsos_cploader as cp

    best = None
    for b in range(0, n + 1):
        p = cp.plan(w, BROT, b, sel_bits=n, tries=8)
        c = cp.count(p)
        if c["ancilla"] <= W and (best is None or c["toffoli"] < best[0]["toffoli"]):
            best = (c, p, b)
    if best is None:
        return {"ok": False, "note": "no b fits W"}
    c, p, b = best
    toff, peak = run_basis(w, BROT, p, reps=1)  # asserts the XOR result on every row
    toff = np.asarray(toff, dtype=float)
    return {"ok": True, "ands": int(c["toffoli"]), "b": b, "peak_live": int(c["ancilla"]),
            "basis_sim_toffoli_max": float(toff.max()), "basis_sim_toffoli_mean": float(toff.mean()),
            "basis_sim_ok": True}


def classes_for(inst: dict, F, W: int) -> dict:
    n = inst["n"]
    a = n // 2
    b = n - a
    ka, kb = (1 << a) - a - 1, (1 << b) - b - 1
    if ka + kb > W:
        ka = round(W * ka / (ka + kb))
        kb = W - ka
    return {"chained": {}, "pool": {"pool": W},
            "twopool": {"split": (ka, kb), "hi_bits": a}}


def best_linear(F, n, method, W, kw, seed, budget_s, bilinear_t: int = 0):
    """Best of many linear constructions (pool sizes / kinds, output orders, random v's)."""

    rng = np.random.default_rng(1000 + seed)
    m = F.shape[1]
    best, t0, k = None, time.time(), 0
    while time.time() - t0 < budget_s:
        k += 1
        order = rng.permutation(m) if k > 1 else None
        try:
            if method == "pool":
                K = int(rng.integers(max(0, W // 2), W + 1)) if k > 2 else W
                pk = "mono" if k % 2 else "rand"
                if bilinear_t:
                    K, pk = W, "rand"
                c = ms.linear_construct(F, n, "pool", W, K=K, pool_kind=pk, rng=rng, order=order,
                                        bilinear_t=bilinear_t)
            else:
                ka, kb = kw["split"]
                if k > 2:  # vary the split within the budget
                    ka = int(rng.integers(0, W + 1))
                    kb = int(rng.integers(0, W - ka + 1))
                c = ms.linear_construct(F, n, "twopool", W, split=(ka, kb),
                                        hi_bits=kw["hi_bits"], rng=rng, order=order)
        except RuntimeError:
            continue
        if best is None or c.num_ands < best.num_ands:
            best = c
    return best


def task(args) -> dict:
    inst, method, seed, budget, table_path, circ_dir = args
    with np.load(table_path, allow_pickle=False) as z:
        words = np.asarray(z["words"], dtype=np.int64)
    F, w, H = instance_data(inst, words)
    n = inst["n"]
    m = F.shape[1]
    W = spare(m)
    lb = ms.lower_bounds(H, n, m, W)
    t0 = time.time()
    row = {"inst": tag(inst), **inst, "m": m, "W": W, "method": method, "seed": seed,
           "lb": {k: (None if v == float("inf") else round(v, 2)) for k, v in lb.items()}}
    if method == "cpl1":
        row.update(run_cpl1(w, n, W))
    elif method == "sat":
        res = ms.sat_minimize(F, n, timeout_s=budget, p_lo=0, p_hi=40)
        row.update({"ok": res["P"] is not None, "ands": res["P"], "proven": res["proven"],
                    "hist": res["hist"]})
        if res["circuit"] is not None:
            v = ms.verify(res["circuit"], F)
            row.update({"verify_ok": v["ok"], "peak_live": v["peak_live"]})
            _save(circ_dir, row, res["circuit"])
    elif method == "satdesc":
        lin = best_linear(F, n, "pool", W, {}, seed, budget_s=30)
        res = ms.sat_descend(F, n, lin.num_ands - 2, timeout_s=budget, step=3)
        row.update({"lin_ands": lin.num_ands, "ok": res["P"] is not None, "ands": res["P"],
                    "proven": res["proven"], "hist": res["hist"]})
        if res["circuit"] is not None:
            v = ms.verify(res["circuit"], F)
            row.update({"verify_ok": v["ok"], "peak_live": v["peak_live"],
                        "within_W": v["peak_live"] <= W})
            _save(circ_dir, row, res["circuit"])
    elif method == "poolbil":  # linear pool + exhaustive bilinear last product (t = 18)
        lin = best_linear(F, n, "pool", W, {}, seed, budget_s=budget, bilinear_t=18)
        v = ms.verify(lin, F)
        row.update({"ok": v["ok"], "ands": lin.num_ands, "verify_ok": v["ok"],
                    "peak_live": v["peak_live"], "within_W": v["peak_live"] <= W, "bilinear_t": 18})
        _save(circ_dir, row, lin)
    elif method in ("pool", "twopool"):
        kw = classes_for(inst, F, W)[method]
        if method == "twopool" and lb["twopool_naive"] == float("inf"):
            row["note"] = "A*B < R at the balanced split: generic tables not expressible"
        lin = best_linear(F, n, method, W, kw, seed, budget_s=min(120.0, budget / 5))
        row["lin_ands"] = lin.num_ands if lin else None
        row["lin_pool_gates"] = sum(lin.kinds.count(x) for x in "pab") if lin else None
        if lin is not None:
            v = ms.verify(lin, F)
            assert v["ok"]
            row["lin_peak_live"] = v["peak_live"]
            rest = budget - (time.time() - t0)
            res = ms.local_search(F, n, method, W, n_start=0, budget_s=max(10.0, rest), seed=seed,
                                  init=lin, hi_bits=kw.get("hi_bits", 0))
            best = res["best"]
            v = ms.verify(best, F)
            row.update({"ok": v["ok"], "ands": best.num_ands, "trace": res["trace"],
                        "verify_ok": v["ok"], "peak_live": v["peak_live"],
                        "within_W": v["peak_live"] <= W})
            _save(circ_dir, row, best)
        else:
            row.update({"ok": False})
    else:  # "chained": SA from random (calibration of the plain annealer)
        ref = lb["chained_ref"]
        res = ms.local_search(F, n, "chained", W, n_start=int(2 * ref), budget_s=budget, seed=seed)
        row.update({"ok": res["best"] is not None, "ands": res["best_n"], "trace": res["trace"]})
        if res["best"] is not None:
            v = ms.verify(res["best"], F)
            row.update({"verify_ok": v["ok"], "peak_live": v["peak_live"],
                        "within_W": v["peak_live"] <= W})
            _save(circ_dir, row, res["best"])
    row["seconds"] = round(time.time() - t0, 1)
    return row


def _save(circ_dir, row, circ) -> None:
    if circ_dir:
        p = Path(circ_dir) / f"{row['inst']}_{row['method']}_s{row['seed']}.json"
        p.write_text(json.dumps(circ.to_json()))


def report(paths: list) -> str:
    """Markdown per-instance table from JSONL result files (best row per instance x method)."""

    rows = {}
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            if "error" in r or not r.get("ok"):
                if "error" in r:
                    print("error row:", r["error"], file=sys.stderr)
                continue
            key = (r["inst"], r["method"])
            if key not in rows or r["ands"] < rows[key]["ands"]:
                rows[key] = r
    insts = sorted({k[0] for k in rows}, key=lambda t: (t.split("_")[0], "rand" in t, t))
    hdr = ("| instance | n | m | W | (a) cpl1 | (b) two-pool lin / desc | (c) pool lin / desc "
           "| (c) pool+bil | (c) SAT | chained LB naive / ref (heur.) | two-pool LB | (c)/naive | (c)/ref (heur.) | (c)/(b) "
           "| peak live (c) | s |")
    out = [hdr, "|" + "---|" * (hdr.count("|") - 1)]
    for t in insts:
        get = lambda m: rows.get((t, m))  # noqa: E731
        any_r = next(v for k, v in rows.items() if k[0] == t)
        a, b, c = get("cpl1"), get("twopool"), get("pool")
        sat = get("sat") or get("satdesc")
        lb = any_r["lb"]
        cb = get("poolbil")
        cands = [x["ands"] for x in (c, cb, sat) if x]
        cbest = min(cands) if cands else None
        csrc = next((x for x in (c, cb, sat) if x and x["ands"] == cbest), None)

        def f(x, key="ands"):
            return "—" if x is None or x.get(key) is None else str(x[key])

        bl = f"{f(b, 'lin_ands')} / {f(b)}" if b else "—"
        cl = f"{f(c, 'lin_ands')} / {f(c)}" if c else "—"
        sl = "—"
        if sat:
            sl = f"{sat['ands']}{' (opt)' if sat.get('proven') else ''}"
        tp = lb.get("twopool_naive")
        r1 = f"{cbest / lb['chained_naive']:.2f}" if cbest else "—"
        r2 = f"{cbest / lb['chained_ref']:.2f}" if cbest else "—"
        r3 = f"{cbest / b['ands']:.2f}" if (cbest and b) else "—"
        secs = sum(x["seconds"] for x in (a, b, c, cb, sat) if x)
        out.append(f"| {t} | {any_r['n']} | {any_r['m']} | {any_r['W']} | {f(a)} | {bl} | {cl} | {f(cb)} | {sl} "
                   f"| {lb['chained_naive']:.1f} / {lb['chained_ref']} | "
                   f"{'n/a' if tp is None else f'{tp:.1f}'} | {r1} | {r2} | {r3} "
                   f"| {f(csrc, 'peak_live') if csrc else '—'} | {secs:.0f} |")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    ap.add_argument("table", nargs="?")
    ap.add_argument("--report", nargs="+", help="print the markdown table of these JSONL files")
    ap.add_argument("--suite", default="main")
    ap.add_argument("--methods", nargs="+", default=["cpl1", "twopool", "pool", "chained"])
    ap.add_argument("--budget", type=float, default=900)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--only", nargs="*", help="instance tags to run (default: all)")
    ap.add_argument("--out")
    ap.add_argument("--circuits")
    args = ap.parse_args(argv)
    if args.report:
        print(report(args.report))
        return 0
    if args.circuits:
        os.makedirs(args.circuits, exist_ok=True)
    insts = [i for i in suite(args.suite) if not args.only or tag(i) in args.only]
    jobs = []
    for inst in insts:
        for meth in args.methods:
            seeds = [0] if meth in ("cpl1", "sat") else range(args.seeds)
            for s in seeds:
                jobs.append((inst, meth, s, args.budget, args.table, args.circuits))
    print(f"{len(jobs)} jobs", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex, open(args.out, "a") as fh:
        futs = [ex.submit(task, j) for j in jobs]
        for f in as_completed(futs):
            try:
                row = f.result()
            except Exception as exc:  # noqa: BLE001  record, keep going
                row = {"inst": "?", "method": "?", "error": repr(exc), "seconds": 0}
            fh.write(json.dumps(row, default=str) + "\n")
            fh.flush()
            print(row["inst"], row["method"], row.get("seed"), row.get("ands"),
                  row.get("peak_live"), row["seconds"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
