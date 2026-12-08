"""Refit a dfthcsos table's weights and offsets for ``lambda_eff`` (two-body words unchanged).

    python scripts/dfthcsos_lambda_refit.py --factorization TABLE.npz --data-dir DATA \\
        --out REFIT.npz [--err2-target MHA] [--egap-floor HA] [--stages mu:eps:it,...]
        [--threads 6] [--one-body 6,4] [--jitter 0] [--seed 0]

TABLE.npz is a saved table (``words, tree_edges, W, H2_I, brot``; the layout of
``generate.py --factorization``).  ``W``/``H2_I`` are optimised by
:mod:`vqcc.dfthcsos_refit` (fixed iteration budgets), rounded to float32, the 76 one-body
rows are re-encoded with the repository quantizer, and the metrics of the official
``evaluate_words`` are printed (before any ``generate.py --gauge``).  The table is written
only if they meet ``--err2-target`` (mHa) for error_2, ``--egap-floor`` (Ha) and, for error_1,
the smaller of ``--err2-target`` and ``ERROR1_FEASIBLE_LIMIT``.  The defaults are the guards of
``build_table``'s ``feasible`` flag, read from :mod:`vqcc.dfthcsos_words`.  The frozen headline
table G94 was made with ``--err2-target 19.94``, not with the default.  BLAS is pinned to
``--threads``; the same input, arguments, library versions and CPU give the same bytes.  A
``.json`` report with the sha256 of the input and output files is written beside the output.
Outputs must be outside the repository (derived from competition data).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
OFFICIAL_ERROR_MHA, OFFICIAL_EGAP_FLOOR = 20.0, 3.914898
DEFAULT_STAGES = ("3e5:1e-3:300,1e6:3e-4:300,1e7:1e-4:400,5e7:3e-5:400,5e7:1e-5:400,"
                  "1e8:3e-6:400,1e8:1e-6:600,1e8:1e-6:1000,1e8:3e-7:1000,1e8:1e-7:1000")


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    ap.add_argument("--factorization", required=True, help="input table .npz")
    ap.add_argument("--out", required=True, help="output table .npz (outside the repository)")
    ap.add_argument("--data-dir", default=os.environ.get("VQCC_DATA_DIR") or os.environ.get("DATA"))
    ap.add_argument("--err2-target", type=float, help="mHa (default: the repository guard)")
    ap.add_argument("--egap-floor", type=float, help="Ha (default: the repository guard)")
    ap.add_argument("--stages", default=DEFAULT_STAGES, help="mu:eps:iterations,...")
    ap.add_argument("--threads", type=int, default=6, help="BLAS threads (pinned)")
    ap.add_argument("--one-body", default="6,4", help="passes,radius of the one-body quantizer")
    ap.add_argument("--jitter", type=float, default=0.0, help="seeded start perturbation")
    ap.add_argument("--seed", type=int, default=0, help="used only with --jitter")
    return ap


def parse_args(argv=None) -> argparse.Namespace:
    ap = parser()
    args = ap.parse_args(argv)
    if not args.data_dir:
        ap.error("pass --data-dir or set VQCC_DATA_DIR")
    if args.err2_target is not None and not 0.0 < args.err2_target <= OFFICIAL_ERROR_MHA:
        ap.error(f"--err2-target must be in (0, {OFFICIAL_ERROR_MHA}] mHa")
    if args.egap_floor is not None and not args.egap_floor > OFFICIAL_EGAP_FLOOR:
        ap.error(f"--egap-floor must be above the official floor {OFFICIAL_EGAP_FLOOR} Ha")
    if args.threads < 1:
        ap.error("--threads must be at least 1")
    try:
        args.one_body = tuple(int(v) for v in str(args.one_body).split(","))
        if len(args.one_body) != 2 or min(args.one_body) < 1:
            raise ValueError
    except ValueError:
        ap.error("--one-body must be passes,radius (positive integers)")
    args.out = Path(args.out).expanduser().resolve()
    if args.out.suffix != ".npz":
        ap.error("--out must end in .npz")
    if REPO in args.out.parents:
        ap.error(f"{args.out} is inside the repository; write derived tables elsewhere")
    if args.out == Path(args.factorization).expanduser().resolve():
        ap.error("--out must differ from --factorization")
    return args


def pin_threads(threads: int) -> None:
    """Set the BLAS thread count; it must happen before NumPy is first imported."""

    wanted = {name: str(threads) for name in THREAD_VARIABLES}
    if "numpy" in sys.modules and any(os.environ.get(k) != v for k, v in wanted.items()):
        print("warning: NumPy was already imported; the BLAS thread pin may not apply",
              file=sys.stderr)
    os.environ.update(wanted)


def resolve_targets(args: argparse.Namespace) -> None:
    """Fill unset targets from the repository guards.

    Call after :func:`pin_threads`: importing the guards imports NumPy.
    """

    from vqcc import dfthcsos_words as words_mod

    if args.err2_target is None:  # Ha -> mHa, without the binary tail of the product
        args.err2_target = round(1e3 * words_mod.ERROR2_FEASIBLE_LIMIT, 9)
    if args.egap_floor is None:
        args.egap_floor = words_mod.E_GAP_FEASIBLE_FLOOR


def file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_table(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as z:
        table = {k: np.array(z[k]) for k in z.files}
    key = "words" if "words" in table else "angle_words"
    missing = [k for k in (key, "tree_edges", "W", "H2_I", "brot") if k not in table]
    if missing:
        raise SystemExit(f"{path} lacks {', '.join(missing)}")
    words, w = table[key], table["W"]
    if (words.ndim != 2 or w.ndim != 3
            or words.shape[0] != words.shape[1] + 1 + w.shape[0] * w.shape[1]):
        raise SystemExit(f"{path}: words {words.shape} do not match W {w.shape}")
    return table, key


def main(argv=None) -> int:
    args = parse_args(argv)
    pin_threads(args.threads)
    resolve_targets(args)

    import numpy as np
    import scipy

    from vqcc import dfthcsos_refit as refit_mod
    from vqcc import dfthcsos_words as words_mod

    stages = refit_mod.parse_stages(args.stages)
    source = Path(args.factorization).expanduser().resolve()
    input_sha = file_sha256(source)
    table, key = load_table(source)
    brot = int(table["brot"])
    words, tree = table[key], np.asarray(table["tree_edges"], dtype=np.int64)
    w0 = np.asarray(table["W"], dtype=np.float64)
    offsets0 = np.asarray(table["H2_I"], dtype=np.float64) - w0.sum(axis=1)
    n = words.shape[1] + 1

    _, base, inputs, _, _ = words_mod._build_inputs(args.data_dir)  # noqa: SLF001
    ref = inputs.ref
    vectors = words_mod.words_to_vectors(words[n:], tree, brot).reshape(*w0.shape[:2], n)
    problem = refit_mod.build_problem(vectors, ref["tei"], inputs.S, ref["h1_thc"], inputs.beta_1,
                                      ref["electrons"], ref["ecore"], inputs.energy_upper)

    def official(tab) -> dict:
        params = {"U": vectors.astype(np.float32), "W": tab["W"], "H2_I": tab["H2_I"],
                  "H1_I": base["H1_I"], "Hsym_lower": base["Hsym_lower"]}
        return words_mod.evaluate(params, tab[key], tree, brot,
                                  verifier_root=Path(args.data_dir) / "verifiers")

    def show(label, m) -> None:
        print(f"{label}: lambda_eff {m['lambda_eff']:.7f} Lambda {m['Lambda']:.5f} "
              f"E_gap {m['E_gap']:.7f} error_1 {1e3 * m['error_1']:.4f} "
              f"error_2 {1e3 * m['error_2']:.4f} mHa", flush=True)

    print(f"input sha256 {input_sha}", flush=True)
    before = official(table)
    show("input (official math)", before)
    w, offsets, history = refit_mod.refit(
        problem, w0, offsets0, stages, err2_target=1e-3 * args.err2_target,
        egap_floor=args.egap_floor, jitter=args.jitter, seed=args.seed,
        log=lambda s: print(s, flush=True))

    passes, radius = args.one_body

    def one_body(stored_w, native):
        return words_mod._one_body_words(  # noqa: SLF001
            inputs, vectors, stored_w, native, tree, brot, passes, radius)

    result = refit_mod.reencode_table(table, w, offsets, one_body)
    after = official(result)
    show("output (official math, before gauge)", after)
    limit = 1e-3 * args.err2_target
    failed = [name for name, ok in (
        ("error_1", after["error_1"] <= min(limit, words_mod.ERROR1_FEASIBLE_LIMIT)),
        ("error_2", after["error_2"] <= limit),
        ("E_gap", after["E_gap"] >= args.egap_floor),
        ("Lambda", after["Lambda"] > words_mod.LAMBDA_FEASIBLE_FLOOR),
    ) if not ok]
    if failed:
        print(f"not written: {', '.join(failed)} outside the requested limits", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **result)
    output_sha = file_sha256(args.out)
    print(f"output sha256 {output_sha}", flush=True)
    report = {
        "input_sha256": input_sha, "output_sha256": output_sha,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "scipy": scipy.__version__},
        "input_metrics": before, "output_metrics": after, "stages": history,
    }
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(REPO))
    raise SystemExit(main())
