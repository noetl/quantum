#!/usr/bin/env python3
"""Generate the original dfthcsos ANGLE_k family; write it only if the official verifier passes.

    python tasks/dfthcsos/generate.py --loader unary --words codex --brot 10 --batch-size auto --ancillas auto  # unary; the linear default needs no flag
    python tasks/dfthcsos/generate.py --loader unary --words codex --brot 10 --c-truncate 30 \\
        --batch-size auto --ancillas auto                                      # 1.4131x
    python tasks/dfthcsos/generate.py --loader unary --words baseline12 --brot 12 --batch-size 8
    python tasks/dfthcsos/generate.py --loader unary --words baseline12 --brot 12 --batch-size 9
    python tasks/dfthcsos/generate.py --loader unary --words nearest --brot 13 --batch-size 8
    python tasks/dfthcsos/generate.py --loader unary --words codex --brot 11 --batch-size auto --ancillas auto
    python tasks/dfthcsos/generate.py --loader unary --words-npz ~/scratch/vqcc-runs/dfthcsos/words/b11.npz \\
        --brot 11 --batch-size auto --ancillas auto
    python tasks/dfthcsos/generate.py --loader unary --factorization ~/scratch/dfth6/e3/m16_b8.npz \\
        --brot 8 --batch-size auto --ancillas auto       # any (R, B, C); words or U to quantize
    python tasks/dfthcsos/generate.py --kickmix installed --shots-per-address 4   # dev run

``--factorization PATH`` takes an arbitrary-shape factorization npz (``W``/``H2_I`` or research
``w``/``Woff``, ``tree_edges``, and ``words``/``angle_words`` or ``U`` to quantize with
``vqcc.dfthcsos_words.build_table``).  The selection width and address count follow the shape,
the heuristic is the official ``SpinFreeData_V1`` at that shape (``vqcc/dfthcsos_plan.heuristic``)
and ``--planner exact`` (its default) prices every feasible ``J`` (small ``J`` / many files
included) with the exact loader model; with ``--address-order optimize`` (its default) each ``J``
is priced in both the given and its verifier-legal optimized row order (one-body rows; groups
and atoms with ``W``/``H2_I``; ``vqcc/dfthcsos_assign.py``) before ``J`` is chosen, and the
optimized order is kept when the exact model says it is cheaper.  ``--exact-top N`` with the
exact planner opts into a cheaper *screened* search (only the ``N`` best of a floor estimate are
exact-priced).  The ``--words`` paths keep their old defaults
(calibrated planner, given row order), so their output is unchanged.

``--loader linear`` (the default since cpl8; ``--loader unary`` keeps the old loader, whose output
is byte-identical to before) builds the ANGLE_k circuits with the
linear shared-pool AND loader (``vqcc/dfthcsos_linloader.py``) on the final words (after the gauge
and the address order); ``--batch-size auto`` then measures every ``J`` in ``LINEAR_AUTO_J`` and
address order and keeps the lowest ``T*Q``.  Seeds are fixed (``--linloader-seed + 1000*k``).

``--words codex`` tables (incl. ``--c-truncate``) then get a global per-group orthogonal column
gauge of ``W``/``H2_I`` (``--gauge global``, the default; ``vqcc/dfthcsos_gauge.py``): it lowers
Lambda_h2 without changing the words or circuits, and is kept only if the official metrics,
recomputed on the float32 arrays, show a lower lambda_eff with error_1/error_2 unchanged.

Same fail-closed behaviour as ``tasks/dqi/generate.py`` (shared helpers in
``vqcc/generate_common.py``).  The family (``angle_k_*.kmb`` + ``submission.npz``) is built into a
temporary directory and checked with the OFFICIAL ``<data>/verifiers/dfthcsos/verify.py`` once
per salt at the default 64 shots per address.  Nothing is written to ``--out`` unless every run
prints status PASS and its ``submission_sha256`` equals the one computed here from the files.
A run that is not ``official_full`` (reduced shots, installed kickmix, fixture data, unpinned
verifier/kickmix, no empty salt) is written to a ``*.dev`` directory name only.

``official_full`` needs: default shots, ``--kickmix official`` with the kickmix this process
imported being exactly ``<data>/kickmix/kickmix.so`` at the pinned sha256, the verifier script and
``scoreinfra`` modules at the pinned sha256, no ``verifier_launch.json``, the empty salt among the
salts, and no fixture marker.  Official mode drops the caller's PYTHONPATH.

Data provenance: the angle words come from ``vqcc/dfthcsos_baseline_words.py`` (``baseline12`` =
the organisers' baseline words, ``nearest`` = rounding of the baseline factorization's exact
vectors) read from ``--data-dir`` at run time; the circuits are original (``vqcc/dfthcsos_qrom.py``).
Generated ``.kmb``/``.npz`` go under ``submissions/`` (git-ignored); nothing from the data is
copied into the repository.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# --c-truncate runs an L-BFGS refit whose result depends (in the last bits, amplified over 600
# iterations) on the number of BLAS threads.  Pin them to 1 before numpy is imported so the table
# is deterministic on the same machine and BLAS build whatever the caller's OMP_NUM_THREADS.  The
# caller's values are restored afterwards, but that only affects child processes (the verifier):
# numpy has already read the variables, so this process keeps its single-threaded BLAS.  Argparse
# runs with allow_abbrev=False, so the exact-spelling check of sys.argv cannot be bypassed.
_BLAS_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")
_SAVED_BLAS: dict[str, str | None] = {}
BLAS_PINNED = False
if any(a == "--c-truncate" or a.startswith("--c-truncate=") for a in sys.argv[1:]) \
        and "numpy" not in sys.modules:
    for _v in _BLAS_VARS:
        _SAVED_BLAS[_v] = os.environ.get(_v)
        os.environ[_v] = "1"
    BLAS_PINNED = True


def _restore_blas_threads() -> None:
    for var, old in _SAVED_BLAS.items():
        if old is None:
            os.environ.pop(var, None)
        else:
            os.environ[var] = old
    _SAVED_BLAS.clear()


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vqcc.generate_common import (  # noqa: E402
    _data_dir, _sha256_file, builder_kickmix_reason, launch_env, probe_kickmix, publish_dir_pair, run_verifier)
from vqcc.official_verifier import FIXTURE_MARKER, OFFICIAL_SCRIPTS  # noqa: E402

REFERENCE_SCORE = 3355599588.3155375
QUBIT_CAP = 128
DEFAULT_SHOTS = 64
GAUGE_STARTS = 20  # --gauge-starts default (see vqcc/dfthcsos_gauge.py)
DEFAULT_SALTS = ",noetl-s1,noetl-s2"  # the empty salt is the verifier's default seeding
PROFILES = ("fast", "balanced", "thorough")
OFFICIAL_KICKMIX_SHA256 = "c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e"
#: sha256 of the competition files of the dfthcsos verifier (relative to ``<data>/verifiers``).
OFFICIAL_VERIFIER_FILES = {
    "dfthcsos/verify.py": "0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d",
    "dfthcsos/__init__.py": "81915e324cc0cade67f52a54b7a51991fd96abaea94d1f8a4d423dae20e57348",
    "dfthcsos/scoreinfra/__init__.py":
        "be90e0d503d5c20dcac0102af638b9a4ccad0341daa5baa5d49216a259e4516f",
    "dfthcsos/scoreinfra/circuits.py":
        "fc027b52fdcebe14404f403a089122485d097ed65d03e6d989623d620b1ab68c",
    "dfthcsos/scoreinfra/costs_prepare.py":
        "7f1e190c42fc5325f3e6689fbbef51f95b0cb12f1c828cda92b6c088e72206da",
    "dfthcsos/scoreinfra/dfthc_math.py":
        "ae82898d47a7a86b96378fb906e0f8a9f46003065cf19c7c09952a123b5b5af8",
    "dfthcsos/scoreinfra/reference.py":
        "a2d5a63191d655729e29f0fde1e85fe4630bf896a91a63bb894d8d7daf71ed39",
}
_SLIM_DROP = ("angle_words",)  # huge, and the circuits are hashed anyway
LOADERS = ("unary", "linear")
LINEAR_AUTO_J = (4, 5)  # --loader linear --batch-size auto: J candidates (measured T*Q decides)
LINLOADER_TRIES = 16
LINLOADER_AUTO_JOBS = 12  # --linloader-jobs default cap (results do not depend on it)


# Runs inside the verifier's own environment (pinned kickmix, official package): the words the
# written circuits load, via the official recover_words_from_circuits.  The verify.py CLI summary
# does not print them.  One shot per address suffices here: the full-shot, per-salt runs of the
# verifier itself already reject shot-dependent words.
_RECOVER_CODE = """
import json, sys
from pathlib import Path
script, cand = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
sys.path.insert(0, str(script.parents[1]))
from dfthcsos import verify as V
inputs = V.load_inputs(cand / V.SUBMISSION_FILE)
fam = V.load_circuits(cand)
words, _layout, _tof = V.recover_words_from_circuits(
    fam, num_vectors=inputs.num_vectors, num_angles=inputs.num_orbitals - 1,
    shots_per_address=1, seed=0)
print(json.dumps({"angle_words": words.tolist()}))
"""


def _loaded_words(script: Path, root: Path, candidate: Path, payload: dict, official_kx: bool,
                  timeout: int | None):
    """The words the written circuits load: the verifier payload's ``angle_words`` if it has
    them, else recovered by the official ``recover_words_from_circuits`` in the verifier's env.
    Returns ``(words or None, error or None)``."""

    if payload.get("angle_words") is not None:
        return payload["angle_words"], None
    cwd, env = launch_env(root, script, official_kx)
    try:
        proc = subprocess.run([sys.executable, "-c", _RECOVER_CODE, str(script), str(candidate)],
                              cwd=str(cwd), env=env, capture_output=True, text=True,
                              timeout=timeout)
        try:
            return json.loads(proc.stdout)["angle_words"], None
        except (ValueError, KeyError, TypeError) as exc:
            tail = (proc.stderr or "").strip()[-300:]
            return None, (f"could not recover the loaded words ({type(exc).__name__}: {exc}; "
                          f"exit {proc.returncode}" + (f"; stderr: {tail}" if tail else "") + ")")
    except subprocess.TimeoutExpired:
        return None, f"word recovery exceeded {timeout}s"
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return None, f"could not recover the loaded words ({type(exc).__name__}: {exc})"


def _words_mismatch(got, words) -> str | None:
    """None if the words the verifier recovered from the circuits equal ``words`` (the intended
    final words), else a short reason.  Fails closed: a missing or oddly shaped payload counts.

    The official verifier scores whatever clean words the family loads and never compares them
    with anything, so a loader bug that loads wrong-but-plausible words would pass silently."""
    import numpy as np

    if got is None:
        return "the verifier payload has no angle_words"
    try:
        got = np.asarray(got, dtype=np.int64)
    except (TypeError, ValueError):
        return "the verifier's angle_words are not an integer array"
    want = np.asarray(words, dtype=np.int64)
    if got.shape != want.shape:
        return f"the verifier recovered words of shape {got.shape}, intended {want.shape}"
    bad = np.argwhere(got != want)
    if bad.size:
        return (f"the circuits load different words than intended at {len(bad)} entries "
                f"(first: row {int(bad[0][0])}, angle {int(bad[0][1])})")
    return None


def _slim(payload: dict) -> dict:
    return {k: v for k, v in payload.items() if k not in _SLIM_DROP}


def _save_table_clash(save_table: Path, outs: list[Path]) -> Path | None:
    """The output path ``save_table`` would clobber, or None.

    For each candidate output directory: the directory itself or anything under it, its report
    (``<out>.report.json``), and the paths ``publish_dir_pair`` uses: ``<out>.part`` and
    ``<out>.old`` (and anything under them) and ``<out>.report.json.part``. Compared as
    resolved paths.
    """
    st = save_table.resolve()
    for out in outs:
        od = out.expanduser().resolve()
        part = od.with_name(od.name + ".part")
        old = od.with_name(od.name + ".old")
        report = od.with_name(od.name + ".report.json")
        for d in (od, part, old):
            if st == d or d in st.parents:
                return d
        for f in (report, report.with_name(report.name + ".part")):
            if st == f:
                return f
    return None


def _save_table_refusal(save_table: Path, outs: list[Path]) -> bool:
    clash = _save_table_clash(save_table, outs)
    if clash is None:
        return False
    print(f"dfthcsos: refused. --save-table {save_table} collides with the output {clash} "
          "(the output directory, a file under it, or its report). Nothing was written.")
    return True


GAUGE_ERROR_TOL_HA = 1e-6  # error_1/error_2 may move by float32 rounding only
GAUGE_LAMBDA_MARGIN_HA = 0.02  # the optimizer keeps Lambda >= 49.02
#: The gauge must leave E_gap unchanged up to float32 rounding of W/H2_I: relative 1e-5 (about
#: 4e-5 Ha at E_gap 4.06; the round-4 headline moved 4.055117010 -> 4.055116862, 3.6e-8 relative).
GAUGE_E_GAP_REL_TOL = 1e-5


def _gauge_decision(base: dict, new: dict, limits: dict) -> tuple[bool, str]:
    """Accept the gauged arrays only if lambda_eff drops and the gauge invariants hold.

    The gauge is exact in real arithmetic, so error_1/error_2 must stay within
    ``GAUGE_ERROR_TOL_HA`` and E_gap within ``GAUGE_E_GAP_REL_TOL`` (relative) of the pre-gauge
    values, besides staying feasible; anything else means the arrays changed more than a gauge
    should and the original table is kept."""

    try:
        b_eff, n_eff = float(base["lambda_eff"]), float(new["lambda_eff"])
        checks = [
            (n_eff < b_eff, f"lambda_eff {n_eff:.6f} not below {b_eff:.6f}"),
        ]
        for key in ("error_1", "error_2"):
            nv, bv = float(new[key]), float(base[key])
            checks.append((abs(nv - bv) <= GAUGE_ERROR_TOL_HA,
                           f"{key} moved {nv - bv:+.3e} Ha (> {GAUGE_ERROR_TOL_HA:g})"))
            checks.append((nv <= limits["frobenius"], f"{key} {nv:.6f} over the limit"))
        checks.append((float(new["Lambda"]) > limits["lambda"],
                       f"Lambda {float(new['Lambda']):.6f} <= {limits['lambda']}"))
        n_gap, b_gap = float(new["E_gap"]), float(base["E_gap"])
        checks.append((n_gap > limits["e_gap"], f"E_gap {n_gap:.6f} <= {limits['e_gap']}"))
        checks.append((abs(n_gap - b_gap) <= GAUGE_E_GAP_REL_TOL * abs(b_gap),
                       f"E_gap moved {n_gap - b_gap:+.3e} Ha from {b_gap:.9f} (relative > "
                       f"{GAUGE_E_GAP_REL_TOL:g}; a gauge must leave it unchanged)"))
    except (KeyError, TypeError, ValueError) as exc:
        return False, f"metrics incomplete ({exc!r})"
    for ok, why in checks:
        if not ok:
            return False, why
    return True, "accepted"


def _apply_gauge(weights: dict, words, tree_edges, brot: int, verifier_root: Path, *,
                 starts: int, seed: int = 0, evaluate=None, polish=None) -> tuple[dict, dict]:
    """Gauge ``W``/``H2_I`` (float32 via ``round_submitted_weights``); keep the table unless
    ``_gauge_decision`` accepts the official metrics of the rounded arrays.  Returns the weights
    to submit and the report entry; never raises (a failure keeps the table)."""

    import numpy as np

    from vqcc.formulas import E_GAP_FLOOR_HA, FROBENIUS_TOLERANCE_HA, LAMBDA_FLOOR_HA

    entry: dict = {"mode": "global", "starts": int(starts), "seed": int(seed), "accepted": False}
    try:
        import time

        from vqcc import dfthcsos_gauge as gauge
        from vqcc import dfthcsos_words as dw

        evaluate = evaluate or dw.evaluate
        polish = polish or gauge.global_gauge_polish
        t0 = time.perf_counter()

        def metrics(w32, h32):
            params = dict(weights, W=w32, H2_I=h32)
            return evaluate(params, words, tree_edges, brot, verifier_root=verifier_root)

        w_in = np.asarray(weights["W"], dtype=np.float32)
        h_in = np.asarray(weights["H2_I"], dtype=np.float32)
        native = np.asarray(h_in, dtype=np.float64) - np.sum(np.asarray(w_in, np.float64), axis=1)
        before = gauge.lambda_h2(w_in, native)
        base = metrics(w_in, h_in)
        lambda_h1 = float(base["Lambda"]) - before
        fit = polish(w_in, native, starts=int(starts), seed=int(seed),
                     min_lambda_h2=LAMBDA_FLOOR_HA + GAUGE_LAMBDA_MARGIN_HA - lambda_h1)
        w32, h32, native32 = dw.round_submitted_weights(fit.weights, fit.offsets)
        entry.update(seconds=round(time.perf_counter() - t0, 1), lambda_h2_before=before,
                     lambda_h2_optimizer=float(fit.lambda_h2), lambda_h2_after=gauge.lambda_h2(w32, native32),
                     optimizer_improved=bool(fit.improved),
                     metrics_before={k: base.get(k) for k in
                                     ("lambda_eff", "Lambda", "error_1", "error_2", "E_gap")})
        if not fit.improved:
            entry["reason"] = f"optimizer: {fit.reason}"
            return weights, entry
        new = metrics(w32, h32)
        entry["metrics_after"] = {k: new.get(k) for k in
                                  ("lambda_eff", "Lambda", "error_1", "error_2", "E_gap")}
        ok, why = _gauge_decision(base, new, {"frobenius": FROBENIUS_TOLERANCE_HA,
                                              "lambda": LAMBDA_FLOOR_HA,
                                              "e_gap": E_GAP_FLOOR_HA})
        entry.update(accepted=ok, reason=why)
        return (dict(weights, W=w32, H2_I=h32) if ok else weights), entry
    except Exception as exc:  # noqa: BLE001 - an optional polish never blocks the table
        entry["reason"] = f"skipped: {type(exc).__name__}: {exc}"
        return weights, entry


def _permute_weights(weights: dict, ao) -> dict:
    """Submission arrays with the groups / atoms of an address order (``U`` too, if present)."""

    import numpy as np

    out = dict(weights)
    gp = [int(g) for g in ao.group_perm]
    for key in ("W", "U"):
        if key in weights and np.ndim(weights[key]) == 3:
            a = np.asarray(weights[key])
            out[key] = np.stack([a[g][np.asarray(ao.within[i])] for i, g in enumerate(gp)])
    out["H2_I"] = np.asarray(weights["H2_I"])[gp]
    return out


def _linear_build(args, auto_j: bool, words, weights: dict, shape_rbc, address_order: str,
                  root: Path, fixture: bool, sel_bits: int):
    """``--loader linear``: construct the family on the FINAL words for every candidate
    ``(J, address order)``, keep the lowest measured ``T*Q`` (ties: smaller J, given order).

    Returns an exit code on refusal, else ``(words, weights, circuits, heur, predicted,
    order_entry, pool, loaders, linear_entry)``.  ``words``/``weights`` are permuted if the
    optimized address order wins; the circuits are built on exactly those words."""

    import time

    import numpy as np

    from vqcc import dfthcsos_linloader as ll
    from vqcc import dfthcsos_plan as plan_model

    try:
        heur = plan_model.heuristic(root, *shape_rbc, args.brot)
    except OSError:
        if not fixture and tuple(shape_rbc) != (65, 60, 60):
            print("dfthcsos: refused. the official costs_prepare.py is needed under --data-dir "
                  f"for shape {tuple(shape_rbc)}. Nothing was written.")
            return 2
        heur = plan_model.legacy_heuristic(args.brot)
    except ValueError as exc:
        print(f"dfthcsos: refused. {exc}. Nothing was written.")
        return 2
    js = list(LINEAR_AUTO_J) if auto_j else [int(args.batch_size)]
    js = [j for j in js if ll.pool_width(sel_bits, j, args.brot, QUBIT_CAP) >= 1]
    if not js:
        print(f"dfthcsos: refused. selection {sel_bits} + J*brot leaves no pool under the "
              f"{QUBIT_CAP}-qubit cap. Nothing was written.")
        return 2
    orders = ["given"] + (["ordered"] if address_order == "optimize" else [])
    cands: list[dict] = []
    best = None
    for j in js:
        for order in orders:
            ao, w = None, words
            if order == "ordered":
                from vqcc import dfthcsos_assign as assign  # noqa: E402

                ao = assign.order_addresses(words, int(shape_rbc[0]), int(shape_rbc[1]), j)
                w = assign.apply_address_order(words, weights["W"], weights["H2_I"], ao)[0]
                if np.array_equal(w, words):
                    cands.append({"J": j, "order": order, "skipped": "same rows as given"})
                    continue
            t0 = time.perf_counter()
            try:
                plan = ll.plan_family(w, j, args.brot, tries=args.linloader_tries,
                                      seed=args.linloader_seed, jobs=args.linloader_jobs,
                                      cap=QUBIT_CAP, bilinear_d=args.linloader_bilinear_d)
            except (ValueError, AssertionError, RuntimeError) as exc:
                print(f"dfthcsos: refused. the linear construction failed: {exc}. "
                      "Nothing was written.")
                return 2
            pr = ll.price(plan, heur)
            pr.update(order=order, seconds=round(time.perf_counter() - t0, 1),
                      toffoli_per_file=[f["toffoli"] for f in plan.files])
            cands.append(pr)
            print(f"dfthcsos: linear loader J={j} order={order}: one pass "
                  f"{pr['toffoli_one_pass']:,.0f} Toffolis, T={pr['T']:,.0f} Q={pr['Q']} "
                  f"T*Q={pr['product']:,.0f} ({pr['seconds']} s)", flush=True)
            key = (pr["product"], j, order != "given")
            if best is None or key < best[0]:
                best = (key, plan, ao, order, pr)
    _, plan, ao, order, chosen = best
    order_entry: dict = {"mode": address_order, "decided_by": "linear-measured", "kept": order,
                         "candidates": [{k: c.get(k) for k in ("J", "order", "product", "skipped")}
                                        for c in cands]}
    if order == "ordered":
        from vqcc import dfthcsos_assign as assign  # noqa: E402

        words = assign.apply_address_order(words, weights["W"], weights["H2_I"], ao)[0]
        weights = _permute_weights(weights, ao)
        order_entry["group_perm"] = [int(g) for g in ao.group_perm]
    args.batch_size = plan.batch_size
    print(f"dfthcsos: linear loader picked J={plan.batch_size}, order {order}, pool "
          f"{plan.pool} (T*Q {chosen['product']:,.0f})", flush=True)
    try:
        circuits = ll.family_circuits(plan)
    except (ValueError, AssertionError, RuntimeError) as exc:
        print(f"dfthcsos: refused. the linear circuits failed: {exc}. Nothing was written.")
        return 2
    priced = sorted((c for c in cands if "product" in c), key=lambda c: c["product"])
    linear_entry = {"tries": int(args.linloader_tries), "seed": int(args.linloader_seed),
                    "bilinear_d": int(args.linloader_bilinear_d),
                    "file_seed": f"seed + {ll.FILE_SEED_STRIDE}*k",
                    "j_candidates": js, "orders": orders, "pool": plan.pool,
                    "chosen": chosen, "candidates": cands}
    return (words, weights, circuits, heur, priced, order_entry, plan.pool, plan.report(),
            linear_entry)


def main(argv: list[str] | None = None) -> int:
    try:
        return _main(argv)
    finally:
        _restore_blas_threads()


def _main(argv: list[str] | None = None) -> int:
    from vqcc.dfthcsos_mcsearch import MAX_BILINEAR_D  # lazy: pulls numpy/numba; the cap for --help

    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "submissions" / "dfthcsos"),
                    help="output directory (a non-official run gets a .dev suffix)")
    ap.add_argument("--data-dir", help="competition data (default: $VQCC_DATA_DIR or ./data)")
    ap.add_argument("--salts", default=DEFAULT_SALTS,
                    help="comma-separated verifier salts; an empty item is the default seeding")
    ap.add_argument("--brot", type=int, default=12, help="bits per angle word")
    ap.add_argument("--batch-size", default="8", dest="batch_size",
                    help="J, words per circuit (K = ceil(75/J) circuits), or 'auto': minimise "
                         "the predicted T_total*Q_total (vqcc/dfthcsos_plan.py)")
    ap.add_argument("--words", choices=("baseline12", "nearest", "codex"), default="baseline12")
    ap.add_argument("--profile", default=None,
                    help="quantizer profile of vqcc.dfthcsos_words.build_table (--words codex): "
                         "fast | balanced | thorough (default balanced; with --c-truncate it is "
                         "the profile of the final table, default thorough)")
    ap.add_argument("--c-truncate", type=int, default=None, dest="c_truncate", metavar="C",
                    help="--words codex only: decode the balanced table, SVD-truncate the weights "
                         "per group to C columns, refit only w (vectors fixed), re-quantize with "
                         "build_table(factorization=...) (vqcc.dfthcsos_fit.c_truncate_table)")
    ap.add_argument("--c-refit-iters", type=int, default=600, dest="c_refit_iters",
                    help="L-BFGS iterations of the w-only refit (default 600)")
    ap.add_argument("--save-table", dest="save_table", metavar="PATH",
                    help="after every salt passes, also save the final table in the --words-npz "
                         "layout; PATH must be under submissions/ or outside the repository")
    ap.add_argument("--words-npz", dest="words_npz", metavar="PATH",
                    help="prebuilt table npz (words (76+R*B, 75), tree_edges, W (R,B,C), H2_I "
                         "(R,C), brot; any shape) from outside the repo; replaces --words, its "
                         "brot must equal --brot")
    ap.add_argument("--factorization", dest="factorization", metavar="PATH",
                    help="arbitrary-shape factorization npz from outside the repo (W/H2_I or "
                         "w/Woff, tree_edges, words/angle_words or U to quantize; "
                         "vqcc.dfthcsos_baseline_words.load_factorization_npz); replaces --words")
    ap.add_argument("--planner", choices=("auto", "calibrated", "exact"), default="auto",
                    help="auto (J, anc) planner: calibrated dense model + exact re-rank of the "
                         "top --exact-top, or exact (every feasible J priced by the counting "
                         "model, each in its best legal address order under --address-order "
                         "optimize; vqcc.dfthcsos_plan.table_exact; --exact-top N makes it a "
                         "screened search). auto: exact for --factorization, calibrated otherwise")
    ap.add_argument("--address-order", choices=("auto", "given", "optimize"), default="auto",
                    dest="address_order",
                    help="row order: given, or optimize (verifier-legal permutation of one-body "
                         "rows, groups and atoms, kept only if the exact loader model is cheaper; "
                         "with the exact planner it is priced for every J before J is chosen; "
                         "vqcc.dfthcsos_assign). auto: optimize for --factorization, else given")
    ap.add_argument("--ancillas", "--max-anc", default=None, dest="max_anc",
                    help="ancilla budget of every loader (default: what the 128-qubit cap "
                         "allows), or 'auto': the model's best budget for the chosen J")
    ap.add_argument("--exact-top", type=int, default=None, dest="exact_top",
                    help="calibrated planner: re-price the best N (J, ancilla) candidates with "
                         "the exact loader counting model on the real table (default 4). exact "
                         "planner: default prices every J exactly; N > 0 switches to a screened "
                         "search that exact-prices only the N best of a floor estimate")
    ap.add_argument("--shots-per-address", type=int, default=DEFAULT_SHOTS,
                    dest="shots_per_address", help="verifier shots (non-default = dev run)")
    ap.add_argument("--kickmix", choices=("official", "installed"), default="official",
                    help="official: <data>/kickmix/kickmix.so (Linux x86-64 CPython 3.13, what "
                         "Kaggle scores with); installed: this interpreter's (dev run)")
    ap.add_argument("--timeout", type=int, default=3600, help="seconds per verifier run")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing --out")
    ap.add_argument("--gauge", choices=("auto", "global", "off"), default="auto",
                    help="global per-group orthogonal column gauge of W/H2_I (kept only if "
                         "lambda_eff drops; words/circuits unchanged). auto: global for --words "
                         "codex tables, off otherwise; global applies it to any table/shape")
    ap.add_argument("--gauge-starts", type=int, default=GAUGE_STARTS, dest="gauge_starts",
                    help=f"optimizer starts per group for --gauge global (default {GAUGE_STARTS})")
    ap.add_argument("--loader", choices=LOADERS, default="linear",
                    help="ANGLE_k loader: linear (default: linear shared-pool AND loader, "
                         "vqcc/dfthcsos_linloader.py: the pool "
                         "takes every free qubit; --batch-size auto picks J in "
                         f"{LINEAR_AUTO_J} and the address order by the measured T*Q) or unary "
                         "(opt-out, vqcc/dfthcsos_qrom.py)")
    ap.add_argument("--linloader-tries", type=int, default=None, dest="linloader_tries",
                    help="--loader linear: constructions per file, best kept (default "
                         "16)")
    ap.add_argument("--linloader-seed", type=int, default=None, dest="linloader_seed",
                    help="--loader linear: base seed; file k uses seed + 1000*k (default 0)")
    ap.add_argument("--linloader-jobs", type=int, default=None, dest="linloader_jobs",
                    help="--loader linear: worker processes for the constructions (the result "
                         "does not depend on it; default min(cpu count, 12))")
    ap.add_argument("--linloader-bilinear-d", type=int, default=None, dest="linloader_bilinear_d",
                    help=f"--loader linear: bilinear last-product search depth d, "
                         f"0..{MAX_BILINEAR_D} (each search call takes <= 2^(d+2) Gray steps; "
                         "it runs when the remaining deficit is in [1, d] and may run several "
                         "times per output; default 0 = off)")
    args = ap.parse_args(argv)
    try:
        auto_j = str(args.batch_size).strip().lower() == "auto"
        args.batch_size = None if auto_j else int(args.batch_size)
        auto_anc = args.max_anc is not None and str(args.max_anc).strip().lower() == "auto"
        args.max_anc = None if args.max_anc is None or auto_anc else int(args.max_anc)
    except ValueError:
        print("dfthcsos: refused. --batch-size / --ancillas take an integer or 'auto'. "
              "Nothing was written.")
        return 2
    linear = args.loader == "linear"
    if linear:
        if args.max_anc is not None:
            print("dfthcsos: refused. --loader linear sizes its pool from the qubit cap; pass "
                  "--ancillas auto or nothing. Nothing was written.")
            return 2
        if args.linloader_tries is None:
            args.linloader_tries = LINLOADER_TRIES
        if args.linloader_seed is None:
            args.linloader_seed = 0
        if args.linloader_jobs is None:  # the result does not depend on the job count
            args.linloader_jobs = max(1, min(os.cpu_count() or 1, LINLOADER_AUTO_JOBS))
        if args.linloader_bilinear_d is None:
            args.linloader_bilinear_d = 0
        if args.linloader_tries < 1 or args.linloader_jobs < 1:
            print("dfthcsos: refused. --linloader-tries and --linloader-jobs must be >= 1. "
                  "Nothing was written.")
            return 2
        if args.linloader_bilinear_d < 0:
            print("dfthcsos: refused. --linloader-bilinear-d must be >= 0. Nothing was written.")
            return 2
        if args.linloader_bilinear_d > MAX_BILINEAR_D:
            print(f"dfthcsos: refused. --linloader-bilinear-d must be <= {MAX_BILINEAR_D} "
                  "(each search call costs up to 2^(d+2) steps). Nothing was written.")
            return 2
    elif (args.linloader_tries is not None or args.linloader_seed is not None
          or args.linloader_jobs is not None or args.linloader_bilinear_d is not None):
        print("dfthcsos: refused. --linloader-tries/-seed/-jobs/-bilinear-d need --loader linear. "
              "Nothing was written.")
        return 2
    if args.profile is None:
        args.profile = ("thorough" if args.c_truncate is not None or args.factorization is not None
                        else "balanced")
    if args.factorization is not None and (args.words_npz is not None or args.words == "codex"
                                           or args.c_truncate is not None):
        print("dfthcsos: refused. --factorization replaces --words codex / --words-npz / "
              "--c-truncate; pass only one. Nothing was written.")
        return 2
    fac_path = args.factorization is not None
    planner = args.planner if args.planner != "auto" else ("exact" if fac_path else "calibrated")
    address_order = (args.address_order if args.address_order != "auto"
                     else ("optimize" if fac_path else "given"))
    if args.exact_top is None and planner != "exact":
        args.exact_top = 4
    if planner == "exact" and args.exact_top is not None and args.exact_top > 0:
        planner = "screened"
    if args.c_truncate is not None:
        if args.words != "codex" or args.words_npz is not None:
            print("dfthcsos: refused. --c-truncate needs --words codex (and no --words-npz). "
                  "Nothing was written.")
            return 2
        if args.c_truncate < 1 or args.c_refit_iters < 0:
            print("dfthcsos: refused. --c-truncate must be >= 1 and --c-refit-iters >= 0. "
                  "Nothing was written.")
            return 2
    save_table = None
    if args.save_table is not None:
        save_table = Path(args.save_table).expanduser().resolve()
        try:
            inside = save_table.relative_to(ROOT.resolve())
        except ValueError:
            inside = None
        if inside is not None and inside.parts[:1] != ("submissions",):
            print(f"dfthcsos: refused. --save-table {save_table} is inside the repository but not "
                  "under submissions/. Nothing was written.")
            return 2
        if save_table.exists() and not args.overwrite:
            print(f"dfthcsos: refused. {save_table} exists (use --overwrite). Nothing was written.")
            return 2
        given_out = Path(args.out)
        candidates = [given_out]
        if not given_out.name.endswith(".dev"):
            candidates.append(given_out.with_name(given_out.name + ".dev"))
        if _save_table_refusal(save_table, candidates):
            return 2
    if args.gauge_starts < 1:
        print("dfthcsos: refused. --gauge-starts must be >= 1. Nothing was written.")
        return 2
    if args.profile not in PROFILES:
        print(f"dfthcsos: refused. unknown --profile {args.profile!r}; choose one of "
              f"{', '.join(PROFILES)}. Nothing was written.")
        return 2
    if args.words_npz is not None and args.words == "codex":
        print("dfthcsos: refused. --words-npz replaces --words codex; pass only one. "
              "Nothing was written.")
        return 2

    root = _data_dir(args.data_dir, ROOT)
    script = root / OFFICIAL_SCRIPTS["dfthcsos"]
    if not script.is_file():
        print(f"dfthcsos: blocked. {script} is absent. Fetch the competition data with "
              "scripts/fetch_data.sh or pass --data-dir. Nothing was written.")
        return 2
    baseline = root / "sample_submission" / "dfthcsos" / "submission.npz"
    if not baseline.is_file():
        print(f"dfthcsos: blocked. {baseline} is absent (the baseline factorization). "
              "Nothing was written.")
        return 2
    if (args.batch_size is not None and args.batch_size < 1) or args.brot < 1 or (
            args.max_anc is not None and args.max_anc < 1):
        print("dfthcsos: refused. --batch-size, --ancillas and --brot must be positive. Nothing was written.")
        return 2

    fixture = (root / FIXTURE_MARKER).is_file()
    official_kx = args.kickmix == "official"
    kickmix_file = None
    if official_kx:
        so = root / "kickmix" / "kickmix.so"
        if not so.is_file() and not (fixture and any((root / "kickmix").glob("kickmix*"))):
            print(f"dfthcsos: refused. {so} is absent. The official kickmix.so is a Linux "
                  "x86-64 CPython 3.13 build; run on the AMD box / MS-A2 or pass --kickmix "
                  "installed for a dev run. Nothing was written.")
            return 2
        cwd, env = launch_env(root, script, True)
        kickmix_file, err = probe_kickmix(cwd, env, root)
        if err:
            print(f"dfthcsos: refused. {err}. Nothing was written.")
            return 2
    else:
        _, env = launch_env(root, script, False)
        kickmix_file, _ = probe_kickmix(root, env, root)

    out = Path(args.out)
    salts = args.salts.split(",")
    kickmix_sha = _sha256_file(root / "kickmix" / "kickmix.so")
    reasons: list[str] = []
    if args.shots_per_address != DEFAULT_SHOTS:
        reasons.append("reduced run (--shots-per-address)")
    if fixture:
        reasons.append("fixture data dir")
    if not official_kx:
        reasons.append("--kickmix installed")
    for rel, expect in OFFICIAL_VERIFIER_FILES.items():
        got = _sha256_file(root / "verifiers" / rel)
        if got != expect:
            reasons.append(f"verifier file {rel} sha256 {got} != pinned {expect}")
    if kickmix_sha != OFFICIAL_KICKMIX_SHA256:
        reasons.append(f"kickmix.so sha256 mismatch: {kickmix_sha} != {OFFICIAL_KICKMIX_SHA256}")
    if official_kx:
        so = root / "kickmix" / "kickmix.so"
        try:
            exact = kickmix_file is not None and os.path.realpath(kickmix_file) == os.path.realpath(so)
        except OSError:
            exact = False
        if not exact:
            reasons.append(f"imported kickmix {kickmix_file} is not exactly the pinned {so}")
        why = builder_kickmix_reason(so, OFFICIAL_KICKMIX_SHA256)
        if why:
            reasons.append(why)
        if (root / "verifier_launch.json").is_file():
            reasons.append("unpinned verifier_launch.json override present")
    dropped_pythonpath = bool(official_kx and os.environ.get("PYTHONPATH"))
    if "" not in salts:
        reasons.append("salt list lacks the empty (default) salt")
    official_full = not reasons
    if not official_full and not out.name.endswith(".dev"):
        out = out.with_name(out.name + ".dev")
    if out.exists() and not args.overwrite:
        print(f"dfthcsos: refused. {out} exists (use --overwrite). Nothing was written.")
        return 2
    if save_table is not None and _save_table_refusal(save_table, [out]):
        return 2

    import numpy as np  # noqa: E402

    from vqcc import dfthcsos_baseline_words as provider  # noqa: E402
    from vqcc import dfthcsos_plan as plan_model  # noqa: E402
    from vqcc import dfthcsos_qrom as qrom  # noqa: E402
    from vqcc import dfthcsos_submission as sub  # noqa: E402

    try:
        table = provider.get_table(root, args.brot, args.words, args.profile, args.words_npz,
                                  args.c_truncate, args.c_refit_iters,
                                  factorization=args.factorization)
    except (ValueError, NotImplementedError, OSError, KeyError) as exc:
        print(f"dfthcsos: refused. {exc}. Nothing was written.")
        return 2
    _restore_blas_threads()
    words, tree_edges, weights = table["words"], table["tree_edges"], table["weights"]
    words = np.asarray(words, dtype=np.int64)
    gauge_mode = args.gauge
    if gauge_mode == "auto":
        gauge_mode = "global" if table["info"].get("method") == "codex" else "off"
    if gauge_mode == "off":
        gauge_entry = {"mode": "off", "accepted": False}
        if args.gauge == "auto":
            gauge_entry["reason"] = "--gauge auto gauges only --words codex tables"
    else:
        print(f"dfthcsos: global column gauge ({args.gauge_starts} starts per group) ...",
              flush=True)
        weights, gauge_entry = _apply_gauge(weights, words, tree_edges, args.brot,
                                            root / "verifiers", starts=args.gauge_starts)
        print(f"dfthcsos: gauge Lambda_h2 {gauge_entry.get('lambda_h2_before')} -> "
              f"{gauge_entry.get('lambda_h2_after')}: "
              f"{'accepted' if gauge_entry['accepted'] else 'kept the table'} "
              f"({gauge_entry.get('reason')})", flush=True)
    submitted_fp = {
        "factorization_sha256": provider.factorization_info(
            weights["W"], weights["H2_I"])["factorization_sha256"],
        "weights_sha256": provider.table_fingerprint(
            words, tree_edges, weights["W"], weights["H2_I"])["weights_sha256"]}
    sel_bits = qrom.selection_bits(words.shape[0])
    shape_rbc = tuple(table["info"]["shape_RBC"])
    predicted = None
    heur = None
    ao_cache: dict = {}  # exact planner: J -> optimized address order it priced
    linear_entry = None
    if linear:
        res = _linear_build(args, auto_j, words, weights, shape_rbc, address_order, root,
                            fixture, sel_bits)
        if isinstance(res, int):
            return res
        (words, weights, circuits, heur, predicted, order_entry, max_anc, plans,
         linear_entry) = res
        if order_entry.get("kept") == "ordered":
            submitted_fp = {
                "factorization_sha256": provider.factorization_info(
                    weights["W"], weights["H2_I"])["factorization_sha256"],
                "weights_sha256": provider.table_fingerprint(
                    words, tree_edges, weights["W"], weights["H2_I"])["weights_sha256"]}
    else:
        if auto_j or auto_anc:
            try:
                try:
                    heur = plan_model.heuristic(root, *shape_rbc, args.brot)
                except OSError:
                    if not fixture and shape_rbc != (65, 60, 60):  # legacy constants: baseline shape / fixtures
                        raise ValueError("the official costs_prepare.py is needed under --data-dir "
                                         f"for shape {shape_rbc}")
                    heur = plan_model.legacy_heuristic(args.brot)
                if planner in ("exact", "screened"):
                    reorder = None
                    if address_order == "optimize":
                        from vqcc import dfthcsos_assign as assign  # noqa: E402

                        r_, b_ = int(shape_rbc[0]), int(shape_rbc[1])

                        def reorder(jj):
                            ao_cache[jj] = assign.order_addresses(words, r_, b_, jj)
                            return assign.apply_address_order(words, weights["W"], weights["H2_I"],
                                                              ao_cache[jj])[0]
                    j_auto, anc_auto, predicted = plan_model.choose_exact(
                        args.brot, words, heur=heur, j=None if auto_j else args.batch_size,
                        anc=None if auto_anc else args.max_anc, exact_top=args.exact_top,
                        reorder=reorder)
                else:
                    j_auto, anc_auto, predicted = plan_model.choose(
                        args.brot, words.shape[0], j=None if auto_j else args.batch_size,
                        anc=None if auto_anc else args.max_anc, heur=heur, words=words,
                        exact_top=args.exact_top)
            except ValueError as exc:
                print(f"dfthcsos: refused. {exc}. Nothing was written.")
                return 2
            print(f"dfthcsos: auto (J, ancillas) for shape (R,B,C)={shape_rbc}: official heuristic "
                  f"T={heur['T']:,} Q={heur['persistent']}+J*brot+max({heur['temporary']}, anc), "
                  "loader from the counting model; predicted (lambda_eff factor omitted):\n" + plan_model.format_table(predicted), flush=True)
            if auto_j:
                args.batch_size = j_auto
            if auto_anc:
                args.max_anc = anc_auto
            print(f"dfthcsos: auto picked J={args.batch_size}, ancilla budget {args.max_anc}",
                  flush=True)
        persistent = args.batch_size * args.brot
        budget = QUBIT_CAP - sel_bits - persistent
        max_anc = budget if args.max_anc is None else min(args.max_anc, budget)
        if max_anc < 1:
            print(f"dfthcsos: refused. selection {sel_bits} + J*brot {persistent} leaves no room "
                  f"under the {QUBIT_CAP}-qubit cap. Nothing was written.")
            return 2
        order_entry: dict = {"mode": address_order}
        planned = (predicted[0] if predicted and predicted[0].get("exact")
                   and "given_product" in predicted[0] else None)
        if address_order == "optimize" and planned is not None:
            # the exact planner already priced this J in both orders (before choosing J)
            ao = ao_cache[args.batch_size]
            keep = planned["order"] == "ordered"
            order_entry.update(decided_by="planner", given_product=planned["given_product"],
                               ordered_product=planned["ordered_product"],
                               kept="ordered" if keep else "given")
            if keep:
                words = assign.apply_address_order(words, weights["W"], weights["H2_I"], ao)[0]
                weights = _permute_weights(weights, ao)
                order_entry["group_perm"] = [int(g) for g in ao.group_perm]
                submitted_fp = {
                    "factorization_sha256": provider.factorization_info(
                        weights["W"], weights["H2_I"])["factorization_sha256"],
                    "weights_sha256": provider.table_fingerprint(
                        words, tree_edges, weights["W"], weights["H2_I"])["weights_sha256"]}
            print(f"dfthcsos: address order {order_entry['kept']} (planner, T*Q "
                  f"{planned['given_product']} given, {planned['ordered_product']} ordered)",
                  flush=True)
        elif address_order == "optimize":
            from vqcc import dfthcsos_assign as assign  # noqa: E402

            r_, b_ = int(shape_rbc[0]), int(shape_rbc[1])
            ao = assign.order_addresses(words, r_, b_, args.batch_size)
            words2, _, _ = assign.apply_address_order(words, weights["W"], weights["H2_I"], ao)
            try:
                base_m = qrom.model_family(words, args.batch_size, args.brot, max_anc=max_anc)
                alt_m = qrom.model_family(words2, args.batch_size, args.brot, max_anc=max_anc)
            except ValueError as exc:
                print(f"dfthcsos: refused. {exc}. Nothing was written.")
                return 2
            keep = alt_m["toffoli_one_pass"] < base_m["toffoli_one_pass"] - 1e-9
            order_entry.update(given_toffoli_one_pass=base_m["toffoli_one_pass"],
                               ordered_toffoli_one_pass=alt_m["toffoli_one_pass"],
                               kept="ordered" if keep else "given")
            if keep:
                words = words2
                weights = _permute_weights(weights, ao)
                order_entry["group_perm"] = [int(g) for g in ao.group_perm]
                submitted_fp = {
                    "factorization_sha256": provider.factorization_info(
                        weights["W"], weights["H2_I"])["factorization_sha256"],
                    "weights_sha256": provider.table_fingerprint(
                        words, tree_edges, weights["W"], weights["H2_I"])["weights_sha256"]}
            print(f"dfthcsos: address order {order_entry['kept']} (one pass "
                  f"{base_m['toffoli_one_pass']:,.1f} given, {alt_m['toffoli_one_pass']:,.1f} "
                  "ordered)", flush=True)
        try:
            circuits, plans = qrom.family_from_words(words, args.batch_size, args.brot,
                                                     max_anc=max_anc, return_plans=True)
        except ValueError as exc:
            print(f"dfthcsos: refused. {exc}. Nothing was written.")
            return 2
    qubits = max(int(c.num_qubits) for c in circuits)
    if qubits > QUBIT_CAP:
        print(f"dfthcsos: refused. a circuit has {qubits} qubits > {QUBIT_CAP}. "
              "Nothing was written.")
        return 2

    extra: list[str] = []
    if args.shots_per_address != DEFAULT_SHOTS:
        extra += ["--shots-per-address", str(args.shots_per_address)]

    runs = []
    with tempfile.TemporaryDirectory(prefix="dfthcsos-") as tmp:
        candidate = Path(tmp) / "run"
        sub.write_submission(candidate, circuits, weights, tree_edges)
        local_sha = sub.submission_sha256(candidate)
        loaded = None
        loaded_note = None
        for salt in salts:
            print(f"dfthcsos: verifying with salt {salt!r} ...", flush=True)
            run = run_verifier(script, root, candidate, salt, extra, args.timeout, official_kx)
            runs.append(run)
            if not run["ok"]:
                print(f"dfthcsos: FAIL ({run['reason']}). Nothing was written.")
                return 1
            payload = run["json"]
            if payload.get("submission_sha256") != local_sha:
                print("dfthcsos: FAIL (the verifier's submission_sha256 differs from the files "
                      f"written here: {payload.get('submission_sha256')} != {local_sha}). "
                      "Nothing was written.")
                return 1
            if loaded is None:  # words do not depend on the salt: recover once
                loaded, why = _loaded_words(script, root, candidate, payload, official_kx,
                                            args.timeout)
                if why is None:
                    why = _words_mismatch(loaded, words)
                    if why is not None:
                        loaded = None
                    else:
                        src = ("verifier payload" if payload.get("angle_words") is not None
                               else "official recovery, 1 shot per address")
                        loaded_note = (f"dfthcsos:   loaded words == final words "
                                       f"({words.shape[0]}x{words.shape[1]}, {src})")
            else:
                why = None
            if why is not None:
                print(f"dfthcsos: FAIL ({why}). Nothing was written.")
                return 1
            if loaded_note is not None:
                print(loaded_note, flush=True)
                loaded_note = None
            print(f"dfthcsos:   PASS score={payload.get('score')} "
                  f"lambda_eff={payload.get('lambda_eff')} T={payload.get('toffoli_count')} "
                  f"Q={payload.get('num_qubits')}", flush=True)
        hashes = sub.file_hashes(candidate)
        staged = Path(tmp) / "staged"
        shutil.copytree(candidate, staged)
        # Re-hash after the copy: what is written is exactly what was verified.
        if sub.submission_sha256(staged) != local_sha or sub.file_hashes(staged) != hashes:
            print("dfthcsos: FAIL (staged copy differs from the verified files). "
                  "Nothing was written.")
            return 1

        scores = [float(r["json"]["score"]) for r in runs]
        worst = max(scores)
        first = runs[0]["json"]
        report = {
            "task": "dfthcsos",
            "official_full": official_full,
            "reduced_run": args.shots_per_address != DEFAULT_SHOTS,
            "fixture_verifier": fixture,
            "kickmix_source": args.kickmix,
            "kickmix_file": kickmix_file,
            "inherited_pythonpath_dropped": dropped_pythonpath,
            "python_version": sys.version.split()[0],
            "not_official_reasons": reasons,
            "kickmix_so_sha256": kickmix_sha,
            "official_kickmix_sha256": OFFICIAL_KICKMIX_SHA256,
            "verifier_files_sha256": {rel: _sha256_file(root / "verifiers" / rel)
                                      for rel in OFFICIAL_VERIFIER_FILES},
            "official_verifier_files_sha256": OFFICIAL_VERIFIER_FILES,
            "verifier_args": extra,
            "salts": [r["salt"] for r in runs],
            "words_table": table["info"],
            "shape_RBC": list(shape_rbc),
            # factorization_sha256 and words_table.weights_sha256 hash the INPUT table (before
            # the gauge); the submitted_* hashes are of the W/H2_I actually in submission.npz.
            "factorization_sha256": table["info"].get("factorization_sha256"),
            "submitted_factorization_sha256": submitted_fp["factorization_sha256"],
            "submitted_weights_sha256": submitted_fp["weights_sha256"],
            "hash_scope": {
                "factorization_sha256": "input table W/H2_I (float32), before the gauge",
                "words_table.weights_sha256": "input table W/H2_I (float32) + tree_edges "
                                              "(int64), before the gauge",
                "submitted_factorization_sha256": "submitted W/H2_I (float32), after the gauge "
                                                  "if accepted",
                "submitted_weights_sha256": "submitted W/H2_I (float32) + tree_edges (int64), "
                                            "after the gauge if accepted"},
            "c_truncate": table["info"].get("c_truncate"),
            "c_refit_iters": args.c_refit_iters if args.c_truncate is not None else None,
            "blas_threads_pinned_for_table": BLAS_PINNED,
            "table_metrics": table["info"].get("metrics"),
            "gauge": gauge_entry,
            "plan": {"heuristic": heur, "J": args.batch_size, "max_anc": max_anc,
                     "auto_j": auto_j, "auto_anc": auto_anc,
                     "planner": "linear-measured" if linear else planner},
            "address_order": order_entry,
            "auto_prediction": predicted[:8] if predicted else None,
            "params": {"brot": args.brot, "batch_size": args.batch_size,
                       "words": ("factorization" if fac_path else
                                 "words-npz" if args.words_npz is not None else args.words),
                       "max_anc": max_anc, "selection_bits": sel_bits,
                       "circuits": len(circuits), "loader": args.loader},
            "loaders": (plans if linear else
                        [{"kept_levels": list(p.kept), "model_toffoli": p.toffoli,
                          "ancilla": p.ancilla,
                          "diff_levels": None if p.diff is None else list(p.diff)}
                         for p in plans]),
            "linear_loader": linear_entry,
            "submission_sha256": local_sha,
            "file_sha256": hashes,
            "scores": scores,
            "score": worst,
            "reference_score": REFERENCE_SCORE,
            "ratio_vs_reference": REFERENCE_SCORE / worst if worst > 0 else None,
            "lambda_eff": first.get("lambda_eff"),
            "metrics": first.get("metrics"),
            "resources": first.get("resources"),
            "score_note": ("official full-range run" if official_full else
                           "not official: reduced and/or non-official kickmix, fixture or "
                           "unpinned files; the score is NOT comparable to the official one"),
            "runs": [_slim(r["json"]) for r in runs],
        }
        # Only now, after every verification passed, touch the filesystem.
        report_path = out.with_name(out.name + ".report.json")
        publish_dir_pair(out, staged, report_path, report)
        # After the shared publisher, so this stays a one-line conflict if the helper changes.
        if save_table is not None:
            save_table.parent.mkdir(parents=True, exist_ok=True)
            tmp_table = save_table.with_name(save_table.name + ".part.npz")
            np.savez(tmp_table, words=words, tree_edges=table["tree_edges"],
                     W=weights["W"], H2_I=weights["H2_I"], brot=np.int64(args.brot))
            os.replace(tmp_table, save_table)
            report["saved_table"] = str(save_table)
            report_tmp = report_path.with_name(report_path.name + ".part")
            report_tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            os.replace(report_tmp, report_path)
    print(f"dfthcsos: wrote {out} and {report_path} (official_full={official_full}); "
          f"score {worst:.1f}, {report['ratio_vs_reference']:.4f}x vs reference")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
