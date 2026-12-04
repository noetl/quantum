#!/usr/bin/env python3
"""Generate the original dfthcsos ANGLE_k family; write it only if the official verifier passes.

    python tasks/dfthcsos/generate.py --words codex --brot 10 --batch-size auto --ancillas auto  # recommended
    python tasks/dfthcsos/generate.py --words codex --brot 10 --c-truncate 30 \\
        --batch-size auto --ancillas auto                                      # 1.2932x
    python tasks/dfthcsos/generate.py --words baseline12 --brot 12 --batch-size 8
    python tasks/dfthcsos/generate.py --words baseline12 --brot 12 --batch-size 9
    python tasks/dfthcsos/generate.py --words nearest --brot 13 --batch-size 8
    python tasks/dfthcsos/generate.py --words codex --brot 11 --batch-size auto --ancillas auto
    python tasks/dfthcsos/generate.py --words-npz ~/scratch/vqcc-runs/dfthcsos/words/b11.npz \\
        --brot 11 --batch-size auto --ancillas auto
    python tasks/dfthcsos/generate.py --kickmix installed --shots-per-address 4   # dev run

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
import hashlib
import json
import os
import shutil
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
    _data_dir, _sha256_file, builder_kickmix_reason, launch_env, probe_kickmix, run_verifier)
from vqcc.official_verifier import FIXTURE_MARKER, OFFICIAL_SCRIPTS  # noqa: E402

REFERENCE_SCORE = 3355599588.3155375
QUBIT_CAP = 128
DEFAULT_SHOTS = 64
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


def _slim(payload: dict) -> dict:
    return {k: v for k, v in payload.items() if k not in _SLIM_DROP}


def _save_table_clash(save_table: Path, outs: list[Path]) -> Path | None:
    """The output path ``save_table`` would clobber, or None.

    For each candidate output directory: the directory itself or anything under it, its report
    (``<out>.report.json``), and the publish temporaries (``<out>.part`` and anything under it,
    ``<out>.report.json.part``). Compared as resolved paths.
    """
    st = save_table.resolve()
    for out in outs:
        od = out.expanduser().resolve()
        part = od.with_name(od.name + ".part")
        report = od.with_name(od.name + ".report.json")
        for d in (od, part):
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


def main(argv: list[str] | None = None) -> int:
    try:
        return _main(argv)
    finally:
        _restore_blas_threads()


def _main(argv: list[str] | None = None) -> int:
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
    ap.add_argument("--ancillas", "--max-anc", default=None, dest="max_anc",
                    help="ancilla budget of every loader (default: what the 128-qubit cap "
                         "allows), or 'auto': the model's best budget for the chosen J")
    ap.add_argument("--exact-top", type=int, default=4, dest="exact_top",
                    help="auto plan: re-price the best N calibrated (J, ancilla) candidates with "
                         "the exact loader counting model on the real table (default 4)")
    ap.add_argument("--shots-per-address", type=int, default=DEFAULT_SHOTS,
                    dest="shots_per_address", help="verifier shots (non-default = dev run)")
    ap.add_argument("--kickmix", choices=("official", "installed"), default="official",
                    help="official: <data>/kickmix/kickmix.so (Linux x86-64 CPython 3.13, what "
                         "Kaggle scores with); installed: this interpreter's (dev run)")
    ap.add_argument("--timeout", type=int, default=3600, help="seconds per verifier run")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing --out")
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
    if args.profile is None:
        args.profile = "thorough" if args.c_truncate is not None else "balanced"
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
                                  args.c_truncate, args.c_refit_iters)
    except (ValueError, NotImplementedError, OSError, KeyError) as exc:
        print(f"dfthcsos: refused. {exc}. Nothing was written.")
        return 2
    _restore_blas_threads()
    words, tree_edges, weights = table["words"], table["tree_edges"], table["weights"]
    words = np.asarray(words, dtype=np.int64)
    sel_bits = qrom.selection_bits(words.shape[0])
    shape_rbc = tuple(table["info"]["shape_RBC"])
    predicted = None
    heur = None
    if auto_j or auto_anc:
        try:
            try:
                heur = plan_model.heuristic(root, *shape_rbc, args.brot)
            except OSError:
                if not fixture and shape_rbc != (65, 60, 60):  # legacy constants: baseline shape / fixtures
                    raise ValueError("the official costs_prepare.py is needed under --data-dir "
                                     f"for shape {shape_rbc}")
                heur = plan_model.legacy_heuristic(args.brot)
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
            "factorization_sha256": table["info"].get("factorization_sha256"),
            "c_truncate": table["info"].get("c_truncate"),
            "c_refit_iters": args.c_refit_iters if args.c_truncate is not None else None,
            "blas_threads_pinned_for_table": BLAS_PINNED,
            "table_metrics": table["info"].get("metrics"),
            "plan": {"heuristic": heur, "J": args.batch_size, "max_anc": max_anc,
                     "auto_j": auto_j, "auto_anc": auto_anc},
            "auto_prediction": predicted[:8] if predicted else None,
            "params": {"brot": args.brot, "batch_size": args.batch_size,
                       "words": "words-npz" if args.words_npz is not None else args.words,
                       "max_anc": max_anc, "selection_bits": sel_bits,
                       "circuits": len(circuits)},
            "loaders": [{"kept_levels": list(p.kept), "model_toffoli": p.toffoli,
                         "ancilla": p.ancilla} for p in plans],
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
        out.parent.mkdir(parents=True, exist_ok=True)
        report_path = out.with_name(out.name + ".report.json")
        part_dir = out.with_name(out.name + ".part")
        if part_dir.exists():
            shutil.rmtree(part_dir)
        shutil.copytree(staged, part_dir)
        report_part = report_path.with_name(report_path.name + ".part")
        report_part.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if out.exists():
            shutil.rmtree(out)
        os.replace(part_dir, out)
        os.replace(report_part, report_path)
        # Kept outside the publish block above so it rebases cleanly over a shared publish helper.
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
