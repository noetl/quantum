#!/usr/bin/env python3
"""Generate the original dqi decoder circuit; write it only if the official verifier passes.

    python tasks/dqi/generate.py                          # full official runs, 3 salts
    python tasks/dqi/generate.py --kickmix installed --num-shots 2560   # reduced (dev) run

Same fail-closed behaviour as ``tasks/invsqrt/generate.py`` (the helpers are shared in
``vqcc/generate_common.py``).  The circuit is built into a temporary file and checked with the
OFFICIAL verifier (``<data>/verifiers/dqi/verify_submission_dqi.py``) once per salt at the
default 102,400 shots.  Nothing is written to ``--out`` unless every run prints status PASS.
A reduced run (``--num-shots``, a non-default ``--m/--n/--degree``) is marked
``"official_full": false`` and may only be written to a ``*.dev.kmb`` name.

``official_full`` is true only when ALL of these hold: default shots and instance, no fixture
marker, ``--kickmix official`` imported from under ``--data-dir``, the verifier script and
``kickmix.so`` match the pinned sha256 of the competition dataset files of 2026-10-22, the
imported kickmix is exactly that pinned ``kickmix.so`` (realpath), no
``<data>/verifier_launch.json`` override exists, the salt list includes the empty salt, and
``--batch-size`` is not given.  Official mode drops the caller's PYTHONPATH.

The report (per-salt verifier JSON, circuit sha256, score, ratio against the reference score)
and the circuit are written durably to ``.part`` files, then the circuit is renamed, then the
report (``vqcc.generate_common.publish_pair``: a crash between the renames leaves the new circuit
beside the old report, detectable by the recorded sha256).  The report's
``canonical_fingerprint`` is only computed with ``--fingerprint`` (the SSA-rewritten kmx text
of the full circuit has ~42M lines; the raw ``.kmb`` sha256 is always recorded).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vqcc.generate_common import (  # noqa: E402
    _data_dir, _sha256_file, builder_kickmix_reason, launch_env, probe_kickmix, publish_pair, run_verifier)
from vqcc.official_verifier import FIXTURE_MARKER, OFFICIAL_SCRIPTS  # noqa: E402

REFERENCE_SCORE = 24439466758900.453
OFFICIAL_VERIFIER_SHA256 = "f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65"
OFFICIAL_KICKMIX_SHA256 = "c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e"
DEFAULT_SALTS = ",noetl-s1,noetl-s2"  # the empty salt is the verifier's default seeding
DEFAULT_SHOTS = 102400


def bm_flags_given(args) -> list[str]:
    """The BM-only command-line options that were given (they select the BM decoder)."""

    return [flag for flag, on in (("--bm", args.bm != "auto"),
                                  ("--bm-depth", args.bm_depth is not None),
                                  ("--bm-dbits", args.bm_dbits is not None),
                                  ("--bm-exact", args.bm_exact)) if on]


def option_conflict(args) -> str | None:
    """A reason to refuse the decoder options before anything is built, or None.  BM flags with
    ``--decoder pmjb`` and the pmjb flags (``--pmjb-m``, ``--pmjb-rev``, ``--pmjb-qcap``) with a
    BM selection would otherwise be silently ignored."""

    bm = bm_flags_given(args)
    if bm and args.decoder in ("pmjb", "gu"):
        return (f"{', '.join(bm)} configure the BM decoder; they cannot be combined with "
                f"--decoder {args.decoder}")
    if args.bm == "bennett" and (args.bm_depth is not None or args.bm_dbits is not None
                                 or args.bm_exact):
        return "--bm-depth / --bm-dbits / --bm-exact configure the slot-free BM; not --bm bennett"
    pm = pmjb_flags_given(args)
    if pm and (bm or args.decoder in ("bm", "gu")):
        return (f"{', '.join(pm)} configure the pmjb decoder; they cannot be combined with "
                f"--decoder {args.decoder if args.decoder != 'auto' else 'bm'} or BM flags")
    return None


def pmjb_flags_given(args) -> list[str]:
    return [flag for flag, on in (("--pmjb-m", args.pmjb_m is not None),
                                  ("--pmjb-rev", getattr(args, "pmjb_rev", None) is not None),
                                  ("--pmjb-qcap", getattr(args, "pmjb_qcap", None) is not None))
            if on]


def params_from_args(args):
    """``DqiParams`` for the parsed options.  No decoder flag builds the default, the Gu-style
    decoder (gu7).  Any BM flag (``bm_flags_given``) builds the BM decoder (``decoder="bm"``),
    never pmjb with the flag ignored; any pmjb flag (``pmjb_flags_given``) with ``--decoder auto``
    builds pmjb, and so does ``--chien-skip`` other than 70 or ``--inverse`` other than auto.  Raises ``ValueError`` on a
    conflict or an unsupported value (e.g. ``--pmjb-m 0``)."""

    from vqcc.dqi_circuit import SLOTFREE_EXACT, DqiParams

    why = option_conflict(args)
    if why:
        raise ValueError(why)
    bm_kw = {"bm": args.bm} if args.bm != "auto" else {}
    try:
        if args.bm_depth is not None:
            bm_kw["bm_depth"] = None if args.bm_depth == "exact" else int(args.bm_depth)
        if args.bm_dbits is not None:
            bm_kw["bm_dbits"] = None if args.bm_dbits == "exact" else int(args.bm_dbits)
    except ValueError:
        raise ValueError("--bm-depth / --bm-dbits take an integer or 'exact'") from None
    if args.bm_exact:
        bm_kw = dict(SLOTFREE_EXACT)
    pm = pmjb_flags_given(args)
    if bm_flags_given(args):
        bm_kw["decoder"] = "bm"
    elif args.decoder != "auto":
        bm_kw["decoder"] = args.decoder
    elif pm and (args.m, args.n, args.degree) == (4095, 70, 12):
        bm_kw["decoder"] = "pmjb"              # pmjb flags with auto: pmjb, even at default values
    if args.pmjb_m is not None:
        bm_kw["pmjb_m"] = args.pmjb_m
    rev = getattr(args, "pmjb_rev", None)
    qcap = getattr(args, "pmjb_qcap", None)
    if rev is not None:
        bm_kw["pmjb_rev"] = rev
        if rev == 5 and qcap is None:
            bm_kw["pmjb_qcap"] = None          # --pmjb-rev 5 alone = round 5 (ROUND5)
    if qcap is not None:
        try:
            bm_kw["pmjb_qcap"] = None if qcap == "none" else int(qcap)
        except ValueError:
            raise ValueError("--pmjb-qcap takes an integer or 'none'") from None
    skip = getattr(args, "chien_skip", None)
    if skip is not None:
        bm_kw["chien_skip"] = skip
    params = DqiParams(m=args.m, n=args.n, degree=args.degree, inverse=args.inverse, **bm_kw)
    if params.decoder == "auto" and params.decoder_impl == "pmjb":
        # options that keep pmjb under auto: name it, so the presets compare equal (ROUND5 / ROUND6)
        params = dataclasses.replace(params, decoder="pmjb")
    if pm and params.decoder_impl != "pmjb":
        raise ValueError(f"{', '.join(pm)} given, but the decoder resolves to "
                         f"{params.decoder_impl!r} (pmjb is the full instance only)")
    return params



def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "submissions" / "dqi.kmb"))
    ap.add_argument("--data-dir", help="competition data (default: $VQCC_DATA_DIR or ./data)")
    ap.add_argument("--salts", default=DEFAULT_SALTS,
                    help="comma-separated verifier salts; an empty item is the default seeding")
    ap.add_argument("--num-shots", type=int, help="reduced run (marks the output dev)")
    ap.add_argument("--m", type=int, default=4095, help="instance size (non-default = dev run)")
    ap.add_argument("--n", type=int, default=70, help="instance size (non-default = dev run)")
    ap.add_argument("--degree", type=int, default=12, help="instance size (non-default = dev run)")
    ap.add_argument("--inverse", choices=("auto", "codex", "kickmix"), default="auto")
    ap.add_argument("--bm", choices=("auto", "bennett", "slotfree"), default="auto",
                    help="BM family (DqiParams.bm); any BM flag (--bm other than auto, "
                         "--bm-depth, --bm-dbits, --bm-exact) builds the BM decoder")
    ap.add_argument("--decoder", choices=("auto", "bm", "pmjb", "gu"), default="auto",
                    help="decoder family (DqiParams.decoder); auto = the default: gu (the "
                         "Gu-style decoder, vqcc/dqi_gu_circuit.py) without BM / pmjb flags, pmjb "
                         "with pmjb flags or --chien-skip other than 70, bm with BM flags; "
                         "pmjb = the circuit of Kaggle submissions 10-12 (36ea019f)")
    ap.add_argument("--pmjb-m", type=int, default=None,
                    help="pmjb block size (DqiParams.pmjb_m; n = 70: 2..7, 9, 11..13, 17..22)")
    ap.add_argument("--pmjb-rev", type=int, choices=(5, 6), default=None,
                    help="pmjb op-program revision (DqiParams.pmjb_rev; default 6; "
                         "--pmjb-rev 5 alone rebuilds round 5 = DqiParams(**ROUND5))")
    ap.add_argument("--pmjb-qcap", default=None,
                    help="pmjb water level (DqiParams.pmjb_qcap, rev 6; default 1048; 'none')")
    ap.add_argument("--chien-skip", type=int, default=None,
                    help="omit the Chien body at this many positions (DqiParams.chien_skip; "
                         "default 70 on the gu and pmjb rev-6 circuits, else 0; 0 = round 6, "
                         "DqiParams(**ROUND6))")
    ap.add_argument("--bm-depth", default=None,
                    help="slot-free push-stack depth (DqiParams.bm_depth; 'exact' = t - 1, the "
                         "depth that never overflows: 34 for n = 70)")
    ap.add_argument("--bm-dbits", default=None,
                    help="slot-free D-register width (DqiParams.bm_dbits; 'exact' = no wrap)")
    ap.add_argument("--bm-exact", action="store_true",
                    help="the exact slot-free decoder (DqiParams(**SLOTFREE_EXACT)): depth t - 1, "
                         "full windows, exact D width; overrides --bm/--bm-depth/--bm-dbits")
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--max-workers", type=int)
    ap.add_argument("--kickmix", choices=("official", "installed"), default="official",
                    help="official: verify with <data>/kickmix/kickmix.so (what Kaggle scores "
                         "with; Linux x86-64 CPython 3.13); installed: the interpreter's "
                         "kickmix (dev run, never official_full)")
    ap.add_argument("--fingerprint", action="store_true",
                    help="also record the canonical SSA fingerprint (slow for the full circuit)")
    ap.add_argument("--timeout", type=int, default=7200, help="seconds per verifier run")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    why = option_conflict(args)
    if why:
        print(f"dqi: refused. {why}. No circuit was written.")
        return 2

    root = _data_dir(args.data_dir, ROOT)
    script = root / OFFICIAL_SCRIPTS["dqi"]
    if not script.is_file():
        print(f"dqi: blocked. {script} is absent. Fetch the competition data with "
              "scripts/fetch_data.sh or pass --data-dir. No circuit was written.")
        return 2

    fixture = (root / FIXTURE_MARKER).is_file()
    official_kx = args.kickmix == "official"
    kickmix_file = None
    if official_kx:
        so = root / "kickmix" / "kickmix.so"
        if not so.is_file() and not (fixture and any((root / "kickmix").glob("kickmix*"))):
            print(f"dqi: refused. {so} is absent. The official kickmix.so is a Linux "
                  "x86-64 CPython 3.13 build; run on the AMD box or pass --kickmix installed "
                  "for a dev run. No circuit was written.")
            return 2
        cwd, env = launch_env(root, script, True)
        kickmix_file, err = probe_kickmix(cwd, env, root)
        if err:
            print(f"dqi: refused. {err}. The official kickmix.so is a Linux x86-64 "
                  "CPython 3.13 build; run on the AMD box or pass --kickmix installed for a "
                  "dev run. No circuit was written.")
            return 2
    else:
        _, env = launch_env(root, script, False)
        kickmix_file, _ = probe_kickmix(root, env, root)

    from vqcc.dqi_circuit import build_dqi_circuit, canonical_fingerprint

    try:
        params = params_from_args(args)
    except ValueError as e:
        print(f"dqi: refused. {e}. No circuit was written.")
        return 2
    reduced = args.num_shots is not None
    salts = args.salts.split(",")
    verifier_sha = _sha256_file(script)
    kickmix_sha = _sha256_file(root / "kickmix" / "kickmix.so")
    reasons: list[str] = []
    if reduced:
        reasons.append("reduced run (--num-shots)")
    if (args.m, args.n, args.degree) != (4095, 70, 12):
        reasons.append("non-default instance (--m/--n/--degree)")
    if fixture:
        reasons.append("fixture data dir")
    if not official_kx:
        reasons.append("--kickmix installed")
    if verifier_sha != OFFICIAL_VERIFIER_SHA256:
        reasons.append(f"verifier sha256 mismatch: {verifier_sha} != {OFFICIAL_VERIFIER_SHA256}")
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
    if args.batch_size is not None:
        reasons.append("--batch-size changes the seeded outcomes (non-default)")
    official_full = not reasons
    out = Path(args.out)
    if not official_full and not out.name.endswith(".dev.kmb"):
        out = out.with_name(out.stem + ".dev.kmb")
    extra: list[str] = []
    for flag, val in (("--m", None if args.m == 4095 else args.m),
                      ("--n", None if args.n == 70 else args.n),
                      ("--degree", None if args.degree == 12 else args.degree),
                      ("--num-shots", args.num_shots), ("--batch-size", args.batch_size),
                      ("--max-workers", args.max_workers)):
        if val is not None:
            extra += [flag, str(val)]

    circuit = build_dqi_circuit(params)
    runs = []
    with tempfile.TemporaryDirectory(prefix="dqi-") as tmp:
        candidate = Path(tmp) / "dqi.kmb"
        circuit.to_file(str(candidate), format="kmb")
        for salt in salts:
            print(f"dqi: verifying with salt {salt!r} ...", flush=True)
            run = run_verifier(script, root, candidate, salt, extra, args.timeout, official_kx)
            runs.append(run)
            if not run["ok"]:
                print(f"dqi: FAIL ({run['reason']}). No circuit was written.")
                return 1
            print(f"dqi:   PASS score={run['json'].get('score')}", flush=True)
        data = candidate.read_bytes()

    scores = [float(r["json"]["score"]) for r in runs]
    worst = max(scores)
    report = {
        "task": "dqi",
        "official_full": official_full,
        "reduced_run": reduced,
        "fixture_verifier": fixture,
        "kickmix_source": args.kickmix,
        "kickmix_file": kickmix_file,
        "inherited_pythonpath_dropped": dropped_pythonpath,
        "python_version": sys.version.split()[0],
        "not_official_reasons": reasons,
        "verifier_sha256": verifier_sha,
        "kickmix_so_sha256": kickmix_sha,
        "official_verifier_sha256": OFFICIAL_VERIFIER_SHA256,
        "official_kickmix_sha256": OFFICIAL_KICKMIX_SHA256,
        "verifier_args": extra,
        "salts": [r["salt"] for r in runs],
        "params": params.variant(),
        "sha256": hashlib.sha256(data).hexdigest(),
        "canonical_fingerprint": canonical_fingerprint(circuit) if args.fingerprint else None,
        "scores": scores,
        "score": worst,
        "reference_score": REFERENCE_SCORE,
        "improvement_vs_reference": REFERENCE_SCORE / worst if worst > 0 else None,
        "score_note": ("official full-range run" if official_full else
                       "not official: reduced and/or non-official kickmix or instance; the "
                       "score is NOT comparable to the official one"),
        "runs": [r["json"] for r in runs],
    }
    # Only now, after every verification passed, touch the filesystem (see the docstring).
    report_path = out.with_name(out.stem + ".report.json")
    publish_pair(out, data, report_path, report)
    print(f"dqi: wrote {out} and {report_path} (official_full={official_full}); "
          f"score {worst:.1f}, {report['improvement_vs_reference']:.2f}x vs reference")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
