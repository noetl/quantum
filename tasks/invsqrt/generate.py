#!/usr/bin/env python3
"""Generate the invsqrt circuit and write it only if the official verifier passes.

    python tasks/invsqrt/generate.py                       # full official runs, 3 salts
    python tasks/invsqrt/generate.py --kickmix installed --shots-per-x 1 --batch-size 4   # reduced (dev) run

The circuit is built into a temporary file and checked with the OFFICIAL verifier
(``<data>/verifiers/invsqrt/verify_submission_invsqrt.py``) once per salt.  Nothing is
written to ``--out`` unless every run prints status PASS.  A reduced run (``--shots-per-x``
or ``--max-x``) is marked ``"official_full": false`` and may only be written to a
``*.dev.kmb`` name.
Official mode does not inherit the caller's PYTHONPATH (the report records if it was dropped);
the dataset dir, ``<data>/verifiers`` and the script dir stay on the path (trusted).
By default (``--kickmix official``) the verifier runs against ``<data>/kickmix/kickmix.so``
(probed first; refuses if it cannot be imported from there); ``--kickmix installed`` uses the
interpreter's kickmix and is always a dev run.  Scores come from the verifier's JSON; nothing is estimated here.

``official_full`` is true only when ALL of these hold (otherwise the run may still pass, but
it is written to a ``*.dev.kmb`` name and the report's ``not_official_reasons`` lists why):
full range (no ``--shots-per-x`` / ``--max-x``), no fixture marker, ``--kickmix official``
imported from under ``--data-dir``, the verifier script and ``kickmix.so`` match the pinned
sha256 of the competition dataset files of 2026-10-22, the imported kickmix is exactly
that pinned ``kickmix.so`` (realpath), no ``<data>/verifier_launch.json`` override exists, the salt list includes the empty
salt (the verifier's default seeding), and ``--batch-size`` is not given (batch size sets
the chunking and per-chunk seeds, so it changes the sampled outcomes; ``--max-workers``
only sets parallelism and does not).

Output order: the output directory is created only after every verification passed.  The
report is written to ``.part`` first, then the circuit to ``.part``, then the circuit is
renamed, then the report.  So a ``*.report.json`` next to a circuit means that circuit was
verified; the report also carries the circuit's sha256, which a consumer should re-check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vqcc.official_verifier import (  # noqa: E402
    FIXTURE_MARKER, OFFICIAL_SCRIPTS, _launch_environment, parse_verifier_stdout)

REFERENCE_SCORE = 2076774.233715282
# The competition dataset files of 2026-10-22; a run only counts as official with these.
OFFICIAL_VERIFIER_SHA256 = "ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a"
OFFICIAL_KICKMIX_SHA256 = "c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e"
DEFAULT_SALTS = ",noetl-s1,noetl-s2"  # the empty salt is the verifier's default seeding


def _sha256_file(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _data_dir(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    env = os.environ.get("VQCC_DATA_DIR")
    return Path(env) if env else ROOT / "data"


def launch_env(root: Path, script: Path, official: bool) -> tuple[Path, dict[str, str]]:
    """cwd and env of the verifier; official puts ``<data>/kickmix`` first on PYTHONPATH and
    drops the caller's inherited PYTHONPATH (the dataset dir itself stays trusted)."""

    cwd, env, _ = _launch_environment(root, script)
    if official:
        inherited = os.environ.get("PYTHONPATH")
        current = env.get("PYTHONPATH", "")
        if inherited and current.endswith(inherited):
            current = current[: -len(inherited)].rstrip(os.pathsep)
        env["PYTHONPATH"] = os.pathsep.join(p for p in (str(root / "kickmix"), current) if p)
    return cwd, env


def probe_kickmix(cwd: Path, env: dict[str, str], root: Path) -> tuple[str | None, str | None]:
    """Import kickmix in a subprocess with the verifier's env: (file, None) or (None, error)."""

    try:
        proc = subprocess.run(
            [sys.executable, "-c", "import kickmix; print(kickmix.__file__)"],
            cwd=str(cwd), env=env, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, f"probe could not run: {exc}"
    lines = (proc.stdout or "").strip().splitlines()
    if proc.returncode != 0 or not lines:
        return None, f"import kickmix failed: {(proc.stderr or '').strip()[-300:]}"
    file = lines[-1]
    try:
        inside = Path(file).resolve().is_relative_to((root / "kickmix").resolve())
    except (OSError, ValueError):
        inside = False
    if not inside:
        return file, f"kickmix resolved to {file}, not under {root / 'kickmix'}"
    return file, None


def run_verifier(script: Path, root: Path, circuit: Path, salt: str, extra: list[str],
                 timeout: int | None, official: bool = False) -> dict:
    """One official run; returns {"ok": bool, "json": dict|None, "stderr": str, ...}."""

    cwd, env = launch_env(root, script, official)
    command = [sys.executable, str(script), str(circuit), *extra]
    if salt:
        command += ["--salt", salt]
    try:
        proc = subprocess.run(command, cwd=str(cwd), env=env, capture_output=True,
                              text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"ok": False, "salt": salt, "reason": f"verifier exceeded {timeout}s",
                "json": None}
    except OSError as exc:
        return {"ok": False, "salt": salt, "reason": f"could not start verifier: {exc}",
                "json": None}
    parsed = parse_verifier_stdout(proc.stdout or "")
    payload = None
    try:
        payload = json.loads(proc.stdout)
    except (ValueError, TypeError):
        pass
    ok = (proc.returncode == 0 and parsed["cost_parse"] == "json_score"
          and isinstance(payload, dict) and payload.get("status") == "PASS")
    return {"ok": ok, "salt": salt, "exit_code": proc.returncode, "json": payload,
            "reason": None if ok else f"verifier exit {proc.returncode}, "
                                     f"parse {parsed['cost_parse']}: "
                                     f"{(proc.stdout or proc.stderr or '').strip()[:400]}",
            "stderr_tail": (proc.stderr or "")[-400:]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "submissions" / "invsqrt.kmb"))
    ap.add_argument("--data-dir", help="competition data (default: $VQCC_DATA_DIR or ./data)")
    ap.add_argument("--salts", default=DEFAULT_SALTS,
                    help="comma-separated verifier salts; an empty item is the default seeding")
    ap.add_argument("--shots-per-x", type=int, help="reduced run (marks the output dev)")
    ap.add_argument("--max-x", type=int, help="reduced run (marks the output dev)")
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--max-workers", type=int)
    ap.add_argument("--kickmix", choices=("official", "installed"), default="official",
                    help="official: verify with <data>/kickmix/kickmix.so (what Kaggle scores "
                         "with; Linux x86-64 CPython 3.13); installed: the interpreter's "
                         "kickmix (dev run, never official_full)")
    ap.add_argument("--timeout", type=int, default=7200, help="seconds per verifier run")
    args = ap.parse_args(argv)

    root = _data_dir(args.data_dir)
    script = root / OFFICIAL_SCRIPTS["invsqrt"]
    if not script.is_file():
        print(f"invsqrt: blocked. {script} is absent. Fetch the competition data with "
              "scripts/fetch_data.sh or pass --data-dir. No circuit was written.")
        return 2

    fixture = (root / FIXTURE_MARKER).is_file()
    official_kx = args.kickmix == "official"
    kickmix_file = None
    if official_kx:
        so = root / "kickmix" / "kickmix.so"
        if not so.is_file() and not (fixture and any((root / "kickmix").glob("kickmix*"))):
            print(f"invsqrt: refused. {so} is absent. The official kickmix.so is a Linux "
                  "x86-64 CPython 3.13 build; run on the AMD box or pass --kickmix installed "
                  "for a dev run. No circuit was written.")
            return 2
        cwd, env = launch_env(root, script, True)
        kickmix_file, err = probe_kickmix(cwd, env, root)
        if err:
            print(f"invsqrt: refused. {err}. The official kickmix.so is a Linux x86-64 "
                  "CPython 3.13 build; run on the AMD box or pass --kickmix installed for a "
                  "dev run. No circuit was written.")
            return 2
    else:
        _, env = launch_env(root, script, False)
        kickmix_file, _ = probe_kickmix(root, env, root)

    from vqcc.invsqrt_circuit import InvSqrtParams, build_invsqrt_circuit, canonical_fingerprint, make_design

    params = InvSqrtParams()
    reduced = args.shots_per_x is not None or args.max_x is not None
    salts = args.salts.split(",")
    verifier_sha = _sha256_file(script)
    kickmix_sha = _sha256_file(root / "kickmix" / "kickmix.so")
    reasons: list[str] = []
    if reduced:
        reasons.append("reduced run (--shots-per-x / --max-x)")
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
    for flag, val in (("--shots-per-x", args.shots_per_x), ("--max-x", args.max_x),
                      ("--batch-size", args.batch_size), ("--max-workers", args.max_workers)):
        if val is not None:
            extra += [flag, str(val)]

    circuit = build_invsqrt_circuit(params)
    design = make_design(params)
    runs = []
    with tempfile.TemporaryDirectory(prefix="invsqrt-") as tmp:
        candidate = Path(tmp) / "invsqrt.kmb"
        circuit.to_file(str(candidate), format="kmb")
        for salt in salts:
            print(f"invsqrt: verifying with salt {salt!r} ...", flush=True)
            run = run_verifier(script, root, candidate, salt, extra, args.timeout, official_kx)
            runs.append(run)
            if not run["ok"]:
                print(f"invsqrt: FAIL ({run['reason']}). No circuit was written.")
                return 1
            print(f"invsqrt:   PASS score={run['json'].get('score')}", flush=True)
        data = candidate.read_bytes()

    scores = [float(r["json"]["score"]) for r in runs]
    worst = max(scores)
    report = {
        "task": "invsqrt",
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
        "params": {"k": params.k, "degree": params.degree, "f": list(params.f),
                   "drop": list(params.drop), "phase_bits": params.phase_bits},
        "model_worst_error_over_tolerance": design.worst_ratio,
        "sha256": hashlib.sha256(data).hexdigest(),
        "canonical_fingerprint": canonical_fingerprint(circuit),
        "scores": scores,
        "score": worst,
        "reference_score": REFERENCE_SCORE,
        "improvement_vs_reference": REFERENCE_SCORE / worst if worst > 0 else None,
        "score_note": ("official full-range run" if official_full else
                       "not official: reduced and/or non-official kickmix; the score is NOT "
                       "comparable to the official one (fewer x give a larger margin)"),
        "runs": [r["json"] for r in runs],
    }
    # Only now, after every verification passed, touch the filesystem.  Report .part first,
    # then circuit .part, then rename circuit, then report (see the module docstring).
    out.parent.mkdir(parents=True, exist_ok=True)
    report_path = out.with_name(out.stem + ".report.json")
    tmp_rep = report_path.with_name(report_path.name + ".part")
    tmp_out = out.with_name(out.name + ".part")
    tmp_rep.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp_out.write_bytes(data)
    os.replace(tmp_out, out)
    os.replace(tmp_rep, report_path)
    print(f"invsqrt: wrote {out} and {report_path} (official_full={official_full}); "
          f"score {worst:.1f}, {report['improvement_vs_reference']:.2f}x vs reference")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
