"""Helpers shared by the task generators that gate their output on the OFFICIAL verifier.

Moved out of ``tasks/invsqrt/generate.py`` unchanged (that module re-imports the names, so its
behaviour is the same); ``tasks/dqi/generate.py`` uses them too.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Callable

from vqcc.official_verifier import _launch_environment, parse_verifier_stdout


def _sha256_file(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


#: Repository root (the generators' own ``ROOT``: ``tasks/<name>/generate.py`` -> parents[2]).
REPO_ROOT = Path(__file__).resolve().parents[1]


def _data_dir(arg: str | None, default_root: Path | None = None) -> Path:
    if arg:
        return Path(arg)
    env = os.environ.get("VQCC_DATA_DIR")
    return Path(env) if env else (default_root or REPO_ROOT) / "data"


def builder_kickmix_reason(pinned_so: Path, pinned_sha256: str) -> str | None:
    """None if the kickmix imported INTO THIS process (the one that builds the circuit) is exactly
    the pinned ``kickmix.so`` (realpath and sha256); else a ``not_official_reasons`` entry."""

    try:
        import kickmix as mod  # the very import the builder performs (cached in sys.modules)
    except ImportError as exc:
        return f"builder cannot import kickmix: {exc}"
    file = getattr(mod, "__file__", None)
    if not file:
        return "builder kickmix is not imported or has no __file__"
    try:
        same = os.path.realpath(file) == os.path.realpath(pinned_so)
    except OSError:
        same = False
    if not same:
        return f"builder kickmix {file} is not the pinned {pinned_so}"
    sha = _sha256_file(Path(file))
    if sha != pinned_sha256:
        return f"builder kickmix sha256 {sha} != pinned {pinned_sha256}"
    return None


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


# ---------------------------------------------------------------------------------------------
# Publishing a verified circuit together with its report.
#
# Guarantee (POSIX; two separate files cannot be swapped by one syscall, so this is the
# strongest ordering that exists, plus a consumer-side check):
#   1. Both new files are written completely to ``<name>.part`` NEXT TO the destination (same
#      filesystem, so ``os.replace`` is a rename) and fsync'ed; the directory is fsync'ed.
#      A crash or error up to here leaves the old circuit and old report byte-for-byte
#      untouched; the leftovers are only ``*.part`` files, which are removed on a Python
#      exception and overwritten by the next run.
#   2. The circuit is renamed over its final name (atomic), directory fsync'ed.
#   3. The report is renamed over its final name (atomic), directory fsync'ed.
# A crash between 2 and 3 leaves the NEW circuit beside the OLD report.  That state is not
# prevented, it is DETECTABLE: the report records the sha256 of the circuit it describes, and
# ``published_pair_problem`` returns a reason whenever the two do not match.  Consumers (and
# the tests) must call it; a report whose sha256 differs from the circuit's means "this
# circuit is not the one that was verified".  Only the pair (new, new) or (old, old) ever
# passes the check; no partial file is ever visible under a final name.
# ---------------------------------------------------------------------------------------------

def _fsync_dir(path: Path) -> None:
    """fsync a directory so its entries are durable.  Errors propagate (POSIX); the only
    platform exception is Windows, where a directory cannot be opened and this is a no-op."""

    if os.name == "nt":
        return
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_durable(path: Path, data: bytes) -> None:
    with open(path, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())


def publish_pair(out: Path, data: bytes, report_path: Path, report: dict,
                 _hook: Callable[[str], None] | None = None) -> None:
    """Publish ``data`` as ``out`` and ``report`` (JSON) as ``report_path`` in the order
    described above.  ``report["sha256"]`` must be the sha256 of ``data``.  ``_hook(step)`` is
    called before each step (``"write_report"``, ``"write_circuit"``, ``"replace_circuit"``,
    ``"replace_report"``); tests use it to inject a failure."""

    if report.get("sha256") != hashlib.sha256(data).hexdigest():
        raise ValueError("report['sha256'] does not match the circuit bytes")
    hook = _hook or (lambda step: None)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_rep = report_path.with_name(report_path.name + ".part")
    tmp_out = out.with_name(out.name + ".part")
    try:
        hook("write_report")
        _write_durable(tmp_rep, (json.dumps(report, indent=2) + "\n").encode("utf-8"))
        hook("write_circuit")
        _write_durable(tmp_out, data)
        _fsync_dir(out.parent)
        hook("replace_circuit")
        os.replace(tmp_out, out)
        _fsync_dir(out.parent)
        hook("replace_report")
        os.replace(tmp_rep, report_path)
        _fsync_dir(report_path.parent)
    except BaseException:
        for leftover in (tmp_out, tmp_rep):
            try:
                leftover.unlink()
            except OSError:
                pass
        raise


def published_pair_problem(out: Path, report_path: Path, key: str = "sha256") -> str | None:
    """None if ``out`` is the circuit ``report_path`` describes (recorded sha256 matches),
    else a one-line reason (missing file, unreadable report, or a mismatch)."""

    if not out.is_file():
        return f"{out} is missing"
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return f"{report_path} is missing or unreadable: {exc}"
    want = report.get(key) if isinstance(report, dict) else None
    got = _sha256_file(out)
    if not want or got != want:
        return f"{out} sha256 {got} != report {key} {want}"
    return None


def published_dir_pair_problem(out: Path, report_path: Path) -> str | None:
    """Directory counterpart of :func:`published_pair_problem`: None if the submission
    directory ``out`` hashes (``submission_sha256``) to the value the report records."""

    from vqcc.dfthcsos_submission import submission_sha256

    if not out.is_dir():
        return f"{out} is missing"
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return f"{report_path} is missing or unreadable: {exc}"
    want = report.get("submission_sha256") if isinstance(report, dict) else None
    try:
        got = submission_sha256(out)
    except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile) as exc:
        return f"{out} is not a readable submission: {exc}"
    if not want or got != want:
        return f"{out} submission_sha256 {got} != report {want}"
    return None


def publish_dir_pair(out: Path, staged: Path, report_path: Path, report: dict,
                     _hook: Callable[[str], None] | None = None) -> None:
    """Directory variant (the dfthcsos submission is a directory): copy ``staged`` to
    ``<out>.part``, write the report ``.part`` durably, move an existing ``out`` aside to
    ``<out>.old``, rename the new directory into place, rename the report, then delete the
    old directory.  If the directory rename fails the old directory is moved back.  A crash
    can leave ``<out>.old`` or ``<out>.part`` behind; every copied file and directory is fsync'ed
    before the rename that publishes it, so ``out`` never lacks entries of the copied tree after
    a power loss (assuming the filesystem honours fsync); the
    consumer-side check is :func:`published_dir_pair_problem` (the report's
    ``submission_sha256`` against the directory).  If ``out`` is missing and ``<out>.old``
    exists (a crash between the two renames) the old directory is restored first, never
    deleted."""

    hook = _hook or (lambda step: None)
    out.parent.mkdir(parents=True, exist_ok=True)
    part_dir = out.with_name(out.name + ".part")
    old_dir = out.with_name(out.name + ".old")
    tmp_rep = report_path.with_name(report_path.name + ".part")
    moved_aside = False
    try:
        if part_dir.exists():
            shutil.rmtree(part_dir)
        if old_dir.exists():
            if out.exists():
                shutil.rmtree(old_dir)
            else:
                os.replace(old_dir, out)  # last good copy of an interrupted swap
        hook("write_circuit")
        shutil.copytree(staged, part_dir)
        for f in part_dir.rglob("*"):
            if f.is_file():
                fd = os.open(str(f), os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
        # directories bottom-up (deepest first), then part_dir itself, so every entry of the
        # copied tree is durable before the rename that publishes it
        for dpath in sorted((q for q in part_dir.rglob("*") if q.is_dir()),
                            key=lambda q: len(q.parts), reverse=True):
            _fsync_dir(dpath)
        _fsync_dir(part_dir)
        hook("write_report")
        _write_durable(tmp_rep, (json.dumps(report, indent=2) + "\n").encode("utf-8"))
        _fsync_dir(out.parent)
        hook("replace_circuit")
        if out.exists():
            os.replace(out, old_dir)
            moved_aside = True
        os.replace(part_dir, out)
        _fsync_dir(out.parent)
        hook("replace_report")
        os.replace(tmp_rep, report_path)
        _fsync_dir(report_path.parent)
    except BaseException:
        if moved_aside and old_dir.exists():
            if not out.exists():
                os.replace(old_dir, out)  # the swap did not happen: put the old one back
            else:
                shutil.rmtree(old_dir, ignore_errors=True)  # new one is in place
        for leftover in (part_dir,):
            shutil.rmtree(leftover, ignore_errors=True)
        try:
            tmp_rep.unlink()
        except OSError:
            pass
        raise
    shutil.rmtree(old_dir, ignore_errors=True)
