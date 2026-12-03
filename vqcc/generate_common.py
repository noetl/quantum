"""Helpers shared by the task generators that gate their output on the OFFICIAL verifier.

Moved out of ``tasks/invsqrt/generate.py`` unchanged (that module re-imports the names, so its
behaviour is the same); ``tasks/dqi/generate.py`` uses them too.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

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
