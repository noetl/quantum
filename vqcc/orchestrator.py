"""Run-state for the VQCC baseline.

Competition mode does not write circuit bytes unless a baseline file is
already on disk. Structural mode writes a real kickmix circuit and labels it
as a fixture, never as a verifier pass. Official competition verification stays
blocked until the Kaggle verifier package is present and its entry point is
confirmed.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import shutil
import signal
import sys
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from vqcc.kickmix_file import OptimizeBudgetError
from vqcc.optimize import ProgressLog
from vqcc.official_verifier import (
    DEFAULT_TIMEOUT_S,
    REFERENCE_SEED,
    discover_dataset_root,
    run_official_task,
)
from vqcc.optimize import (
    DEFAULT_OPTIMIZE_BUDGET_S,
    DEFAULT_TRANSFORM_BUDGET_S,
    optimize_artifact,
    task_budget_seconds,
)
from vqcc.formulas import (
    E_GAP_FLOOR_HA,
    FROBENIUS_TOLERANCE_HA,
    HUB_AGGREGATE_GAP,
    LAMBDA_FLOOR_HA,
    QUBIT_CAP,
    TASKS as FORMULA_TASKS,
    FormulaError,
    FormulaSource,
    dfthcsos_constraint_notes,
    invsqrt_cost,
    unconfirmed_hub_aggregate,
)

# main SHA inspected before this implementation. The spec at this commit is
# the contract. Later commits on the implementation branch do not retarget it.
# main inspected for this implementation (merge of PR #10). The spec file
# itself was introduced at 0b3915b and was not edited by that merge.
SPEC_MAIN_SHA = "d47053659fed3b110eb057f58d048ac50bf9ba7d"
SPEC_PATH = "specs/001-noetl-pipeline/spec.md"
NOETL_TESTED_VERSION = "5.3.2"
KICKMIX_TESTED_VERSION = "1.0.0"

TASKS = ("invsqrt", "dqi", "dfthcsos")

# Layouts the public write-ups mention. None of these paths is treated as
# proof that the official archive uses them. A missing path is a block, not
# a guess that the file would have passed.
BASELINE_RELATIVE = {
    "invsqrt": (
        "sample_submission/invsqrt.kmb",
        "sample_submission/invsqrt.kmx",
        "invsqrt.kmb",
        "invsqrt.kmx",
    ),
    "dqi": (
        "sample_submission/dqi.kmb",
        "sample_submission/dqi.kmx",
        "dqi.kmb",
        "dqi.kmx",
    ),
    "dfthcsos": (
        "sample_submission/dfthcsos",
        "dfthcsos",
    ),
}

STRUCTURAL_KMX = {
    "invsqrt": (
        "# structural fixture for pipeline wiring\n"
        "# Not an invsqrt submission and not verifier-accepted.\n"
        "X q0\n"
        "CCX q0 q1 q2\n"
        "Z_POW q2 0.25\n"
    ),
    "dqi": (
        "# structural fixture for pipeline wiring\n"
        "# Not a dqi submission and not verifier-accepted.\n"
        "CX q0 q1\n"
        "CCX q1 q2 q3\n"
        "CCX q0 q2 q3\n"
    ),
    "dfthcsos": (
        "# structural fixture for pipeline wiring\n"
        "# Not a dfthcsos angle circuit and not verifier-accepted.\n"
        "CX q0 q1\n"
        "CCX q0 q1 q2\n"
    ),
}


class PipelineError(RuntimeError):
    """The playbook step cannot continue. Not a leaderboard result."""


def prepare_run(
    repo_root: Path,
    runs_root: Path,
    mode: str,
    data_dir: Path,
    seed: str = REFERENCE_SEED,
    package_when_verified: bool = False,
    salt: str | None = None,
) -> dict:
    if mode not in {"competition", "structural"}:
        raise PipelineError("mode must be competition or structural")
    repo_root = repo_root.resolve()
    runs_root = _abs(repo_root, runs_root)
    data_dir = _abs(repo_root, data_dir)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    run_dir = runs_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    state = {
        "schema": "vqcc.run/v1",
        "run_id": run_id,
        "run_dir": str(run_dir),
        "repo_root": str(repo_root),
        "mode": mode,
        "data_dir": str(data_dir),
        "spec": {
            "path": SPEC_PATH,
            "main_sha": SPEC_MAIN_SHA,
            "issues": [
                "https://github.com/noetl/quantum/issues/2",
                "https://github.com/noetl/quantum/issues/3",
                "https://github.com/noetl/quantum/issues/4",
                "https://github.com/noetl/quantum/issues/5",
                "https://github.com/noetl/quantum/issues/6",
                "https://github.com/noetl/quantum/issues/7",
                "https://github.com/noetl/quantum/issues/8",
                "https://github.com/noetl/quantum/issues/9",
            ],
        },
        "runtime": {
            "noetl_tested_version": NOETL_TESTED_VERSION,
            "noetl_import_version": _noetl_version(),
            "kickmix_tested_version": KICKMIX_TESTED_VERSION,
            "kickmix": _kickmix_status(),
        },
        "seed": str(seed),
        "salt": str(salt or ""),
        "package_when_verified": bool(package_when_verified),
        "tasks": {},
        "verification": None,
        "costs": None,
        "package": None,
        "leaderboard_score": None,
        "experiment_log_written": False,
    }
    _save(run_dir, state)
    pointer = {"run_dir": str(run_dir)}
    runs_root.mkdir(parents=True, exist_ok=True)
    (runs_root / "active.json").write_text(json.dumps(pointer), encoding="utf-8")
    return _step("prepare", state, run_dir=str(run_dir), mode=mode)


def check_data(repo_root: Path, runs_root: Path) -> dict:
    state, run_dir = _load(repo_root, runs_root)
    data_dir = Path(state["data_dir"])
    located = _locate_dataset(data_dir, Path(state["repo_root"]))
    verifiers = data_dir / "verifiers"
    state["data"] = {
        "data_dir": str(data_dir),
        "data_dir_exists": data_dir.is_dir(),
        "verifiers_dir": str(verifiers),
        "verifiers_present": verifiers.is_dir(),
        "dataset": located,
        "status": "present" if located.get("found") else "absent",
        "note": (
            None
            if located.get("found")
            else "Official verifier scripts were not found. A shallow verifiers/ "
            "directory is not enough. Rules were not accepted and the dataset "
            "was not downloaded by this run."
        ),
    }
    _save(run_dir, state)
    return _step("check_data", state, **state["data"])


def adapt_task(repo_root: Path, runs_root: Path, task: str) -> dict:
    if task not in TASKS:
        raise PipelineError(f"unknown task {task}")
    state, run_dir = _load(repo_root, runs_root)
    mode = state["mode"]
    if mode == "structural":
        record = _write_structural_fixture(run_dir, task)
    else:
        record = _import_baseline(Path(state["data_dir"]), run_dir, task)
    record["competition_verified"] = False
    record["leaderboard_score"] = None
    state["tasks"][task] = record
    _save(run_dir, state)
    return _step("adapt", state, task=task, artifact=record)


def verify(
    repo_root: Path,
    runs_root: Path,
    seed: str | None = None,
    timeout_s: int | None = None,
    salt: str | None = None,
) -> dict:
    """Run the three official verifiers one after another."""

    reports = []
    for task in TASKS:
        reports.append(
            verify_official(
                repo_root, runs_root, task, seed=seed, timeout_s=timeout_s, salt=salt
            )
        )
    state, _run_dir = _load(repo_root, runs_root)
    return _step("verify", state, **(state.get("verification") or {}))


def verify_official(
    repo_root: Path,
    runs_root: Path,
    task: str,
    seed: str | None = None,
    timeout_s: int | None = None,
    salt: str | None = None,
) -> dict:
    """``seed`` is deprecated and record-only; ``salt`` is forwarded as --salt.

    An explicit ``salt`` (the empty string included) is stored as the run salt,
    which later verifications and ``optimize`` use. ``None`` keeps it.
    """

    if task not in TASKS:
        raise PipelineError(f"unknown task {task}")
    state, run_dir = _load(repo_root, runs_root)
    if salt is not None:
        state["salt"] = str(salt)
    if state["mode"] == "structural":
        report = {
            "task": task,
            "status": "blocked",
            "competition_verified": False,
            "official_script": False,
            "mock_hook": False,
            "leaderboard_score": None,
            "reason": "structural mode does not run the official verifiers",
        }
    else:
        dataset = (state.get("data") or {}).get("dataset")
        if not dataset:
            dataset = _locate_dataset(Path(state["data_dir"]), Path(state["repo_root"]))
            state.setdefault("data", {})["dataset"] = dataset
        if not dataset.get("found"):
            report = {
                "task": task,
                "status": "blocked",
                "competition_verified": False,
                "official_script": True,
                "mock_hook": False,
                "leaderboard_score": None,
                "reason": dataset.get("reason") or "official verifier scripts were not found",
                "checked": dataset.get("checked"),
            }
        else:
            artifact = _candidate_artifact(state, task)
            report = run_official_task(
                root=Path(dataset["root"]),
                task=task,
                artifact=artifact,
                seed=seed or state.get("seed") or REFERENCE_SEED,
                salt=state.get("salt") or "",
                timeout_s=timeout_s,
                log_dir=run_dir / "official",
            )
    task_state = state["tasks"].setdefault(
        task,
        {"role": "absent", "circuit_written": False, "competition_verified": False},
    )
    task_state["verification"] = report
    task_state["competition_verified"] = bool(report.get("competition_verified"))
    task_state["leaderboard_score"] = None
    state["tasks"][task] = task_state
    _refresh_verification_summary(state)
    _save(run_dir, state)
    return _step("verify_official", state, **report)


def _env_seconds(name: str) -> float | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise PipelineError(f"{name} must be a number of seconds") from exc
    if value < 0:
        raise PipelineError(f"{name} must be non-negative")
    return value


def _kill_after_seconds() -> float:
    raw = os.environ.get("VQCC_KILL_AFTER_S", "60").strip() or "60"
    try:
        value = float(raw)
    except ValueError as exc:
        raise PipelineError("VQCC_KILL_AFTER_S must be a number of seconds") from exc
    if value < 0:
        raise PipelineError("VQCC_KILL_AFTER_S must be non-negative")
    return value


def _die_with_parent() -> None:
    """Ask Linux to SIGKILL this process when its parent dies.

    The playbook's ``timeout`` kills the optimize step. The transform child
    must not keep running after that.
    """

    # prctl is Linux only (Kaggle and CI). Elsewhere, for example a macOS
    # checkout running the tests, the child relies on the process-group kill.
    if not sys.platform.startswith("linux"):
        return
    libc = ctypes.CDLL(None, use_errno=True)
    # PR_SET_PDEATHSIG = 1
    libc.prctl(1, signal.SIGKILL)


def _signal_group(pid: int, sig: int) -> None:
    try:
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError):
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass


def _kill_process(proc: subprocess.Popen, kill_after: float) -> int:
    """SIGTERM, then SIGKILL after ``kill_after`` seconds. Returns the exit code."""

    _signal_group(proc.pid, signal.SIGTERM)
    try:
        return proc.wait(timeout=max(0.1, kill_after))
    except subprocess.TimeoutExpired:
        _signal_group(proc.pid, signal.SIGKILL)
        return proc.wait(timeout=30)


def _optimize_paths(runs_root: Path, run_dir: Path, task: str) -> dict[str, Path]:
    logs = run_dir / "optimize"
    return {
        "task_log": logs / f"{task}.log",
        "progress_log": runs_root / "optimize-progress.log",
        "profile": logs / f"{task}.profile.json",
        "result": logs / f"{task}.transform.json",
    }


def _append_progress(paths: list[Path], line: str) -> None:
    if not line.endswith("\n"):
        line += "\n"
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", buffering=1) as handle:
            handle.write(line)
            handle.flush()


def _note_timeout(runs_root: Path, run_dir: Path, task: str) -> None:
    paths = _optimize_paths(runs_root, run_dir, task)
    _append_progress(
        [paths["task_log"], paths["progress_log"]],
        _timeout_line(task, "timeout"),
    )


def _timeout_line(task: str, phase: str) -> str:
    return (
        f"progress task={task} phase={phase} gates=- elapsed_s=- remaining_s=0 "
        f"candidates=- eligible=- same_wire_reaccumulate=-\n"
    )


def run_optimize_transform(args: argparse.Namespace) -> int:
    """Child process: one streaming transform, killed by its parent at the deadline."""

    if os.environ.get("VQCC_SPIN_UNTIL_KILLED") == "1":
        # Deliberately ignore the cooperative deadline and SIGTERM. The parent
        # must SIGKILL this process. Used by the deadline test only.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGALRM, signal.SIG_IGN)
        while True:
            time.sleep(3600)

    deadline_epoch = float(args.deadline_epoch)
    remaining = deadline_epoch - time.time()
    seconds = min(remaining, float(args.transform_budget_s))
    result_path = Path(args.result)
    log_paths = [path for path in (args.log or []) if path]
    progress = ProgressLog(log_paths, args.task, deadline=time.monotonic() + max(0.0, seconds))

    def finish(status: str, reason: str, rewrite=None, code: int = 0) -> int:
        payload = {
            "status": status,
            "reason": reason,
            "wrote": bool(rewrite.wrote) if rewrite is not None else False,
            "before": getattr(rewrite, "before", {}) or {},
            "after": getattr(rewrite, "after", {}) or {},
            "stats": getattr(rewrite, "stats", {}) or {},
            "profile": getattr(rewrite, "profile", {}) or {},
        }
        _atomic_json(result_path, payload)
        progress.close()
        return code

    if seconds <= 0:
        progress.emit("timeout", 0)
        return finish(
            "timeout",
            "time budget exhausted. The unmodified circuit for this task was kept.",
            code=124,
        )

    def _on_signal(signum, frame):
        raise OptimizeBudgetError(
            "time budget exhausted. The unmodified circuit for this task was kept."
        )

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGALRM, _on_signal)
    signal.alarm(max(1, int(seconds)))
    repo_root = Path(args.repo_root)
    runs_root = Path(args.runs_root)
    profile_path = Path(args.profile)

    def on_checkpoint(phase: str, gates: int, profiler) -> None:
        partial = {
            "phase": phase,
            "gates": gates,
            "partial": True,
            "not_a_score": True,
        }
        if profiler is not None:
            partial["match"] = profiler.match_counts()
        _atomic_json(profile_path, partial)
        try:
            state, run_dir = _load(repo_root, runs_root)
        except PipelineError:
            return
        task_state = state["tasks"].setdefault(
            args.task,
            {"role": "absent", "circuit_written": False, "competition_verified": False},
        )
        optimization = dict(task_state.get("optimization") or {})
        optimization["phase"] = phase
        optimization["gates"] = gates
        optimization["structure_partial"] = partial
        optimization["leaderboard_score"] = None
        task_state["optimization"] = optimization
        state["tasks"][args.task] = task_state
        _save(run_dir, state)

    try:
        rewrite = optimize_artifact(
            args.src,
            args.dst,
            window=int(args.window),
            memory_budget_bytes=int(args.memory_budget_bytes),
            deadline=time.monotonic() + seconds,
            transform_budget_s=seconds,
            task=args.task,
            progress=progress,
            on_checkpoint=on_checkpoint,
        )
    except OptimizeBudgetError as exc:
        text = str(exc)
        _delete_path(Path(args.dst))
        if "time budget" in text:
            progress.emit("timeout", 0)
            return finish("timeout", text, code=124)
        progress.emit("error", 0)
        return finish("error", text, code=1)
    except Exception as exc:
        progress.emit("error", 0)
        _delete_path(Path(args.dst))
        return finish("error", str(exc), code=1)
    return finish("ok", rewrite.reason, rewrite, code=0)


def _supervise_transform(
    repo_root: Path,
    runs_root: Path,
    run_dir: Path,
    task: str,
    src: Path,
    dst: Path,
    *,
    window: int,
    memory_budget_bytes: int,
    deadline_epoch: float,
    transform_budget_s: float,
) -> tuple[str, object | None]:
    """Run the streaming transform in a child. Kill it at the deadline.

    Returns ``("ok", rewrite)``, ``("timeout", None)``, or ``("error", message)``.
    """

    paths = _optimize_paths(runs_root, run_dir, task)
    for path in (paths["task_log"], paths["progress_log"], paths["result"], paths["profile"]):
        path.parent.mkdir(parents=True, exist_ok=True)
    remaining = deadline_epoch - time.time()
    wait_s = min(max(0.0, remaining), float(transform_budget_s))
    if wait_s <= 0:
        _append_progress(
            [paths["task_log"], paths["progress_log"]],
            _timeout_line(task, "timeout"),
        )
        return "timeout", None
    cmd = [
        sys.executable,
        "-m",
        "vqcc.pipeline",
        "optimize-transform",
        "--task",
        task,
        "--src",
        str(src),
        "--dst",
        str(dst),
        "--window",
        str(window),
        "--memory-budget-bytes",
        str(memory_budget_bytes),
        "--deadline-epoch",
        str(deadline_epoch),
        "--transform-budget-s",
        str(transform_budget_s),
        "--repo-root",
        str(repo_root),
        "--runs-root",
        str(runs_root),
        "--result",
        str(paths["result"]),
        "--profile",
        str(paths["profile"]),
        "--log",
        str(paths["task_log"]),
        "--log",
        str(paths["progress_log"]),
    ]
    log_handle = paths["task_log"].open("a", encoding="utf-8", buffering=1)
    proc = subprocess.Popen(
        cmd,
        stdout=log_handle,
        stderr=log_handle,
        start_new_session=True,
        preexec_fn=_die_with_parent,
    )
    kill_after = _kill_after_seconds()
    try:
        code = proc.wait(timeout=wait_s)
    except subprocess.TimeoutExpired:
        code = _kill_process(proc, kill_after)
    finally:
        log_handle.close()
    timed_out = code in {124, 137, -signal.SIGTERM, -signal.SIGKILL} or code < 0
    payload = None
    if paths["result"].is_file():
        try:
            payload = json.loads(paths["result"].read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload = None
    if payload and payload.get("status") == "timeout":
        timed_out = True
    if payload and payload.get("status") == "ok" and code == 0 and not timed_out:
        from types import SimpleNamespace

        rewrite = SimpleNamespace(
            wrote=bool(payload.get("wrote")),
            reason=payload.get("reason") or "",
            before=payload.get("before") or {},
            after=payload.get("after") or {},
            stats=payload.get("stats") or {},
            profile=payload.get("profile") or {},
        )
        return "ok", rewrite
    _delete_path(dst)
    if payload and payload.get("status") == "error" and not timed_out:
        return "error", payload.get("reason") or "transform failed"
    _append_progress(
        [paths["task_log"], paths["progress_log"]],
        _timeout_line(task, "timeout"),
    )
    return "timeout", None


def optimize_task(
    repo_root: Path,
    runs_root: Path,
    task: str,
    *,
    time_budget_s: float | None = None,
    transform_budget_s: float | None = None,
    optimize_budget_s: float | None = None,
    memory_budget_bytes: int = 2 * 1024**3,
    window: int = 32,
    max_candidates: int = 1,
    verify_timeout_s: int | None = None,
) -> dict:
    """Propose one cheaper circuit for ``task`` and keep it only if the verifier agrees.

    User story 2 and FR-011. A rejected proposal does not replace the retained
    artifact. Other tasks' records and files are not written. FR-003: a pass
    that builds nothing leaves no circuit file.
    """

    if task not in TASKS:
        raise PipelineError(f"unknown task {task}")
    if max_candidates < 0 or max_candidates > 3:
        raise PipelineError("max_candidates must be from 0 to 3")
    if window < 1 or window > 4096:
        raise PipelineError("window must be from 1 to 4096")
    if memory_budget_bytes < 1:
        raise PipelineError("memory budget must be positive")
    if time_budget_s is not None and time_budget_s < 0:
        raise PipelineError("time budget must be non-negative")
    if transform_budget_s is not None and transform_budget_s < 0:
        raise PipelineError("transform budget must be non-negative")
    if optimize_budget_s is not None and optimize_budget_s < 0:
        raise PipelineError("optimize budget must be non-negative")

    state, run_dir = _load(repo_root, runs_root)
    # Environment overrides the playbook flags. The playbook passes its
    # workload defaults on the command line; a notebook or a test sets
    # VQCC_OPTIMIZE_BUDGET_S / VQCC_TASK_BUDGET_S / VQCC_TRANSFORM_BUDGET_S
    # without editing the YAML.
    env_overall = _env_seconds("VQCC_OPTIMIZE_BUDGET_S")
    if env_overall is not None:
        overall = env_overall
    elif optimize_budget_s is not None:
        overall = optimize_budget_s
    else:
        overall = DEFAULT_OPTIMIZE_BUDGET_S
    env_task = _env_seconds("VQCC_TASK_BUDGET_S")
    if env_task is not None:
        time_budget_s = env_task
    env_transform = _env_seconds("VQCC_TRANSFORM_BUDGET_S")
    if env_transform is not None:
        transform_budget_s = env_transform
    elif transform_budget_s is None:
        transform_budget_s = DEFAULT_TRANSFORM_BUDGET_S
    now = time.time()
    clock = state.get("optimize_clock")
    if not isinstance(clock, dict) or "deadline_epoch" not in clock:
        clock = {"deadline_epoch": now + float(overall), "overall_s": float(overall)}
        state["optimize_clock"] = clock
        _save(run_dir, state)
    remaining = max(0.0, float(clock["deadline_epoch"]) - now)
    share = task_budget_seconds(task, float(clock.get("overall_s") or overall))
    budget = min(share if time_budget_s is None else float(time_budget_s), remaining)
    transform_budget_s = min(float(transform_budget_s), budget)
    deadline = time.monotonic() + budget
    summary = _optimize_header(
        task,
        budget=budget,
        transform_budget_s=transform_budget_s,
        optimize_budget_s=float(clock.get("overall_s") or overall),
        memory_budget_bytes=memory_budget_bytes,
        window=window,
        max_candidates=max_candidates,
    )
    if state["mode"] != "competition":
        summary.update(
            status="skipped",
            circuit_written=False,
            reason=(
                "structural mode is not a verified baseline. "
                "No candidate was written."
            ),
        )
        _store_optimization(state, run_dir, task, summary)
        return _step("optimize", state, **summary)

    source = _task_circuit_path(state["tasks"].get(task) or {})
    synthetic = os.environ.get("VQCC_SYNTHETIC_CIRCUIT", "").strip()
    if source is None and synthetic and Path(synthetic).is_file():
        source = Path(synthetic)
    if source is None:
        summary.update(
            status="blocked",
            circuit_written=False,
            reason=(
                f"No baseline circuit is on disk for {task}. "
                "No candidate was written."
            ),
        )
        _store_optimization(state, run_dir, task, summary)
        return _step("optimize", state, **summary)

    state, run_dir = _ensure_authoritative_baseline(
        repo_root,
        runs_root,
        state,
        run_dir,
        task,
        deadline,
        verify_timeout_s,
    )
    verification = (state["tasks"].get(task) or {}).get("verification") or {}
    synthetic = os.environ.get("VQCC_SYNTHETIC_CIRCUIT", "").strip()
    drill = False
    authoritative = _report_cost_trusted(verification) and _salt_current(
        state, verification
    )
    if not authoritative:
        out_of_time = time.monotonic() + 1 >= deadline
        synthetic_path = Path(synthetic) if synthetic else None
        if synthetic_path is not None and synthetic_path.is_file() and not out_of_time:
            # Deadline drill only. The file is not a verifier pass, so nothing
            # it produces is retained (FR-004, FR-011).
            drill = True
            source = synthetic_path
        else:
            summary.update(
                status="timeout" if out_of_time else "blocked",
                circuit_written=False,
                baseline_verification_status=(
                    "unverified"
                    if verification.get("status") == "pass"
                    else verification.get("status")
                ),
                reason=(
                    "Time budget exhausted before an authoritative baseline pass. "
                    "No candidate was written."
                    if out_of_time
                    else (
                        "The baseline is not an authoritative verifier pass (FR-004, FR-011). "
                        "No candidate was written."
                    )
                ),
            )
            if out_of_time:
                _note_timeout(runs_root, run_dir, task)
            _store_optimization(state, run_dir, task, summary)
            return _step("optimize", state, **summary)

    if drill:
        baseline_cost = None
        best_cost = None
    else:
        baseline_cost = float(verification["parsed_cost"])
        best_cost = baseline_cost
    retained = source
    attempts: list[dict] = []
    written = 0
    accepted = 0
    if max_candidates == 0:
        attempts.append(
            {
                "status": "skipped",
                "reason": "max_candidates is 0. No candidate was written.",
                "proposal_retained": False,
            }
        )
    for index in range(max_candidates):
        remaining = deadline - time.monotonic()
        if remaining <= 1:
            _note_timeout(runs_root, run_dir, task)
            attempts.append(
                {
                    "status": "timeout",
                    "proposal_retained": False,
                    "reason": "time budget exhausted. No further candidate was written.",
                }
            )
            break
        proposal = _proposal_path(run_dir, task, index, retained)
        kind, rewrite = _supervise_transform(
            repo_root,
            runs_root,
            run_dir,
            task,
            Path(retained),
            proposal,
            window=window,
            memory_budget_bytes=memory_budget_bytes,
            deadline_epoch=float(state["optimize_clock"]["deadline_epoch"]),
            transform_budget_s=min(transform_budget_s, remaining),
        )
        if kind == "timeout":
            attempts.append(
                {
                    "status": "timeout",
                    "proposal_retained": False,
                    "reason": (
                        "time budget exhausted. The unmodified circuit for this task was kept."
                    ),
                    "structure_partial": _partial_structure(repo_root, runs_root, task),
                }
            )
            break
        if kind == "error" or rewrite is None:
            attempts.append(
                {
                    "status": "not_rewritten",
                    "proposal_retained": False,
                    "reason": f"{rewrite} The previous artifact was kept.",
                }
            )
            break
        if rewrite.profile:
            summary["structure"] = rewrite.profile
        if not rewrite.wrote or drill:
            _delete_path(proposal)
            attempts.append(
                {
                    "status": "unchanged",
                    "proposal_retained": False,
                    "reason": (
                        rewrite.reason
                        if not drill
                        else (
                            "Synthetic deadline drill. The rewrite was not retained: "
                            "there is no official verifier pass (FR-004, FR-011). "
                            + (rewrite.reason or "")
                        )
                    ),
                    "before": rewrite.before,
                    "after": rewrite.after,
                    "stats": rewrite.stats,
                    "structure": rewrite.profile,
                }
            )
            break
        written += 1
        remaining = deadline - time.monotonic()
        if remaining <= 1:
            _delete_path(proposal)
            written -= 1
            attempts.append(
                {
                    "status": "timeout",
                    "proposal_retained": False,
                    "reason": (
                        "time budget exhausted before the verifier. "
                        "The proposal was deleted and the previous artifact was kept."
                    ),
                }
            )
            break
        dataset = _dataset_for_verify(state)
        if not dataset.get("found"):
            _delete_path(proposal)
            written -= 1
            attempts.append(
                {
                    "status": "blocked",
                    "proposal_retained": False,
                    "reason": dataset.get("reason") or "official verifier scripts were not found",
                }
            )
            break
        timeout = _verify_timeout(task, remaining, verify_timeout_s)
        vreport = run_official_task(
            root=Path(dataset["root"]),
            task=task,
            artifact=proposal,
            seed=state.get("seed") or REFERENCE_SEED,
            salt=state.get("salt") or "",
            timeout_s=timeout,
            log_dir=run_dir / "official" / "proposals" / task,
        )
        kept = _score_improved(best_cost, vreport)
        attempt = {
            "proposal": str(proposal),
            "proposal_retained": False,
            "verifier_status": vreport.get("status"),
            "competition_verified": bool(vreport.get("competition_verified")),
            "cost_authoritative": bool(vreport.get("cost_authoritative")),
            "explicit_json_pass": vreport.get("explicit_json_pass") is True,
            "salt": vreport.get("salt"),
            "parsed_cost": vreport.get("parsed_cost"),
            "previous_cost": best_cost,
            "before": rewrite.before,
            "after": rewrite.after,
            "stats": rewrite.stats,
            "structure": rewrite.profile,
            "leaderboard_score": None,
        }
        if not kept:
            attempt["status"] = "rejected"
            attempt["reason"] = (
                "The verifier did not accept this proposal with a strictly lower score. "
                "The previous artifact remains the retained one (user story 2, FR-011)."
            )
            attempts.append(attempt)
            break
        _retain_candidate(state, task, proposal, vreport, rewrite)
        attempt["status"] = "accepted"
        attempt["proposal_retained"] = True
        attempt["reason"] = (
            "The verifier accepted this proposal and its score is lower. "
            "It replaces the retained artifact for this task only."
        )
        attempts.append(attempt)
        accepted += 1
        written_cost = float(vreport["parsed_cost"])
        best_cost = written_cost
        retained = proposal
        _save(run_dir, state)

    if accepted:
        status = "accepted"
    elif any(item.get("status") == "rejected" for item in attempts):
        status = "rejected"
    elif any(item.get("status") == "timeout" for item in attempts):
        status = "timeout"
    elif any(item.get("status") == "blocked" for item in attempts):
        status = "blocked"
    elif any(item.get("status") == "not_rewritten" for item in attempts):
        status = "not_rewritten"
    else:
        status = "unchanged"
    for item in attempts:
        if item.get("structure"):
            summary["structure"] = item["structure"]
        elif item.get("structure_partial"):
            summary["structure"] = item["structure_partial"]
    summary.update(
        status=status,
        circuit_written=accepted > 0,
        candidates_written=written,
        candidates_retained=accepted,
        baseline_cost=baseline_cost,
        retained_cost=best_cost,
        salt=state.get("salt") or "",
        attempts=attempts,
        reason=_optimize_reason(status),
    )
    _store_optimization(state, run_dir, task, summary)
    return _step("optimize", state, **summary)


def cost(
    repo_root: Path,
    runs_root: Path,
    aggregate: bool = False,
    refcosts: dict[str, float] | None = None,
) -> dict:
    state, run_dir = _load(repo_root, runs_root)
    reports = {}
    for task in TASKS:
        reports[task] = _cost_one(state, state["tasks"].get(task) or {})
    aggregate_report = _aggregate_report(aggregate, refcosts, reports)
    state["costs"] = {
        "tasks": reports,
        "aggregate": aggregate_report,
        "salt": state.get("salt") or "",
        "leaderboard_score": None,
    }
    state["leaderboard_score"] = None
    _save(run_dir, state)
    return _step("cost", state, **state["costs"])


def _aggregate_report(
    requested: bool,
    refcosts: dict[str, float] | None,
    reports: dict[str, dict],
) -> dict:
    """Hub geometric mean, only when asked, never stored as LB.

    Spec FR-008 is unresolved. FR-009 allows the expression on an explicit
    request and forbids the LB column. FR-016 keeps leaderboard_score null
    without a Kaggle leaderboard return. Refcosts are the caller's numbers.
    """

    base = {
        "requested": bool(requested),
        "computed": False,
        "unconfirmed": True,
        "source": "hub",
        "expression": "(prod refcost/cost) ** (1/3)",
        "leaderboard_score": None,
        "spec": "specs/001-noetl-pipeline/spec.md FR-008, FR-009, FR-016",
    }
    if not requested:
        base["gap"] = HUB_AGGREGATE_GAP
        base["note"] = "Aggregate was not requested. leaderboard_score stays null."
        return base
    authoritative = {}
    missing = []
    for task in TASKS:
        report = reports.get(task) or {}
        if report.get("cost_authoritative") and report.get("status") == "computed":
            authoritative[task] = float(report["value"])
        else:
            missing.append(task)
    supplied = dict(refcosts or {})
    missing_refs = [task for task in TASKS if task not in supplied]
    if missing or missing_refs:
        base["gap"] = HUB_AGGREGATE_GAP
        base["missing_authoritative_costs"] = missing
        base["missing_refcosts"] = missing_refs
        base["note"] = (
            "The hub mean was requested and was not computed. "
            "It needs three authoritative verifier scores and three caller-supplied "
            "refcosts. The spec does not define those refcosts."
        )
        return base
    try:
        computed = unconfirmed_hub_aggregate(
            {task: supplied[task] for task in FORMULA_TASKS},
            authoritative,
        )
    except FormulaError as exc:
        base["gap"] = HUB_AGGREGATE_GAP
        base["note"] = f"Hub mean was not computed: {exc}"
        return base
    computed["leaderboard_score"] = None
    return computed


def package(repo_root: Path, runs_root: Path) -> dict:
    from vqcc.packaging import PackageError, build_submission_zip

    state, run_dir = _load(repo_root, runs_root)
    reasons = []
    roles = []
    artifacts: dict[str, Path] = {}
    for task in TASKS:
        task_state = state["tasks"].get(task) or {}
        verification = task_state.get("verification") or {}
        if not _report_verified(verification):
            reasons.append(
                f"{task}: competition_verified is false or the report has no "
                f"explicit_json_pass; reverify "
                f"({verification.get('status') or 'not run'})"
            )
            continue
        if not _salt_current(state, verification):
            reasons.append(
                f"{task}: verified under salt {verification.get('salt') or ''!r}, "
                f"the run salt is {state.get('salt') or ''!r}; reverify"
            )
            continue
        if verification.get("evidence_class") == "fixture":
            reasons.append(f"{task}: fixture evidence cannot open the package gate")
            continue
        roles.append(verification.get("bundle_role"))
        raw = verification.get("artifact")
        if not raw:
            reasons.append(f"{task}: verified report has no artifact path")
            continue
        artifacts[task] = Path(raw)
    if reasons:
        report = {
            "status": "not_ready",
            "zip_written": False,
            "zip_path": None,
            "reasons": reasons,
            "bundle_roles": roles,
            "leaderboard_score": None,
            "note": (
                "Packaging stays closed until all three official verifier scripts "
                "report an explicit JSON PASS under the run salt on a non-fixture "
                "dataset. Exit 0 alone or a generic hook is not enough."
            ),
        }
    elif not state.get("package_when_verified"):
        report = {
            "status": "verified_not_packaged",
            "zip_written": False,
            "zip_path": None,
            "reasons": [],
            "bundle_roles": roles,
            "leaderboard_score": None,
            "note": (
                "Official verification passed. The zip was not written because "
                "package_when_verified is false. The reference dqi circuit is large."
            ),
        }
    else:
        output = run_dir / "submission.zip"
        try:
            built = build_submission_zip(
                invsqrt=artifacts["invsqrt"],
                dqi=artifacts["dqi"],
                dfthcsos_dir=artifacts["dfthcsos"],
                output=output,
            )
        except PackageError as exc:
            report = {
                "status": "not_ready",
                "zip_written": False,
                "zip_path": None,
                "reasons": [str(exc)],
                "bundle_roles": roles,
                "leaderboard_score": None,
            }
        else:
            distinct = sorted(set(roles))
            report = {
                "status": "packaged",
                "zip_written": True,
                "zip_path": built["output"],
                "entries": built["entries"],
                "bundle_roles": roles,
                "bundle_role": distinct[0] if len(distinct) == 1 else "mixed",
                "leaderboard_score": None,
                "disclaimer": built["disclaimer"],
                "note": (
                    "Zip of verifier-accepted files. Not a leaderboard score. "
                    "A reference bundle is not an optimized candidate."
                ),
            }
    state["package"] = report
    _save(run_dir, state)
    return _step("package", state, **report)


def record(repo_root: Path, runs_root: Path) -> dict:
    state, run_dir = _load(repo_root, runs_root)
    state["leaderboard_score"] = None
    state["experiment_log_written"] = False
    state["recorded_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    provenance = run_dir / "provenance.json"
    provenance.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _save(run_dir, state)
    # provenance.json and state.json stay as stored. The summary below does not:
    # runs written before explicit_json_pass, and passes under a salt other than
    # the run salt, must not read as verified.
    verified = {task: _task_verified(state, state["tasks"].get(task)) for task in TASKS}
    verification_status = (state.get("verification") or {}).get("status")
    if verification_status == "pass" and not all(verified.values()):
        verification_status = "blocked"
    # Stored costs speak only for the salt they were computed under. A report
    # saved without a salt counts as the empty salt.
    costs = state.get("costs") or {}
    cost_tasks = (costs.get("tasks") or {}) if _salt_current(state, costs) else {}
    reports = {
        task: (state["tasks"].get(task) or {}).get("verification") or {} for task in TASKS
    }
    package_status = (state.get("package") or {}).get("status")
    if package_status in {"packaged", "verified_not_packaged"} and not all(verified.values()):
        package_status = "unverified"
    summary = {
        "step": "record",
        "run_id": state["run_id"],
        "run_dir": str(run_dir),
        "provenance": str(provenance),
        "mode": state["mode"],
        "verification_status": verification_status,
        "package_status": package_status,
        "zip_written": bool((state.get("package") or {}).get("zip_written")),
        "experiment_log_written": False,
        "leaderboard_score": None,
        "tasks": {
            task: {
                "role": (state["tasks"].get(task) or {}).get("role"),
                "competition_verified": verified[task],
                "circuit_written": bool((state["tasks"].get(task) or {}).get("circuit_written")),
                "cost_authoritative": verified[task]
                and _report_cost_trusted(reports[task])
                and bool((cost_tasks.get(task) or {}).get("cost_authoritative")),
                "cost_parse": reports[task].get("cost_parse") if verified[task] else None,
                "parsed_cost": reports[task].get("parsed_cost") if verified[task] else None,
                "optimization": _strict_optimization(
                    state,
                    (state["tasks"].get(task) or {}).get("optimization"),
                    verified[task],
                ),
            }
            for task in TASKS
        },
    }
    return summary


def _write_structural_fixture(run_dir: Path, task: str) -> dict:
    km = _require_kickmix()
    text = STRUCTURAL_KMX[task]
    task_dir = run_dir / "structural" / task
    task_dir.mkdir(parents=True, exist_ok=True)
    kmx_path = task_dir / "fixture.kmx"
    kmb_path = task_dir / "fixture.kmb"
    circuit = km.Circuit(text)
    circuit.to_file(str(kmx_path), format="kmx")
    circuit.to_file(str(kmb_path), format="kmb")
    measurement = _measure(circuit)
    return {
        "role": "structural_fixture",
        "task": task,
        "circuit_written": True,
        "paths": {"kmx": str(kmx_path), "kmb": str(kmb_path)},
        "sha256": {"kmx": _sha256(kmx_path), "kmb": _sha256(kmb_path)},
        "measurement": measurement,
        "submission_ready": False,
        "note": (
            "Real kickmix circuit written for pipeline wiring. "
            "It is not a competition candidate and it was not verified."
        ),
    }


def _import_baseline(data_dir: Path, run_dir: Path, task: str) -> dict:
    found = _find_baseline(data_dir, task)
    if found is None:
        return {
            "role": "absent",
            "task": task,
            "circuit_written": False,
            "paths": None,
            "sha256": None,
            "measurement": None,
            "submission_ready": False,
            "searched": [str(data_dir / rel) for rel in BASELINE_RELATIVE[task]],
            "note": "No baseline file on disk. No circuit bytes were written.",
        }
    record = {
        "role": "imported_baseline",
        "task": task,
        "circuit_written": False,
        "copied": False,
        "submission_ready": False,
        "note": (
            "Existing file recorded by path and hash. It was not copied into git "
            "and it has not been verifier-accepted."
        ),
    }
    if found.is_file():
        record["paths"] = {"file": str(found)}
        record["sha256"] = {"file": _sha256(found)}
        record["measurement"] = _measure_file(found)
    else:
        files = sorted(path for path in found.rglob("*") if path.is_file())
        record["paths"] = {"directory": str(found)}
        record["sha256"] = {str(path.relative_to(found)): _sha256(path) for path in files}
        record["measurement"] = _measure_directory(found)
    record["run_dir"] = str(run_dir)
    return record


def _locate_dataset(data_dir: Path, repo_root: Path) -> dict:
    """Search data_dir, and the Kaggle mount only for the repo data directory.

    An explicit temporary directory must not fall through to a real mount.
    That would start the full official verifiers during unit tests.
    """

    primary = discover_dataset_root(explicit=data_dir, require=False)
    if primary.get("found"):
        return primary
    checked = list(primary.get("checked") or [])
    repo_data = (repo_root / "data").resolve()
    try:
        requested = data_dir.resolve()
    except OSError:
        requested = data_dir
    extras: list[Path] = []
    if requested == repo_data or not data_dir.exists():
        extras.append(
            Path("/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation")
        )
    env_root = os.environ.get("VQCC_DATA_ROOT")
    if env_root:
        extras.append(Path(env_root))
    for extra in extras:
        if extra.exists() and extra.resolve() == requested:
            continue
        if not extra.exists():
            checked.append(f"{extra} (absent)")
            continue
        found = discover_dataset_root(explicit=extra, require=False)
        checked.extend(found.get("checked") or [])
        if found.get("found"):
            found["checked"] = checked
            return found
    primary["checked"] = checked
    return primary


def _report_verified(verification: dict | None) -> bool:
    """Trust a stored/fresh verification report only with explicit_json_pass.

    Reports persisted before the salt/fail-closed fix carry only the legacy
    ``competition_verified`` boolean (set from exit 0). They must be
    reverified, so the strict marker is required as well.
    """

    verification = verification or {}
    return bool(
        verification.get("competition_verified")
        and verification.get("explicit_json_pass") is True
    )


def _report_cost_trusted(verification: dict | None) -> bool:
    verification = verification or {}
    return bool(
        _report_verified(verification) and verification.get("cost_authoritative")
    )


def _salt_current(state: dict, verification: dict) -> bool:
    """Scores are comparable only when they were produced under the run salt."""

    return (verification.get("salt") or "") == (state.get("salt") or "")


def _task_verified(state: dict, task_state: dict | None) -> bool:
    """Task flag and report pass the strict check, under the run salt."""

    task_state = task_state or {}
    verification = task_state.get("verification") or {}
    return bool(
        task_state.get("competition_verified")
        and _report_verified(verification)
        and _salt_current(state, verification)
    )


def _strict_optimization(
    state: dict, optimization: dict | None, task_verified: bool
) -> dict | None:
    """Copy of an optimization summary without stale or exit-0-only claims.

    ``accepted`` and ``retained_cost`` stand only while the task is verified,
    and ``accepted`` also needs its last accepted attempt to be an explicit
    pass under the run salt. ``baseline_cost`` and ``retained_cost`` are also
    dropped when the summary was written under another salt.
    """

    if not optimization:
        return optimization
    summary = dict(optimization)
    attempts = optimization.get("attempts") or []
    if "attempts" in optimization:
        summary["attempts"] = [
            item
            if "competition_verified" not in item
            or (item.get("explicit_json_pass") is True and _salt_current(state, item))
            else {**item, "competition_verified": False, "cost_authoritative": False}
            for item in attempts
        ]
    accepted = [item for item in attempts if item.get("status") == "accepted"]
    stale_accept = summary.get("status") == "accepted" and not (
        accepted
        and accepted[-1].get("explicit_json_pass") is True
        and _salt_current(state, accepted[-1])
    )
    if stale_accept or (not task_verified and summary.get("status") == "accepted"):
        summary.update(
            status="unverified",
            candidates_retained=0,
            reason=(
                "The stored acceptance is not an explicit verifier pass under "
                "the run salt. Reverify."
            ),
        )
    stale_salt = not _salt_current(state, optimization)
    if "retained_cost" in summary and (stale_accept or stale_salt or not task_verified):
        summary["retained_cost"] = None
    if "baseline_cost" in summary and stale_salt:
        summary["baseline_cost"] = None
    return summary


def _refresh_verification_summary(state: dict) -> None:
    verified_flags = [_task_verified(state, state["tasks"].get(name)) for name in TASKS]
    state["verification"] = {
        "status": "pass" if all(verified_flags) else "blocked",
        "competition_verified": all(verified_flags),
        "mock": False,
        "tasks": [state["tasks"].get(name, {}).get("verification") for name in TASKS],
        "leaderboard_score": None,
        "aggregate_score": None,
    }


def _optimize_header(
    task: str,
    *,
    budget: float,
    transform_budget_s: float,
    optimize_budget_s: float,
    memory_budget_bytes: int,
    window: int,
    max_candidates: int,
) -> dict:
    return {
        "task": task,
        "leaderboard_score": None,
        "lower_is_better": True,
        "comparison": "official verifier JSON score, strict less-than",
        "spec": (
            "specs/001-noetl-pipeline/spec.md User story 2 "
            "(acceptance scenarios 1 and 2), FR-001, FR-003, FR-004, FR-010, FR-011"
        ),
        "time_budget_s": budget,
        "transform_budget_s": transform_budget_s,
        "optimize_budget_s": optimize_budget_s,
        "memory_budget_bytes": memory_budget_bytes,
        "window": window,
        "max_candidates": max_candidates,
        "candidates_written": 0,
        "candidates_retained": 0,
    }


def _store_optimization(state: dict, run_dir: Path, task: str, summary: dict) -> None:
    task_state = state["tasks"].setdefault(
        task,
        {"role": "absent", "circuit_written": False, "competition_verified": False},
    )
    task_state["optimization"] = summary
    task_state["leaderboard_score"] = None
    state["tasks"][task] = task_state
    _save(run_dir, state)


def _ensure_authoritative_baseline(
    repo_root: Path,
    runs_root: Path,
    state: dict,
    run_dir: Path,
    task: str,
    deadline: float,
    verify_timeout_s: int | None,
) -> tuple[dict, Path]:
    verification = (state["tasks"].get(task) or {}).get("verification") or {}
    if _report_cost_trusted(verification) and _salt_current(state, verification):
        return state, run_dir
    remaining = deadline - time.monotonic()
    if remaining <= 1:
        return state, run_dir
    timeout = _verify_timeout(task, remaining, verify_timeout_s)
    verify_official(
        repo_root,
        runs_root,
        task,
        seed=state.get("seed") or REFERENCE_SEED,
        timeout_s=timeout,
    )
    return _load(repo_root, runs_root)


def _verify_timeout(task: str, remaining: float, requested: int | None) -> int:
    cap = max(1, int(remaining))
    if requested is None:
        return min(DEFAULT_TIMEOUT_S[task], cap)
    return min(int(requested), cap)


def _dataset_for_verify(state: dict) -> dict:
    dataset = (state.get("data") or {}).get("dataset")
    if dataset:
        return dataset
    dataset = _locate_dataset(Path(state["data_dir"]), Path(state["repo_root"]))
    state.setdefault("data", {})["dataset"] = dataset
    return dataset


def _task_circuit_path(task_state: dict) -> Path | None:
    if task_state.get("role") not in {"imported_baseline", "retained_candidate"}:
        return None
    paths = task_state.get("paths") or {}
    for key in ("file", "directory", "kmb", "kmx"):
        if paths.get(key):
            path = Path(paths[key])
            if path.exists():
                return path
    return None


def _proposal_path(run_dir: Path, task: str, index: int, source: Path) -> Path:
    """Path for a candidate. The directory is created only if a file is written."""

    root = run_dir / "proposals" / task
    if source.is_dir():
        return root / f"candidate-{index}"
    return root / f"candidate-{index}{source.suffix}"


def _score_improved(previous: float, report: dict) -> bool:
    if not _report_cost_trusted(report):
        return False
    new = report.get("parsed_cost")
    if isinstance(new, bool) or not isinstance(new, (int, float)):
        return False
    if not math.isfinite(previous) or not math.isfinite(float(new)):
        return False
    if previous <= 0 or float(new) <= 0:
        return False
    return float(new) < previous


def _retain_candidate(state: dict, task: str, proposal: Path, report: dict, rewrite) -> None:
    """Point this task at a verifier-accepted cheaper circuit. Other tasks stay put."""

    task_state = state["tasks"].setdefault(task, {})
    if proposal.is_dir():
        files = sorted(path for path in proposal.rglob("*") if path.is_file())
        paths = {"directory": str(proposal)}
        sha = {str(path.relative_to(proposal)): _sha256(path) for path in files}
    else:
        paths = {"file": str(proposal)}
        sha = {"file": _sha256(proposal)}
    task_state["role"] = "retained_candidate"
    task_state["paths"] = paths
    task_state["sha256"] = sha
    task_state["circuit_written"] = True
    task_state["copied"] = False
    task_state["submission_ready"] = False
    task_state["leaderboard_score"] = None
    task_state["measurement"] = {
        "status": "proxy",
        "note": (
            "Local gate-count proxy of the retained candidate. "
            "The task cost is the verifier JSON score, not this proxy."
        ),
        "before": rewrite.before,
        "after": rewrite.after,
    }
    task_state["verification"] = report
    task_state["competition_verified"] = True
    task_state["note"] = (
        "Verifier-accepted candidate with a lower official score than the previous artifact. "
        "Other tasks were not modified. leaderboard_score stays null."
    )
    state["tasks"][task] = task_state
    _refresh_verification_summary(state)


def _delete_path(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.is_file():
        path.unlink()
    partial = Path(str(path) + ".partial")
    if partial.is_file():
        partial.unlink()
    if partial.is_dir():
        shutil.rmtree(partial)


def _partial_structure(repo_root: Path, runs_root: Path, task: str):
    try:
        state, _run_dir = _load(repo_root, runs_root)
    except PipelineError:
        return None
    optimization = (state["tasks"].get(task) or {}).get("optimization") or {}
    return optimization.get("structure_partial")


def mark_timeout(repo_root: Path, runs_root: Path, task: str) -> dict:
    """Record a hard kill when the shell ``timeout`` stopped the optimize step."""

    if task not in TASKS:
        raise PipelineError(f"unknown task {task}")
    state, run_dir = _load(repo_root, runs_root)
    task_state = state["tasks"].setdefault(
        task,
        {"role": "absent", "circuit_written": False, "competition_verified": False},
    )
    optimization = dict(task_state.get("optimization") or {})
    if optimization.get("status") not in {"accepted", "rejected", "unchanged", "timeout", "skipped"}:
        optimization["status"] = "timeout"
        optimization["circuit_written"] = False
        optimization["leaderboard_score"] = None
        optimization["task"] = task
        optimization["reason"] = (
            "The optimize step was killed at its deadline. The previous artifact was kept."
        )
        task_state["optimization"] = optimization
        state["tasks"][task] = task_state
        _save(run_dir, state)
        paths = _optimize_paths(runs_root, run_dir, task)
        _append_progress(
            [paths["task_log"], paths["progress_log"]],
            _timeout_line(task, "timeout"),
        )
    else:
        optimization = task_state.get("optimization") or optimization
    return _step("optimize", state, **optimization)


def _optimize_reason(status: str) -> str:
    reasons = {
        "accepted": (
            "At least one proposal passed the official verifier with a strictly lower score "
            "and replaced this task's retained artifact."
        ),
        "rejected": (
            "A proposal was built and the verifier did not accept it with a lower score. "
            "The previous artifact is still retained."
        ),
        "unchanged": (
            "The rewrite did not lower the charged gate weight or the qubit count. "
            "No candidate was written."
        ),
        "timeout": (
            "The time budget killed this task. The previous artifact was kept "
            "and later pipeline steps still run."
        ),
        "budget": "The time budget stopped the loop before a candidate could be retained.",
        "blocked": "Optimization did not run to a retained candidate.",
        "not_rewritten": "The circuit could not be rewritten. The previous artifact was kept.",
    }
    return reasons.get(status, status)


def _candidate_artifact(state: dict, task: str) -> Path | None:
    """Use the retained circuit when one was recorded. Otherwise the sample."""

    return _task_circuit_path(state["tasks"].get(task) or {})


def _cost_one(state: dict, artifact: dict) -> dict:
    verification = artifact.get("verification") or {}
    salt_current = _salt_current(state, verification)
    if (
        _report_cost_trusted(verification)
        and salt_current
        and verification.get("parsed_cost") is not None
    ):
        return {
            "role": artifact.get("role"),
            "leaderboard_score": None,
            "competition_cost": True,
            "cost_authoritative": True,
            "status": "computed",
            "source": "official verifier JSON field score",
            "formula_source": "verifier",
            "expression": (
                "stdout JSON score; FR-004 says the competition verifier "
                "overrides the hub and the paper"
            ),
            "inputs": dict(verification.get("score_inputs") or {}),
            "value": float(verification["parsed_cost"]),
            "cost_parse": verification.get("cost_parse"),
            "verifier_status": verification.get("verifier_status"),
            "unconfirmed": False,
            "note": (
                "Task cost is the official verifier's JSON score. "
                "FR-006 and FR-007 are resolved; the score is copied, and the OFFICIAL formulas are only a cross-check (scripts/crosscheck_verifier_json.py). "
                "This number is not a leaderboard score."
            ),
        }
    measurement = artifact.get("measurement") or None
    base = {
        "role": artifact.get("role"),
        "leaderboard_score": None,
        "competition_cost": False,
        "cost_authoritative": False,
    }
    if verification and verification.get("cost_parse") not in {None, "unparsed"}:
        base["ignored_cost_parse"] = verification.get("cost_parse")
        base["ignored_reason"] = (
            "A verifier stdout parse that is not cost_authoritative "
            "is not used as the task cost."
            if salt_current
            else (
                f"Verified under salt {verification.get('salt') or ''!r}, the run salt "
                f"is {state.get('salt') or ''!r}. Reverify."
            )
        )
    if not measurement or measurement.get("status") != "measured":
        base["status"] = "not_computed"
        base["reason"] = "no kickmix measurement for this artifact"
        return base
    task = artifact.get("task")
    qubits = measurement["qubits"]
    toffoli = measurement["toffoli_like"]
    t_like = measurement["t_like"]
    if task == "invsqrt":
        value = invsqrt_cost(qubits, toffoli, t_like)
        base.update(
            {
                "status": "computed",
                "source": "hub and paper agree on Q*(Toffoli+T/4)",
                "formula_source": FormulaSource.PAPER.value,
                "expression": "Q*(toffoli_like + t_like/4)",
                "inputs": {
                    "qubits": qubits,
                    "toffoli_like": toffoli,
                    "t_like": t_like,
                    "measurement": "kickmix.Circuit.operation_statistics",
                },
                "rotation_pricing": (
                    "not applied; paper Z_POW analytical pricing needs the "
                    "per-rotation phase-error margin, which this measurement does not include"
                ),
                "value": value,
                "unconfirmed": False,
                "note": "Formula evaluation of this file's kickmix counts. Not a leaderboard score.",
            }
        )
        return base
    if task == "dqi":
        base.update(
            {
                "status": "not_computed",
                "reason": (
                    "dqi cost needs an epsilon-plus from the verifier. "
                    "None was supplied. The official R (FR-006) needs the verifier's effective_error_rate. "
                    "Measured counts are recorded and were not turned into R(eps)."
                ),
                "inputs": {
                    "qubits": qubits,
                    "toffoli_like": toffoli,
                    "t_like": t_like,
                },
                "paper_expression_not_applied": "ln2 / (-ln(1/2 + 2*sqrt(eps))) * Q^2 * Toffoli",
                "hub_expression_not_applied": "unconfirmed hub rendering of R(eps)",
            }
        )
        return base
    notes = dfthcsos_constraint_notes(qubits=qubits)
    base.update(
        {
            "status": "not_computed",
            "reason": (
                "dfthcsos cost needs operator-supplied E_gap, Lambda, T_tot, and Q_tot. "
                "The official lambda_eff (FR-007) is the square-root form. "
                "The qubit cap below uses the measured kickmix qubit count of this file only."
            ),
            "inputs": {"qubits": qubits, "toffoli_like": toffoli, "t_like": t_like},
            "constraint_notes": notes,
            "published_constraints": {
                "qubit_cap": QUBIT_CAP,
                "frobenius_tolerance_ha": FROBENIUS_TOLERANCE_HA,
                "lambda_floor_ha_strict": LAMBDA_FLOOR_HA,
                "e_gap_floor_ha_strict": E_GAP_FLOOR_HA,
                "source": "hub numbers; paper states the Lambda and E_gap inequalities",
            },
        }
    )
    return base


def _measure_file(path: Path) -> dict | None:
    if path.suffix.lower() not in {".kmb", ".kmx"}:
        return {"status": "not_a_kickmix_circuit", "path": str(path)}
    km = _import_kickmix()
    if km is None:
        return {
            "status": "kickmix_unavailable",
            "path": str(path),
            "reason": f"kickmix {KICKMIX_TESTED_VERSION} is not installed",
        }
    circuit = km.Circuit.from_file(str(path))
    measured = _measure(circuit)
    measured["path"] = str(path)
    return measured


def _measure_directory(directory: Path) -> dict:
    circuits = [
        path
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.suffix.lower() in {".kmb", ".kmx"}
    ]
    return {
        "status": "directory",
        "circuit_files": [str(path) for path in circuits],
        "circuits": [_measure_file(path) for path in circuits],
    }


def _measure(circuit) -> dict:
    stats = circuit.operation_statistics()
    return {
        "status": "measured",
        "tool": "kickmix.Circuit.operation_statistics",
        "kickmix_version": _kickmix_version(),
        "qubits": int(circuit.num_qubits),
        "bits": int(circuit.num_bits),
        "instructions": _stat_int(stats, "num_instructions"),
        "toffoli_like": _stat_int(stats, "num_toffoli_like"),
        "t_like": _stat_int(stats, "num_t_like"),
    }


def _stat_int(stats, name: str) -> int:
    value = getattr(stats, name)
    if callable(value):
        value = value()
    return int(value)


def _find_baseline(data_dir: Path, task: str) -> Path | None:
    for relative in BASELINE_RELATIVE[task]:
        candidate = data_dir / relative
        if candidate.exists():
            return candidate
    return None


def _require_kickmix():
    module = _import_kickmix()
    if module is None:
        raise PipelineError(
            f"structural mode needs kickmix=={KICKMIX_TESTED_VERSION}. "
            "It is a public Apache-2.0 package. No fixture bytes were written."
        )
    return module


def _import_kickmix():
    try:
        import kickmix
    except ImportError:
        return None
    return kickmix


def _kickmix_status() -> dict:
    module = _import_kickmix()
    if module is None:
        return {"available": False, "version": None}
    return {"available": True, "version": _kickmix_version()}


def _kickmix_version() -> str | None:
    try:
        from importlib.metadata import version
    except ImportError:
        return None
    try:
        return version("kickmix")
    except Exception:
        return None


def _noetl_version() -> str | None:
    try:
        import noetl
    except ImportError:
        return None
    return getattr(noetl, "__version__", None)


def _load(repo_root: Path, runs_root: Path) -> tuple[dict, Path]:
    runs_root = _abs(repo_root.resolve(), runs_root)
    pointer_path = runs_root / "active.json"
    if not pointer_path.is_file():
        raise PipelineError(f"no active run at {pointer_path}. Run prepare first.")
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    run_dir = Path(pointer["run_dir"])
    state_path = run_dir / "state.json"
    if not state_path.is_file():
        raise PipelineError(f"run state missing: {state_path}")
    return json.loads(state_path.read_text(encoding="utf-8")), run_dir


def _save(run_dir: Path, state: dict) -> None:
    """Replace state.json atomically so a kill keeps the previous document."""

    target = run_dir / "state.json"
    temporary = run_dir / "state.json.tmp"
    temporary.write_text(
        json.dumps(state, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, target)


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _step(name: str, state: dict, **payload) -> dict:
    body = {
        "step": name,
        "run_id": state["run_id"],
        "mode": state["mode"],
        "leaderboard_score": None,
    }
    body.update(payload)
    return body


def _abs(repo_root: Path, path: Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return (repo_root / path).resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
