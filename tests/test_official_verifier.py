"""Contract tests for the official verifier adapter. Not a Kaggle dataset run."""

from __future__ import annotations

import json
import stat
import sys
import textwrap
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vqcc.official_verifier import (
    FIXTURE_MARKER,
    OFFICIAL_SCRIPTS,
    VerifierError,
    discover_dataset_root,
    run_official_task,
)
from vqcc.packaging import REQUIRED_NPZ_KEYS
from vqcc.pipeline import main as pipeline_main


_PASS_STUB = "#!/bin/sh\necho '{\"status\": \"PASS\", \"score\": 3}'\n"


def _script(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def _official_tree(root: Path, body: str, fixture: bool) -> None:
    for relative in OFFICIAL_SCRIPTS.values():
        _script(root / relative, body)
    (root / "sample_submission").mkdir(parents=True)
    (root / "sample_submission" / "invsqrt.kmb").write_bytes(b"inv")
    (root / "sample_submission" / "dqi.kmb").write_bytes(b"dqi")
    df = root / "sample_submission" / "dfthcsos"
    df.mkdir()
    # The real sample ships angle_k_N.kmb (issue #7).
    (df / "angle_k_0.kmb").write_bytes(b"angle")
    with zipfile.ZipFile(df / "submission.npz", "w") as archive:
        for key in REQUIRED_NPZ_KEYS:
            archive.writestr(f"{key}.npy", b"not-a-real-array")
    if fixture:
        (root / FIXTURE_MARKER).write_text("fixture\n", encoding="utf-8")


class DiscoveryTests(unittest.TestCase):
    def test_nested_mount_and_explicit_miss(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            nested = (
                base
                / "kaggle"
                / "input"
                / "competitions"
                / "google-verifiable-quantum-circuit-compilation"
            )
            _official_tree(nested, "#!/bin/sh\nexit 0\n", fixture=True)
            found = discover_dataset_root(explicit=base / "kaggle", require=True)
            self.assertEqual(Path(found["root"]), nested.resolve())
            self.assertEqual(found["evidence_class"], "fixture")
            empty = base / "empty"
            empty.mkdir()
            with self.assertRaises(VerifierError) as caught:
                discover_dataset_root(explicit=empty, require=True)
            self.assertIn("verify_submission_invsqrt.py", str(caught.exception))

    def test_wrong_script_name_is_not_a_root(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            hook = root / "verifiers" / "invsqrt" / "verify"
            _script(hook, "#!/bin/sh\nexit 0\n")
            found = discover_dataset_root(explicit=root, require=False)
            self.assertFalse(found["found"])
            self.assertIn("verifiers/dqi/verify_submission_dqi.py", found["missing"])


class InvocationTests(unittest.TestCase):
    def test_fixture_exit_zero_is_not_competition_verified(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _official_tree(
                root,
                textwrap.dedent(
                    """\
                    #!/bin/sh
                    echo "cost: 1.25"
                    echo "$@"
                    """
                ),
                fixture=True,
            )
            log = root / "logs"
            report = run_official_task(
                root=root,
                task="invsqrt",
                timeout_s=10,
                log_dir=log,
                python="sh",
            )
            # python="sh" would try to execute the python path wrongly.
            # The script is a shell script. Use the script's shebang via python
            # only when the command is the interpreter. Re-run with python3 -c no.
            self.assertEqual(report["command"][0], "sh")
            self.assertTrue(report["command"][1].endswith("verify_submission_invsqrt.py"))
            self.assertTrue(report["command"][2].endswith("invsqrt.kmb"))
            self.assertEqual(report["command"][3:], [])
            self.assertEqual(report["official_exit_pass"], True)
            self.assertFalse(report["competition_verified"])
            self.assertEqual(report["parsed_cost"], 1.25)
            self.assertFalse(report["cost_authoritative"])
            self.assertIsNone(report["leaderboard_score"])
            self.assertEqual(report["bundle_role"], "reference")

    def test_local_tree_explicit_json_pass_is_verified(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _official_tree(root, _PASS_STUB, fixture=False)
            report = run_official_task(root=root, task="dfthcsos", timeout_s=10, python="sh")
            self.assertTrue(report["competition_verified"], report)
            self.assertEqual(report["status"], "pass")
            self.assertEqual(report["parsed_cost"], 3.0)
            self.assertTrue(report["cost_authoritative"])
            self.assertIsNone(report["aggregate_score"])
            self.assertFalse(report["executed_by_this_repository_on_the_kaggle_dataset"])

    def test_command_uses_salt_never_seed(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _official_tree(root, _PASS_STUB, fixture=False)
            salted = run_official_task(
                root=root, task="dqi", salt="abc", timeout_s=10, python="sh"
            )
            self.assertEqual(salted["command"][3:], ["--salt=abc"])
            self.assertEqual(salted["salt"], "abc")
            dashed = run_official_task(
                root=root, task="dqi", salt="-s1", timeout_s=10, python="sh"
            )
            self.assertEqual(dashed["command"][3:], ["--salt=-s1"])
            for salt in ("", None):
                kwargs = {} if salt is None else {"salt": salt}
                plain = run_official_task(
                    root=root, task="dqi", timeout_s=10, python="sh", **kwargs
                )
                self.assertEqual(len(plain["command"]), 3)
                self.assertEqual(plain["command"][3:], [])
            # The legacy notebook seed is recorded but never forwarded.
            legacy = run_official_task(
                root=root, task="dqi", seed="20261108", timeout_s=10, python="sh"
            )
            self.assertEqual(len(legacy["command"]), 3)
            self.assertNotIn("--seed", legacy["command"])
            self.assertEqual(legacy["salt"], "")
            self.assertEqual(legacy["seed"], "20261108")
            self.assertFalse(legacy["seed_forwarded"])

    def test_ambiguous_or_missing_pass_stays_unverified(self) -> None:
        import tempfile

        pass_doc = '{"status": "PASS", "score": 3}'
        cases = {
            "no_output": "exit 0",
            "bare_cost": "echo 'cost: 2'",
            "bare_score": "echo 'score: 3'",
            "malformed_json": "echo '{\"status\": \"PASS\", \"score\": 3'",
            "missing_status": "echo '{\"score\": 3}'",
            "two_json_docs": f"echo '{pass_doc}'; echo '{pass_doc}'",
            "preamble_then_json": f"echo hello; echo '{pass_doc}'",
            "json_fail": "echo '{\"status\": \"FAIL\", \"score\": 3}'",
            "pass_zero_score": "echo '{\"status\": \"PASS\", \"score\": 0}'",
            "json_array": f"echo '[{pass_doc}]'",
            "nonzero_exit": f"echo '{pass_doc}'; exit 3",
        }
        for name, body in cases.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _official_tree(root, "#!/bin/sh\n" + body + "\n", fixture=False)
                report = run_official_task(
                    root=root, task="invsqrt", timeout_s=10, python="sh"
                )
                self.assertFalse(report["competition_verified"], report)
                self.assertNotEqual(report["status"], "pass")

    def test_fixture_json_pass_is_not_verified(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _official_tree(root, _PASS_STUB, fixture=True)
            report = run_official_task(root=root, task="invsqrt", timeout_s=10, python="sh")
            self.assertFalse(report["competition_verified"])
            self.assertEqual(report["status"], "fixture_exit_ok")

    def test_timeout_does_not_verify(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _official_tree(root, "#!/bin/sh\nsleep 30\n", fixture=False)
            report = run_official_task(
                root=root,
                task="dqi",
                timeout_s=1,
                python="sh",
            )
            self.assertEqual(report["status"], "timeout")
            self.assertFalse(report["competition_verified"])

    def test_pipeline_packages_only_after_three_non_fixture_passes(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            runs = Path(tmp) / "runs"
            _official_tree(
                root,
                textwrap.dedent(
                    """\
                    import json, sys
                    print(json.dumps({"status": "PASS", "score": 2}))
                    sys.exit(0)
                    """
                ),
                fixture=False,
            )
            self.assertEqual(
                pipeline_main(
                    [
                        "prepare",
                        "--mode",
                        "competition",
                        "--repo-root",
                        str(ROOT),
                        "--runs-root",
                        str(runs),
                        "--data-dir",
                        str(root),
                        "--package-when-verified",
                        "--seed",
                        "20261108",
                    ]
                ),
                0,
            )
            for task in ("invsqrt", "dqi", "dfthcsos"):
                payload = _cli(
                    [
                        "verify-official",
                        "--task",
                        task,
                        "--timeout",
                        "10",
                        "--repo-root",
                        str(ROOT),
                        "--runs-root",
                        str(runs),
                    ]
                )
                self.assertTrue(payload["competition_verified"], payload)
                self.assertEqual(payload["command"][3:], [])
            packaged = _cli(
                ["package", "--repo-root", str(ROOT), "--runs-root", str(runs)]
            )
            self.assertTrue(packaged["zip_written"], packaged)
            self.assertIsNone(packaged["leaderboard_score"])
            self.assertEqual(packaged["bundle_role"], "reference")

class StrictPassTests(unittest.TestCase):
    def _run(self, stdout_script: str):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _official_tree(root, stdout_script, fixture=False)
            return run_official_task(root=root, task="dqi", timeout_s=10, python="sh")

    def test_lowercase_pass_is_not_verified_or_authoritative(self) -> None:
        report = self._run("#!/bin/sh\necho '{\"status\": \"pass\", \"score\": 3}'\n")
        self.assertFalse(report["explicit_json_pass"], report)
        self.assertFalse(report["competition_verified"], report)
        self.assertFalse(report["cost_authoritative"], report)

    def test_preamble_before_json_is_not_authoritative(self) -> None:
        report = self._run(
            "#!/bin/sh\necho hello\necho '{\"status\":\"PASS\",\"score\":3}'\n"
        )
        self.assertFalse(report["competition_verified"], report)
        self.assertFalse(report["cost_authoritative"], report)

    def test_trailing_log_line_is_not_authoritative(self) -> None:
        report = self._run(
            "#!/bin/sh\necho '{\"status\":\"PASS\",\"score\":3}'\necho done\n"
        )
        self.assertFalse(report["competition_verified"], report)
        self.assertFalse(report["cost_authoritative"], report)

    def test_bom_prefixed_json_is_not_authoritative(self) -> None:
        report = self._run(
            "#!/bin/sh\nprintf '\\357\\273\\277{\"status\":\"PASS\",\"score\":3}\\n'\n"
        )
        self.assertFalse(report["competition_verified"], report)
        self.assertFalse(report["cost_authoritative"], report)

    def test_exact_pass_is_verified_and_authoritative(self) -> None:
        report = self._run(_PASS_STUB)
        self.assertTrue(report["explicit_json_pass"], report)
        self.assertTrue(report["competition_verified"], report)
        self.assertTrue(report["cost_authoritative"], report)


class SaltCliAndLegacyGateTests(unittest.TestCase):
    _PY_PASS = 'import json, sys\nprint(json.dumps({"status": "PASS", "score": 2}))\n'

    def _prepare(self, tmp: str, body: str):
        root = Path(tmp) / "dataset"
        runs = Path(tmp) / "runs"
        _official_tree(root, body, fixture=False)
        argv = [
            "prepare", "--mode", "competition", "--repo-root", str(ROOT),
            "--runs-root", str(runs), "--data-dir", str(root),
        ]
        self.assertEqual(pipeline_main(argv), 0)
        return root, runs

    def test_salt_reaches_the_command_and_seed_does_not(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            _root, runs = self._prepare(tmp, self._PY_PASS)
            base = ["--repo-root", str(ROOT), "--runs-root", str(runs)]
            salted = _cli(
                ["verify-official", "--task", "dqi", "--timeout", "10",
                 "--salt", "s1", "--seed", "20261108", *base]
            )
            self.assertEqual(salted["command"][3:], ["--salt=s1"])
            self.assertNotIn("--seed", salted["command"])
            self.assertEqual(salted["seed"], "20261108")
            plain = _cli(
                ["verify-official", "--task", "dqi", "--timeout", "10",
                 "--seed", "20261108", "--salt", "", *base]
            )
            self.assertEqual(plain["command"][3:], [])
            # Salt also threads through the all-tasks verify subcommand.
            import vqcc.pipeline as pl

            captured = {}
            original = pl.verify
            pl.verify = lambda repo, runs_, salt=None, **kw: captured.update(salt=salt) or {}
            try:
                pl.main(["verify", "--salt", "s2", *base])
            finally:
                pl.verify = original
            self.assertEqual(captured["salt"], "s2")

    def test_legacy_verified_report_without_explicit_pass_fails_package_gate(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            _root, runs = self._prepare(tmp, self._PY_PASS)
            base = ["--repo-root", str(ROOT), "--runs-root", str(runs)]
            for task in ("invsqrt", "dqi", "dfthcsos"):
                _cli(["verify-official", "--task", task, "--timeout", "10", *base])
            state_files = list(runs.glob("*/state.json"))
            self.assertEqual(len(state_files), 1)
            state = json.loads(state_files[0].read_text(encoding="utf-8"))
            state["package_when_verified"] = True
            for task_state in state["tasks"].values():
                # Simulate a pre-fix report: verified from exit 0 only.
                task_state["verification"].pop("explicit_json_pass")
                self.assertTrue(task_state["verification"]["competition_verified"])
            state_files[0].write_text(json.dumps(state), encoding="utf-8")
            packaged = _cli(["package", *base])
            self.assertFalse(packaged["zip_written"], packaged)
            self.assertEqual(packaged["status"], "not_ready")
            self.assertTrue(any("explicit_json_pass" in r for r in packaged["reasons"]))

    def test_legacy_report_is_not_a_computed_cost(self) -> None:
        from vqcc.orchestrator import _cost_one

        legacy = {
            "competition_verified": True,
            "cost_authoritative": True,
            "parsed_cost": 3.0,
            "cost_parse": "json_score",
        }
        self.assertFalse(_cost_one({}, {"role": "x", "verification": legacy})["cost_authoritative"])
        legacy["explicit_json_pass"] = True
        self.assertTrue(_cost_one({}, {"role": "x", "verification": legacy})["cost_authoritative"])


class SaltPersistenceAndRecordTests(unittest.TestCase):
    # Passes every call, appends its extra argv to argv.log beside the dataset,
    # and scores proposals below the baseline.
    _RECORDING = textwrap.dedent(
        """\
        import json, sys
        from pathlib import Path
        log = Path(__file__).resolve().parents[2].parent / "argv.log"
        proposal = "proposals" in sys.argv[1]
        with log.open("a") as handle:
            handle.write(json.dumps([proposal, sys.argv[2:]]) + "\\n")
        print(json.dumps({"status": "PASS", "score": 40 if proposal else 100}))
        """
    )

    def _start(self, tmp: str):
        root = Path(tmp) / "dataset"
        runs = Path(tmp) / "runs"
        _official_tree(root, self._RECORDING, fixture=False)
        base = ["--repo-root", str(ROOT), "--runs-root", str(runs)]
        _cli(["prepare", "--mode", "competition", "--data-dir", str(root), *base])
        return runs, base

    @staticmethod
    def _state(runs: Path) -> tuple[Path, dict]:
        (path,) = runs.glob("*/state.json")
        return path, json.loads(path.read_text(encoding="utf-8"))

    def test_optimize_forwards_the_stored_salt(self) -> None:
        import tempfile

        try:
            import kickmix
        except ImportError:
            self.skipTest("kickmix is not installed")
        with tempfile.TemporaryDirectory() as tmp:
            runs, base = self._start(tmp)
            source = Path(tmp) / "dataset" / "sample_submission" / "invsqrt.kmb"
            kickmix.Circuit("X q0\nX q5\nX q5\n").to_file(str(source), format="kmb")
            _cli(["adapt", "--task", "invsqrt", *base])
            verify = ["verify-official", "--task", "invsqrt", "--timeout", "10", *base]
            # Baseline report at the empty salt, then the run salt moves to s1.
            _cli(verify)
            _cli(["verify-official", "--task", "dqi", "--timeout", "10", "--salt", "s1", *base])
            self.assertEqual(self._state(runs)[1]["salt"], "s1")
            log = Path(tmp) / "argv.log"
            log.unlink()
            outcome = _cli(
                ["optimize", "--task", "invsqrt", "--time-budget-s", "30",
                 "--verify-timeout", "10", *base]
            )
            self.assertEqual(outcome["status"], "accepted", outcome)
            self.assertEqual(outcome["salt"], "s1")
            calls = [json.loads(line) for line in log.read_text().splitlines()]
            # The stale baseline is reverified, then the proposal; both salted.
            self.assertEqual(
                calls, [[False, ["--salt=s1"]], [True, ["--salt=s1"]]]
            )
            # Omitted keeps the stored salt; an explicit empty one replaces it.
            self.assertEqual(_cli(verify)["command"][3:], ["--salt=s1"])
            self.assertEqual(_cli([*verify, "--salt", ""])["command"][3:], [])
            self.assertEqual(self._state(runs)[1]["salt"], "")

    def test_package_and_record_require_the_run_salt(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            runs, base = self._start(tmp)
            _cli(["verify", *base])
            path, state = self._state(runs)
            state["package_when_verified"] = True
            state["tasks"]["invsqrt"]["optimization"] = {
                "status": "accepted",
                "retained_cost": 100.0,
                "candidates_retained": 1,
                "attempts": [
                    {"status": "accepted", "competition_verified": True,
                     "cost_authoritative": True, "explicit_json_pass": True, "salt": ""}
                ],
            }
            path.write_text(json.dumps(state), encoding="utf-8")
            fresh = _cli(["record", *base])["tasks"]["invsqrt"]["optimization"]
            self.assertEqual((fresh["status"], fresh["retained_cost"]), ("accepted", 100.0))
            # One task moves the run salt; the other two passes are now stale.
            _cli(["verify-official", "--task", "dqi", "--timeout", "10", "--salt", "s1", *base])
            packaged = _cli(["package", *base])
            self.assertFalse(packaged["zip_written"], packaged)
            self.assertEqual(
                [reason.split(":")[0] for reason in packaged["reasons"]],
                ["invsqrt", "dfthcsos"],
            )
            self.assertTrue(all("run salt is 's1'" in r for r in packaged["reasons"]))
            recorded = _cli(["record", *base])
            self.assertEqual(recorded["verification_status"], "blocked")
            self.assertTrue(recorded["tasks"]["dqi"]["competition_verified"])
            self.assertFalse(recorded["tasks"]["invsqrt"]["competition_verified"])
            summary = recorded["tasks"]["invsqrt"]["optimization"]
            self.assertEqual(summary["status"], "unverified")
            self.assertIsNone(summary["retained_cost"])
            self.assertFalse(summary["attempts"][0]["competition_verified"])

    def test_cost_and_aggregate_never_mix_salts(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            runs, base = self._start(tmp)
            _cli(["verify", *base])
            cost = ["cost", "--aggregate", "--ref-invsqrt", "100", "--ref-dqi", "100",
                    "--ref-dfthcsos", "100", *base]
            fresh = _cli(cost)
            self.assertTrue(fresh["aggregate"]["computed"], fresh["aggregate"])
            # Reverifying one task moves the run salt; the other two are stale.
            _cli(["verify-official", "--task", "dqi", "--timeout", "10", "--salt", "s1", *base])
            mixed = _cli(cost)
            self.assertTrue(mixed["tasks"]["dqi"]["cost_authoritative"])
            for task in ("invsqrt", "dfthcsos"):
                report = mixed["tasks"][task]
                self.assertFalse(report["cost_authoritative"], report)
                self.assertFalse(report["competition_cost"], report)
                self.assertNotEqual(report.get("value"), 100.0, report)
                self.assertIn("run salt is 's1'", report["ignored_reason"])
            self.assertFalse(mixed["aggregate"]["computed"])
            self.assertEqual(
                mixed["aggregate"]["missing_authoritative_costs"],
                ["invsqrt", "dfthcsos"],
            )

    def test_record_drops_costs_from_an_old_salt(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            runs, base = self._start(tmp)
            _cli(["verify", *base])
            path, state = self._state(runs)
            for status in ("rejected", "unchanged"):
                state["tasks"]["invsqrt"]["optimization"] = {
                    "status": status, "salt": "", "baseline_cost": 100.0,
                    "retained_cost": 100.0,
                }
                path.write_text(json.dumps(state), encoding="utf-8")
                verify = ["verify-official", "--task", "invsqrt", "--timeout", "10", *base]
                for salt, expected in (("", 100.0), ("s1", None)):
                    _cli([*verify, "--salt", salt])
                    summary = _cli(["record", *base])["tasks"]["invsqrt"]["optimization"]
                    self.assertEqual(
                        (summary["status"], summary["baseline_cost"], summary["retained_cost"]),
                        (status, expected, expected),
                    )
                path, state = self._state(runs)

    def test_record_ignores_a_cost_report_from_another_salt(self) -> None:
        import tempfile

        tasks = ("invsqrt", "dqi", "dfthcsos")
        with tempfile.TemporaryDirectory() as tmp:
            runs, base = self._start(tmp)

            def recorded() -> list[tuple]:
                summary = _cli(["record", *base])["tasks"]
                return [
                    tuple(
                        summary[task][key]
                        for key in ("competition_verified", "cost_authoritative", "parsed_cost")
                    )
                    for task in tasks
                ]

            _cli(["verify", *base])
            _cli(["cost", *base])
            self.assertEqual(recorded(), [(True, True, 100.0)] * 3)
            # Every task passes again under s1, but cost is not rerun.
            for task in tasks:
                _cli(["verify-official", "--task", task, "--timeout", "10",
                      "--salt", "s1", *base])
            self.assertEqual(recorded(), [(True, False, 100.0)] * 3)
            _cli(["cost", *base])
            self.assertEqual(recorded(), [(True, True, 100.0)] * 3)
            # A cost report without a salt counts only for the empty run salt.
            path, state = self._state(runs)
            del state["costs"]["salt"]
            path.write_text(json.dumps(state), encoding="utf-8")
            self.assertEqual(recorded(), [(True, False, 100.0)] * 3)
            for task in tasks:
                _cli(["verify-official", "--task", task, "--timeout", "10",
                      "--salt", "", *base])
            self.assertEqual(recorded(), [(True, True, 100.0)] * 3)
            # A stale pass reports no score either.
            _cli(["verify-official", "--task", "dqi", "--timeout", "10", "--salt", "s2", *base])
            self.assertEqual(
                recorded(),
                [(False, False, None), (True, False, 100.0), (False, False, None)],
            )

    def test_record_does_not_trust_legacy_verified_flags(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            runs, base = self._start(tmp)
            _cli(["verify", *base])
            _cli(["cost", *base])
            _cli(["package", *base])
            fresh = _cli(["record", *base])
            self.assertEqual(fresh["verification_status"], "pass")
            self.assertEqual(fresh["package_status"], "verified_not_packaged")
            path, state = self._state(runs)
            for task_state in state["tasks"].values():
                task_state["verification"].pop("explicit_json_pass")
                task_state["optimization"] = {
                    "status": "accepted",
                    "retained_cost": 1.0,
                    "attempts": [
                        {"status": "accepted", "competition_verified": True,
                         "cost_authoritative": True}
                    ],
                }
                self.assertTrue(task_state["competition_verified"])
            self.assertEqual(state["verification"]["status"], "pass")
            path.write_text(json.dumps(state), encoding="utf-8")
            recorded = _cli(["record", *base])
            self.assertEqual(recorded["verification_status"], "blocked")
            self.assertEqual(recorded["package_status"], "unverified")
            for task in ("invsqrt", "dqi", "dfthcsos"):
                summary = recorded["tasks"][task]
                self.assertFalse(summary["competition_verified"], summary)
                self.assertFalse(summary["cost_authoritative"], summary)
                self.assertEqual(summary["optimization"]["status"], "unverified")
                self.assertIsNone(summary["optimization"]["retained_cost"])
                attempt = summary["optimization"]["attempts"][0]
                self.assertFalse(attempt["competition_verified"])
                self.assertFalse(attempt["cost_authoritative"])


class EntryPointSaltTests(unittest.TestCase):
    def test_optimize_entrypoint_passes_salt_to_prepare(self) -> None:
        import importlib.util
        from contextlib import redirect_stdout
        import io

        spec = importlib.util.spec_from_file_location(
            "vqcc_optimize_entry", ROOT / "kaggle" / "vqcc_optimize.py"
        )
        entry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(entry)
        for extra, expected in (([], "--salt="), (["--salt=-s1"], "--salt=-s1")):
            calls: list[list[str]] = []
            entry.pipeline_main = lambda argv: calls.append(argv) or 0
            with redirect_stdout(io.StringIO()):
                self.assertEqual(entry.main(extra), 0)
            self.assertIn(expected, calls[0])
            self.assertEqual(calls[0][0], "prepare")

    def test_playbooks_default_to_empty_salt_and_pass_it_to_prepare(self) -> None:
        for name in ("vqcc_optimize", "vqcc_pipeline"):
            text = (ROOT / "playbooks" / f"{name}.yaml").read_text(encoding="utf-8")
            self.assertIn('\n  salt: ""\n', text, name)
            self.assertIn('--salt="{{ workload.salt }}"', text, name)


def _cli(argv: list[str]) -> dict:
    import io
    from contextlib import redirect_stdout

    buffer = io.StringIO()
    with redirect_stdout(buffer):
        code = pipeline_main(argv)
    if code != 0:
        raise AssertionError(buffer.getvalue())
    return json.loads(buffer.getvalue())


if __name__ == "__main__":
    unittest.main()
