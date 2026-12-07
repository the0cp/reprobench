"""Exercise the CLI with compiled, synthetic comparisons."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from synthetic_case import create_case


ROOT = Path(__file__).resolve().parents[1]


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.template = self.directory / "input"
        self.output = self.directory / "runs"
        self.case = self.template / "case.json"
        create_case(self.template)

    def compare(self, timeout=10, options=()):
        return subprocess.run(
            [sys.executable, "-B", "-m", "reprobench", "compare", "--template", str(self.template),
             "--case", str(self.case), "--output", str(self.output), "--timeout", str(timeout), *options],
            cwd=ROOT, env={**os.environ, "REPROBENCH_TEST_TOKEN": "synthetic-token"},
            capture_output=True, text=True, timeout=20,
        )

    def render(self, bundle):
        return subprocess.run(
            [sys.executable, "-B", "-m", "reprobench", "render", "--bundle", str(bundle)],
            cwd=ROOT, capture_output=True, text=True, timeout=10,
        )

    def test_compares_and_replays_measured_values(self):
        completed = self.compare()
        self.assertEqual(completed.returncode, 0, completed.stderr)
        (bundle,) = self.output.iterdir()
        report = json.loads((bundle / "report.json").read_text())
        self.assertEqual(report["selection"]["source"], "Fixed rule")
        self.assertEqual(report["execution_source"], "Measured during this run")
        self.assertEqual(report["outcome"], "matched")
        self.assertEqual([item["actual"] for item in report["observations"]], [
            {"baseline": 7, "candidate": 5}, {"baseline": 3, "candidate": 3},
        ])
        for name, stdout in (("baseline", "7\n3\n"), ("candidate", "5\n3\n")):
            with self.subTest(revision=name):
                self.assertEqual((bundle / f"{name}.c").read_bytes(), (self.template / f"{name}.c").read_bytes())
                execution = report["executions"][name]
                self.assertEqual(execution["run"]["stdout"], stdout)
                self.assertEqual(execution["run"]["argv"][1:], ["05", "03"])
                self.assertGreater(execution["build"]["elapsed_seconds"], 0)
                self.assertGreater(execution["run"]["elapsed_seconds"], 0)

        extracted = self.directory / "extracted"
        with ZipFile(bundle / "reproduction.zip") as archive:
            self.assertCountEqual(archive.namelist(),
                                  ["report.json", "case.json", "registry.json", "baseline.c", "candidate.c"])
            for name in archive.namelist():
                self.assertEqual(archive.read(name), (bundle / name).read_bytes())
            archive.extractall(extracted)

        replay = subprocess.run(
            [sys.executable, "-B", *report["rerun_from_bundle"][1:]], cwd=extracted,
            env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True, timeout=20,
        )
        self.assertEqual(replay.returncode, 0, replay.stderr)
        (rerun_path,) = (self.directory / "reruns").glob("*/report.json")
        rerun = json.loads(rerun_path.read_text())
        self.assertNotEqual(report["run_id"], rerun["run_id"])
        self.assertEqual(report["observations"], rerun["observations"])

    def test_mismatch_retains_measured_value(self):
        case = json.loads(self.case.read_text())
        case["samples"][0]["expected"]["candidate"] = 99
        self.case.write_text(json.dumps(case))

        completed = self.compare()
        self.assertEqual(completed.returncode, 1, completed.stderr)
        (report_path,) = self.output.glob("*/report.json")
        report = json.loads(report_path.read_text())
        self.assertEqual(report["outcome"], "different")
        self.assertEqual(report["observations"][0]["actual"]["candidate"], 5)
        self.assertFalse(report["observations"][0]["matched"])
        self.assertIn("Expected 99", report_path.with_name("report.html").read_text(encoding="utf-8"))

    def test_timeout_retains_partial_stdout_and_other_revision(self):
        self.register_baseline(b"""
            #include <stdio.h>
            #include <unistd.h>
            int main(void) { puts("7"); fflush(stdout); sleep(5); return 0; }
        """)

        completed = self.compare(timeout=1)
        self.assertEqual(completed.returncode, 1, completed.stderr)
        (report_path,) = self.output.glob("*/report.json")
        report = json.loads(report_path.read_text())
        self.assertEqual(report["outcome"], "incomplete")
        baseline = report["executions"]["baseline"]
        self.assertEqual(baseline["status"], "timed_out")
        self.assertEqual(baseline["run"]["stdout"], "7\n")
        self.assertIsNone(baseline["measurements"])
        self.assertEqual(report["executions"]["candidate"]["measurements"], [5, 3])
        page = report_path.with_name("report.html").read_text(encoding="utf-8")
        self.assertIn("Baseline · timed out", page)
        self.assertIn("Unavailable", page)

    def test_build_failure_keeps_compiler_diagnostics(self):
        self.register_baseline(b"#error Synthetic build failure\n")

        completed = self.compare()
        self.assertEqual(completed.returncode, 1, completed.stderr)
        (report_path,) = self.output.glob("*/report.json")
        report = json.loads(report_path.read_text())
        baseline = report["executions"]["baseline"]
        self.assertEqual(baseline["build"]["status"], "failed")
        self.assertIn("Synthetic build failure", baseline["build"]["stderr"])
        self.assertIsNone(baseline["run"])
        self.assertEqual(report["observations"][0]["actual"], {"baseline": None, "candidate": 5})

    def test_renders_saved_measurements_with_escaped_evidence(self):
        case = json.loads(self.case.read_text())
        case["evidence"] = "A log line with <b>text & symbols</b>."
        self.case.write_text(json.dumps(case))
        registry_path = self.template / "registry.json"
        registry = json.loads(registry_path.read_text())
        registry["display"] = {"unit": "scaled counts", "decimal_places": 2}
        registry_path.write_text(json.dumps(registry))
        completed = self.compare()
        self.assertEqual(completed.returncode, 0, completed.stderr)
        (bundle,) = self.output.iterdir()
        (bundle / "report.html").unlink()
        (bundle / "reproduction.zip").unlink()
        (bundle / "extra-local-note.txt").write_text("Additional evidence outside the saved run.")
        report_bytes = (bundle / "report.json").read_bytes()

        rendered = self.render(bundle)
        self.assertEqual(rendered.returncode, 0, rendered.stderr)
        page = (bundle / "report.html").read_text(encoding="utf-8")
        self.assertIn('href="reproduction.zip" download', page)
        self.assertIn("Values in scaled counts", page)
        self.assertIn(">0.07</td>", page)
        self.assertIn(">0.05</td>", page)
        self.assertIn("&lt;b&gt;text &amp; symbols&lt;/b&gt;", page)
        self.assertNotIn("<b>text & symbols</b>", page)
        self.assertEqual((bundle / "report.json").read_bytes(), report_bytes)
        with ZipFile(bundle / "reproduction.zip") as archive:
            self.assertNotIn("extra-local-note.txt", archive.namelist())

    def test_render_rejects_case_changes_after_measurement(self):
        completed = self.compare()
        self.assertEqual(completed.returncode, 0, completed.stderr)
        (bundle,) = self.output.iterdir()
        case_path = bundle / "case.json"
        case = json.loads(case_path.read_text())
        case["samples"][0]["hex"] = "06"
        case_path.write_text(json.dumps(case))
        previous_archive = (bundle / "reproduction.zip").read_bytes()

        rendered = self.render(bundle)
        self.assertEqual(rendered.returncode, 2)
        self.assertIn("The saved case and registry must match the report", rendered.stderr)
        self.assertEqual((bundle / "reproduction.zip").read_bytes(), previous_archive)

    def test_rejects_unregistered_source_bytes(self):
        (self.template / "baseline.c").write_text("/* Edited after registration. */\n")

        completed = self.compare()
        self.assertEqual(completed.returncode, 2)
        self.assertIn("SHA-256 mismatch for baseline.c", completed.stderr)
        self.assertFalse(self.output.exists())

    def test_rejects_invalid_case_before_running_commands(self):
        original = self.case.read_text()
        for field, replacement, error in (
            ("template", "unknown-template", "must match the selected registry id"),
            ("hex", "0;", "exactly 2 hex digits"),
        ):
            with self.subTest(field=field):
                case = json.loads(original)
                if field == "template":
                    case[field] = replacement
                else:
                    case["samples"][0][field] = replacement
                self.case.write_text(json.dumps(case))
                completed = self.compare()
                self.assertEqual(completed.returncode, 2)
                self.assertIn(error, completed.stderr)
                self.assertFalse(self.output.exists())

    def test_brief_shares_initial_inputs_and_omits_expected_values(self):
        case = json.loads(self.case.read_text())
        case["evidence"] = "Private raw evidence."
        case["if_matched"] = "An interpretation known after the fix."
        self.case.write_text(json.dumps(case))
        brief_path = self.prepare_brief()
        brief_text = brief_path.read_text()
        brief = json.loads(brief_text)

        self.assertEqual(brief["initial_context"], "Reviewed initial observation.\n")
        self.assertEqual(brief["inputs"][0], {"id": "affected", "origin": "Synthetic input", "hex": "05"})
        self.assertNotIn('"expected"', brief_text)
        self.assertNotIn("Private raw evidence.", brief_text)
        self.assertNotIn("An interpretation known after the fix.", brief_text)
        self.assertNotIn("offset-0", brief_text)

    def test_selected_proposal_runs_only_cited_inputs_and_returns_feedback(self):
        brief = self.prepare_brief()
        options = self.proposal_options(brief, evidence_ids=["control"])
        original = (self.directory / "answer.json").read_text()
        edited = self.directory / "edited.json"
        edited.write_text(json.dumps({**json.loads(original), "evidence_ids": ["affected"]}))

        completed = self.compare(options=[*options, "--edited-proposal", str(edited)])
        self.assertEqual(completed.returncode, 0, completed.stderr)
        (bundle,) = self.output.iterdir()
        report = json.loads((bundle / "report.json").read_text())
        self.assertEqual(report["selection"]["source"], "Recorded proposal")
        self.assertEqual(report["execution_source"], "Measured during this run")
        self.assertEqual(report["selection"]["evidence_ids"], ["affected"])
        self.assertEqual(report["executions"]["candidate"]["run"]["argv"][1:], ["05"])
        self.assertEqual(report["observations"][0]["actual"], {"baseline": 7, "candidate": 5})
        audit = json.loads((bundle / "proposal-audit.json").read_text())
        self.assertEqual(audit["brief"], brief.read_text())
        self.assertEqual(audit["original_answer"], original)
        self.assertEqual(audit["edited_answer"], edited.read_text())
        self.assertTrue(audit["was_edited"])
        feedback = json.loads((bundle / "feedback.json").read_text())
        self.assertEqual(feedback["run_id"], report["run_id"])
        self.assertEqual(feedback["observations"], report["observations"])
        self.assertEqual(feedback["brief_id"], json.loads(brief.read_text())["brief_id"])
        with ZipFile(bundle / "reproduction.zip") as archive:
            self.assertNotIn("proposal-audit.json", archive.namelist())

    def test_records_codex_review_and_rejects_a_review_for_another_run(self):
        brief = self.prepare_brief()
        options = self.proposal_options(brief, source="codex-subagent")
        completed = self.compare(options=options)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        (bundle,) = self.output.glob("run-*")
        report_bytes = (bundle / "report.json").read_bytes()
        archive_bytes = (bundle / "reproduction.zip").read_bytes()
        report = json.loads(report_bytes)
        self.assertEqual(report["selection"]["source"], "Codex subagent proposal")
        response = {
            "run_id": report["run_id"], "evidence_ids": ["affected"],
            "conclusion": "The selected input produced 7 and 5 counts.",
            "evidence_needed": "A control would help determine the scope of the offset.",
        }

        recorded = self.record_review(bundle, response, source="codex-subagent")
        self.assertEqual(recorded.returncode, 0, recorded.stderr)
        (record,) = (bundle / "reviews").glob("*/review.json")
        audit = json.loads(record.read_text())
        self.assertEqual(audit["source"], "codex-subagent")
        self.assertEqual(audit["review"], response)
        self.assertEqual(audit["status"], "recorded")
        self.assertEqual((bundle / "report.json").read_bytes(), report_bytes)
        self.assertEqual((bundle / "reproduction.zip").read_bytes(), archive_bytes)

        completed = self.compare(options=options)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        (later_run,) = set(self.output.glob("run-*")) - {bundle}
        rejected = self.record_review(later_run, response, source="codex-subagent")
        self.assertEqual(rejected.returncode, 2, rejected.stderr)
        self.assertIn("review cites a different run", rejected.stderr)
        (record,) = (later_run / "reviews").glob("*/review.json")
        self.assertEqual(json.loads(record.read_text())["status"], "rejected")

    def test_review_accepts_original_feedback_format_and_checks_measured_evidence(self):
        completed = self.compare(options=self.proposal_options(self.prepare_brief()))
        self.assertEqual(completed.returncode, 0, completed.stderr)
        (bundle,) = self.output.glob("run-*")
        feedback_path = bundle / "feedback.json"
        feedback = json.loads(feedback_path.read_text())
        run_id = feedback.pop("run_id")
        del feedback["review_format"]
        feedback_path.write_text(json.dumps(feedback))
        response = {
            "run_id": run_id, "evidence_ids": ["affected"],
            "conclusion": "The selected input shows a revision-dependent offset.",
            "evidence_needed": "Measure the control input.",
        }
        recorded = self.record_review(bundle, response)
        self.assertEqual(recorded.returncode, 0, recorded.stderr)
        rejected = self.record_review(bundle, {**response, "evidence_ids": ["control"]})
        self.assertEqual(rejected.returncode, 2, rejected.stderr)
        self.assertIn("cite evidence IDs with measurements", rejected.stderr)

    def test_rejects_unknown_evidence_and_execution_fields(self):
        brief = self.prepare_brief()
        for overrides, reason in (
            ({"evidence_ids": ["unlisted"]}, "must cite evidence IDs from the brief"),
            ({"device": "unregistered"}, "exactly the fields listed in the brief"),
            ({"action": "run_external_command"}, "proposed action is unavailable"),
        ):
            with self.subTest(overrides=overrides):
                previous = set(self.output.glob("proposal-*"))
                completed = self.compare(options=self.proposal_options(brief, **overrides))
                self.assertEqual(completed.returncode, 2, completed.stderr)
                (decision,) = set(self.output.glob("proposal-*")) - previous
                audit = json.loads((decision / "proposal-audit.json").read_text())
                self.assertEqual(audit["status"], "rejected")
                self.assertIn(reason, audit["reason"])
        self.assertEqual(list(self.output.glob("run-*")), [])

    def test_budget_blocks_comparison_and_allows_an_evidence_request(self):
        brief = self.prepare_brief(max_revisions=1)
        self.assertEqual(list(json.loads(brief.read_text())["available_actions"]), ["request_evidence"])
        options = [*self.proposal_options(brief), "--max-revisions", "1"]
        completed = self.compare(options=options)
        self.assertEqual(completed.returncode, 2)
        self.assertIn("exceeds the revision budget", completed.stderr)

        options = self.proposal_options(brief, action="request_evidence", changed_variable=None,
                                        reason="Capture the register at the failure.", possible_outcomes=[])
        completed = self.compare(options=[*options, "--max-revisions", "1"])
        self.assertEqual(completed.returncode, 1, completed.stderr)
        self.assertIn("requests more evidence", completed.stdout)
        audits = [json.loads(path.read_text()) for path in self.output.glob("*/proposal-audit.json")]
        self.assertCountEqual([audit["status"] for audit in audits], ["rejected", "needs_evidence"])
        self.assertEqual(list(self.output.glob("run-*")), [])

    def test_stale_brief_cannot_authorize_changed_inputs(self):
        brief = self.prepare_brief()
        options = self.proposal_options(brief)
        case = json.loads(self.case.read_text())
        case["samples"][0]["hex"] = "06"
        self.case.write_text(json.dumps(case))

        completed = self.compare(options=options)
        self.assertEqual(completed.returncode, 2)
        self.assertIn("brief must match the selected inputs", completed.stderr)
        self.assertEqual(list(self.output.glob("run-*")), [])

    def test_fixed_rule_and_model_select_different_registered_comparisons(self):
        alternative = self.directory / "profile"
        create_case(alternative)
        registry_path = alternative / "registry.json"
        registry = json.loads(registry_path.read_text())
        registry["changed_variable"] = "execution_profile"
        candidate = b"""
            #include <stdio.h>
            #include <stdlib.h>
            int main(int argc, char **argv) {
                for (int index = 1; index < argc; ++index) {
                    printf("%ld\\n", strtol(argv[index], NULL, 16) + 1);
                }
                return 0;
            }
        """
        (alternative / "candidate.c").write_bytes(candidate)
        registry["revisions"]["candidate"]["sha256"] = sha256(candidate).hexdigest()
        registry_path.write_text(json.dumps(registry))
        alternative_case = json.loads((alternative / "case.json").read_text())
        alternative_case["samples"][0]["expected"]["candidate"] = 6
        (alternative / "case.json").write_text(json.dumps(alternative_case))
        catalog = self.directory / "alternatives.json"
        catalog.write_text(json.dumps({"compare_profile": {
            "template": "profile", "case": "profile/case.json", "description": "Compare execution profiles.",
        }}))
        catalog_args = ["--alternatives", str(catalog)]
        brief = self.prepare_brief(options=catalog_args)
        brief_data = json.loads(brief.read_text())
        self.assertEqual(brief_data["available_actions"]["compare_profile"]["changed_variable"], "execution_profile")
        self.assertNotIn('"expected"', brief.read_text())

        fixed = self.compare(options=[*catalog_args, "--brief", str(brief)])
        self.assertEqual(fixed.returncode, 0, fixed.stderr)
        (fixed_bundle,) = self.output.glob("run-*")
        fixed_report = json.loads((fixed_bundle / "report.json").read_text())
        self.assertEqual(fixed_report["selection"]["action_id"], "compare_revisions")
        self.assertEqual(fixed_report["selection"]["brief_id"], brief_data["brief_id"])
        self.assertEqual(fixed_report["observations"][0]["actual"], {"baseline": 7, "candidate": 5})

        proposal = self.proposal_options(brief, action="compare_profile", changed_variable="execution_profile")
        selected = self.compare(options=[*catalog_args, *proposal])
        self.assertEqual(selected.returncode, 0, selected.stderr)
        (model_bundle,) = set(self.output.glob("run-*")) - {fixed_bundle}
        model_report = json.loads((model_bundle / "report.json").read_text())
        self.assertEqual(model_report["selection"]["action_id"], "compare_profile")
        self.assertEqual(model_report["selection"]["proposal_brief_id"], brief_data["brief_id"])
        self.assertEqual(model_report["budget"], fixed_report["budget"])
        self.assertEqual(model_report["observations"][0]["actual"], {"baseline": 7, "candidate": 6})
        self.assertEqual((model_bundle / "candidate.c").read_bytes(), candidate)

        alternative_case["samples"][0]["hex"] = "06"
        (alternative / "case.json").write_text(json.dumps(alternative_case))
        changed_inputs = self.compare(options=[*catalog_args, *proposal])
        self.assertEqual(changed_inputs.returncode, 2)
        self.assertIn("must use the original input evidence", changed_inputs.stderr)
        self.assertCountEqual(self.output.glob("run-*"), [fixed_bundle, model_bundle])

    def prepare_brief(self, max_revisions=2, options=()):
        context = self.directory / "initial.txt"
        context.write_text("Reviewed initial observation.\n")
        output = self.directory / "briefs"
        completed = subprocess.run(
            [sys.executable, "-B", "-m", "reprobench", "brief", "--template", str(self.template),
             "--case", str(self.case), "--context", str(context), "--output", str(output),
             "--max-revisions", str(max_revisions), *options],
            cwd=ROOT, capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        (path,) = output.glob("brief-*.json")
        return path

    def proposal_options(self, brief, *, source="recorded", **overrides):
        proposal = {
            "brief_id": json.loads(brief.read_text())["brief_id"],
            "action": "compare_revisions",
            "evidence_ids": ["affected"],
            "changed_variable": "implementation_revision",
            "reason": "Hold the input constant and compare revisions.",
            "possible_outcomes": ["A difference supports a revision-specific effect.",
                                  "Agreement leaves the offset unexplained."],
            **overrides,
        }
        answer = self.directory / "answer.json"
        answer.write_text(json.dumps(proposal))
        return ["--brief", str(brief), "--proposal", str(answer), "--proposal-source", source]

    def record_review(self, bundle, response, *, source="recorded"):
        answer = self.directory / "review-answer.json"
        answer.write_text(json.dumps(response))
        return subprocess.run(
            [sys.executable, "-B", "-m", "reprobench", "record-review", "--bundle", str(bundle),
             "--response", str(answer), "--source", source],
            cwd=ROOT, capture_output=True, text=True, timeout=10,
        )

    def register_baseline(self, source: bytes):
        (self.template / "baseline.c").write_bytes(source)
        registry_path = self.template / "registry.json"
        registry = json.loads(registry_path.read_text())
        registry["revisions"]["baseline"]["sha256"] = sha256(source).hexdigest()
        registry_path.write_text(json.dumps(registry))
