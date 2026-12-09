"""Verify durable workflow steps with relayed JSON and a local HTTP endpoint."""

from contextlib import contextmanager
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from zipfile import ZipFile

from synthetic_case import create_case


ROOT = Path(__file__).resolve().parents[1]
KEY_ENV = "REPROBENCH_TEST_MODEL_KEY"
FIXTURE_KEY = "synthetic-workflow-key"
SYNTHETIC_FAILURE_LOG = "FAIL: test_measurement\nAssertionError: 7 != 5\n"


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.template = self.directory / "input"
        self.jobs = self.directory / "jobs"
        create_case(self.template)
        self.env = {**os.environ, KEY_ENV: FIXTURE_KEY}

    def run_cli(self, *args):
        return subprocess.run([sys.executable, "-B", "-m", "reprobench", "workflow", *args],
                              cwd=ROOT, env=self.env, capture_output=True, text=True, timeout=30)

    def start(self):
        result = self.run_cli("start", "--event-id", "ci-example-17", "--template", str(self.template),
                              "--case", str(self.template / "case.json"), "--output", str(self.jobs))
        self.assertEqual(result.returncode, 0, result.stderr)
        return Path(json.loads(result.stdout)["job"])

    def status(self, job):
        result = self.run_cli("status", "--job", str(job))
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def ingest_github(self, *args, **run_overrides):
        event = self.directory / "event.json"
        event.write_text(json.dumps({
            "action": "completed",
            "repository": {"id": 17, "full_name": "example/measurements"},
            "workflow_run": {
                "id": 29, "run_attempt": 1, "name": "Measurement tests", "status": "completed",
                "conclusion": "failure", "head_sha": "1" * 40, **run_overrides,
            },
        }))
        return self.run_cli("ingest-github", "--event", str(event), "--log", str(self.directory / "ci.log"),
                            "--test", "test_measurement", "--template", str(self.template),
                            "--case", str(self.template / "case.json"), "--output", str(self.jobs), "--simulated", *args)

    @contextmanager
    def model_endpoint(self, respond):
        class ModelEndpoint(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                response = respond(json.loads(body["messages"][-1]["content"]))
                if response is None:
                    return
                status, answer = response
                self.send_response(status)
                if status != 200:
                    self.end_headers()
                    return
                reply = json.dumps({"choices": [{"message": {"content": json.dumps(answer)}}]}).encode()
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            def log_message(self, *_args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), ModelEndpoint) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                yield ("--api-base", f"http://127.0.0.1:{server.server_port}/v1", "--model", "fixture-model",
                       "--api-key-env", KEY_ENV)
            finally:
                server.shutdown()
                thread.join()

    def test_github_failure_opens_one_job_and_traces_the_measured_report(self):
        raw_log = (b"Earlier job output\r\nSetup complete\r\nRunning tests\r\n"
                   b"\x1b[31mFAIL: test_measurement\x1b[0m\r\n"
                   b"AssertionError: 7 != 5 <marker>\r\nAuthorization: Bearer fixture-credential\r\n"
                   b"MODEL_API_KEY=fixture-secret ghp_fixture-token\r\n"
                   b"Token printed without a label github_pat_fixture-only\r\n"
                   b"Trace at /home/fixture-user/test.py by fixture@example.com\r\n"
                   b'File "C:\\Users\\Fixture Display Name\\test.py"\r\n')
        (self.directory / "ci.log").write_bytes(raw_log)
        result = self.ingest_github()
        self.assertEqual(result.returncode, 0, result.stderr)
        status = json.loads(result.stdout)
        self.assertEqual(status["event_id"], "github-actions:17:29:1")
        self.assertEqual(status["state"], "awaiting_proposal")
        job = Path(status["job"])
        self.assertEqual((job / "ci-test.log").read_bytes(), raw_log)
        self.assertEqual((job / "github-event.json").read_bytes(), (self.directory / "event.json").read_bytes())

        request_text = (job / "proposal-request.json").read_text()
        brief = json.loads(request_text)["brief"]
        self.assertIn("FAIL: test_measurement", brief["initial_context"])
        self.assertIn("AssertionError: 7 != 5", brief["initial_context"])
        private_values = ("Earlier job output", "fixture-credential", "fixture-secret", "ghp_fixture-token",
                          "github_pat_fixture-only", "fixture-user", "fixture@example.com", "Fixture Display Name")
        for value in (*private_values, "example/measurements", "1" * 40):
            self.assertNotIn(value, request_text)

        answer = self.directory / "proposal.json"
        answer.write_text(json.dumps(proposal_for(brief)))
        accepted = self.run_cli("advance", "--job", str(job), "--step", "proposal",
                                "--response", str(answer), "--source", "recorded")
        self.assertEqual(accepted.returncode, 0, accepted.stderr)
        waiting = self.status(job)
        self.assertEqual(waiting["state"], "awaiting_review")
        bundle = job / waiting["run_bundle"]
        report = json.loads((bundle / "report.json").read_text())
        self.assertEqual(report["ci_failure"]["test"], "test_measurement")
        self.assertEqual(report["ci_failure"]["source"], "Simulated GitHub Actions event")
        self.assertEqual(report["ci_failure"]["log_sha256"], sha256(raw_log).hexdigest())
        self.assertEqual(report["observations"][0]["actual"], {"baseline": 7, "candidate": 5})
        self.assertIn("7 != 5 &lt;marker&gt;", (bundle / "report.html").read_text())
        with ZipFile(bundle / "reproduction.zip") as archive:
            self.assertNotIn("ci-test.log", archive.namelist())
            self.assertNotIn("github-event.json", archive.namelist())
            for value in private_values:
                self.assertNotIn(value.encode(), archive.read("report.json"))

        repeated = self.ingest_github()
        self.assertEqual(repeated.returncode, 0, repeated.stderr)
        self.assertEqual(json.loads(repeated.stdout), waiting)
        self.assertEqual(list(job.glob("attempt-*/execution/run-*")), [bundle])
        rerun = self.ingest_github(run_attempt=2)
        self.assertEqual(rerun.returncode, 0, rerun.stderr)
        self.assertNotEqual(json.loads(rerun.stdout)["job"], str(job))

    def test_github_intake_ignores_other_results_and_requires_the_named_failure(self):
        success = self.ingest_github(conclusion="success")
        self.assertEqual(success.returncode, 0, success.stderr)
        self.assertEqual(json.loads(success.stdout)["state"], "ignored")

        (self.directory / "ci.log").write_text("FAILED test_measurement_other\n")
        wrong_test = self.ingest_github()
        self.assertEqual(wrong_test.returncode, 2)
        self.assertIn("no failure line for 'test_measurement'", wrong_test.stderr)
        invalid = self.ingest_github(run_attempt=True)
        self.assertEqual(invalid.returncode, 2)
        self.assertIn("positive GitHub repository, workflow run, and run attempt IDs", invalid.stderr)
        self.assertFalse(self.jobs.exists())

    def test_github_intake_rejects_malformed_commit_hashes(self):
        (self.directory / "ci.log").write_text(SYNTHETIC_FAILURE_LOG)
        for value in ("a" * 39, "a" * 41, "a" * 63, "a" * 65, "g" * 40, "g" * 64):
            with self.subTest(head_sha=value):
                result = self.ingest_github(head_sha=value)
                self.assertEqual(result.returncode, 2)
                self.assertIn("full head commit SHA", result.stderr)
        self.assertFalse(self.jobs.exists())

    def test_github_fixed_rule_investigates_a_measured_failure_once(self):
        failed = subprocess.run([sys.executable, "-B", "tests/synthetic_failure.py"], cwd=ROOT,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
        self.assertEqual(failed.returncode, 1, failed.stdout)
        self.assertIn(b"7 != 5", failed.stdout)
        (self.directory / "ci.log").write_bytes(failed.stdout)
        head_sha = "Ab" * 32
        pending = self.ingest_github(head_sha=head_sha)
        self.assertEqual(pending.returncode, 0, pending.stderr)
        self.assertEqual(json.loads(pending.stdout)["state"], "awaiting_proposal")
        first = self.ingest_github("--fixed-rule", head_sha=head_sha)
        self.assertEqual(first.returncode, 0, first.stderr)
        status = json.loads(first.stdout)
        self.assertEqual(status["state"], "completed")
        job = Path(status["job"])
        bundle = job / status["run_bundle"]
        report = json.loads((bundle / "report.json").read_text())
        self.assertEqual(report["ci_failure"]["head_sha"], head_sha.lower())
        self.assertEqual(report["ci_failure"]["log_sha256"], sha256(failed.stdout).hexdigest())
        self.assertIn("7 != 5", report["ci_failure"]["log_excerpt"])
        self.assertEqual(report["selection"]["source"], "Fixed rule")
        self.assertEqual(report["execution_source"], "Measured during this run")
        self.assertEqual([row["actual"] for row in report["observations"]],
                         [{"baseline": 7, "candidate": 5}, {"baseline": 3, "candidate": 3}])
        audit = json.loads((job / status["last_attempt"] / "attempt.json").read_text())
        self.assertEqual(audit["model_calls"], [])
        self.assertEqual(audit["brief_id"], report["selection"]["brief_id"])
        self.assertNotIn("model_recovery", report)
        self.assertFalse((job / "review-request.json").exists())
        self.assertTrue((bundle / "report.html").is_file())
        with ZipFile(bundle / "reproduction.zip") as archive:
            self.assertEqual(json.loads(archive.read("report.json")), report)

        repeated = self.ingest_github("--fixed-rule", head_sha=head_sha)
        self.assertEqual(repeated.returncode, 0, repeated.stderr)
        self.assertEqual(json.loads(repeated.stdout), status)
        self.assertEqual(list(job.glob("attempt-*/execution/run-*")), [bundle])

    def test_github_fixed_rule_respects_the_budget_and_retains_unexpected_measurements(self):
        (self.directory / "ci.log").write_text(SYNTHETIC_FAILURE_LOG)
        for _ in range(2):
            limited = self.ingest_github("--fixed-rule", "--max-revisions", "1")
            self.assertEqual(limited.returncode, 1, limited.stderr)
            status = json.loads(limited.stdout)
            self.assertEqual(status["state"], "needs_evidence")
            self.assertIsNone(status["run_bundle"])
        (attempt,) = Path(status["job"]).glob("attempt-*")
        self.assertFalse((attempt / "execution").exists())
        audit = json.loads((attempt / "attempt.json").read_text())
        self.assertEqual(audit["action"], "request_evidence")
        self.assertIn("budget", audit["reason"])

        path = self.template / "case.json"
        case = json.loads(path.read_text())
        case["samples"][0]["expected"]["candidate"] = 99
        path.write_text(json.dumps(case))
        for _ in range(2):
            different = self.ingest_github("--fixed-rule", run_attempt=2)
            self.assertEqual(different.returncode, 1, different.stderr)
            status = json.loads(different.stdout)
            self.assertEqual(status["state"], "needs_evidence")
        (bundle,) = Path(status["job"]).glob("attempt-*/execution/run-*")
        self.assertEqual(bundle, Path(status["job"]) / status["run_bundle"])
        report = json.loads((bundle / "report.json").read_text())
        self.assertEqual(report["outcome"], "different")
        self.assertEqual(report["observations"][0]["actual"]["candidate"], 5)

    def test_github_automatic_api_resumes_at_the_failed_step(self):
        (self.directory / "ci.log").write_text(SYNTHETIC_FAILURE_LOG)
        requests = []

        def respond(packet):
            requests.append(packet)
            if len(requests) == 2:
                return 503, None
            return 200, proposal_for(packet["brief"]) if packet["step"] == "proposal" else review_for(packet["feedback"])

        with self.model_endpoint(respond) as api:
            unavailable = self.ingest_github(*api)
            self.assertEqual(unavailable.returncode, 2, unavailable.stderr)
            self.assertIn("HTTP 503", unavailable.stderr)
            saved = json.loads(unavailable.stdout)
            self.assertEqual(saved["state"], "awaiting_review")

            resumed = self.ingest_github(*api)
            self.assertEqual(resumed.returncode, 0, resumed.stderr)
            finished = json.loads(resumed.stdout)
            self.assertEqual(finished["state"], "completed")
            self.assertEqual(finished["run_bundle"], saved["run_bundle"])

            repeated = self.ingest_github(*api)
            self.assertEqual(repeated.returncode, 0, repeated.stderr)
            self.assertEqual(json.loads(repeated.stdout), finished)

        self.assertEqual([request["step"] for request in requests], ["proposal", "review", "review"])
        self.assertEqual(requests[1], requests[2])
        self.assertEqual(requests[1]["feedback"]["observations"][0]["actual"], {"baseline": 7, "candidate": 5})
        job = Path(finished["job"])
        self.assertEqual(list(job.glob("attempt-*/execution/run-*")), [job / finished["run_bundle"]])

    def test_github_model_recovery_retries_timeout_and_runs_the_fixed_rule_once(self):
        (self.directory / "ci.log").write_text(SYNTHETIC_FAILURE_LOG)
        requests = []
        retried = Event()

        def respond(packet):
            requests.append(packet)
            if len(requests) == 1:
                retried.wait(5)
                return None
            retried.set()
            return 503, None

        with self.model_endpoint(respond) as api:
            options = (*api, "--model-timeout", "1", "--recover-model-errors")
            recovered = self.ingest_github(*options)
            self.assertEqual(recovered.returncode, 0, recovered.stderr)
            status = json.loads(recovered.stdout)
            repeated = self.ingest_github(*options)
            self.assertEqual(repeated.returncode, 0, repeated.stderr)
            self.assertEqual(json.loads(repeated.stdout), status)

        self.assertEqual([request["step"] for request in requests], ["proposal", "proposal"])
        self.assertEqual(requests[0], requests[1])
        self.assertEqual(status["state"], "completed_without_review")
        job = Path(status["job"])
        bundle = job / status["run_bundle"]
        self.assertEqual(list(job.glob("attempt-*/execution/run-*")), [bundle])
        audit = json.loads((job / status["last_attempt"] / "attempt.json").read_text())
        self.assertEqual([call["error"] for call in audit["model_calls"]],
                         ["The model request timed out.", "Model endpoint returned HTTP 503."])
        report = json.loads((bundle / "report.json").read_text())
        self.assertEqual(report["selection"]["source"], "Fixed rule")
        self.assertEqual(report["observations"][0]["actual"], {"baseline": 7, "candidate": 5})
        self.assertEqual(report["model_recovery"], audit["recovery"])
        self.assertEqual(report["model_recovery"]["model_calls"], 2)
        html = (bundle / "report.html").read_text()
        self.assertIn("Fixed-rule fallback", html)
        self.assertIn("HTTP 503", html)
        with ZipFile(bundle / "reproduction.zip") as archive:
            self.assertEqual(json.loads(archive.read("report.json"))["model_recovery"], audit["recovery"])

    def test_github_model_recovery_rejects_unknown_evidence_and_respects_revision_budget(self):
        (self.directory / "ci.log").write_text(SYNTHETIC_FAILURE_LOG)
        requests = []

        def respond(packet):
            requests.append(packet["step"])
            return 200, {**proposal_for(packet["brief"]), "evidence_ids": ["unknown-input"]}

        with self.model_endpoint(respond) as api:
            options = (*api, "--recover-model-errors")
            recovered = self.ingest_github(*options)
            self.assertEqual(recovered.returncode, 0, recovered.stderr)
            status = json.loads(recovered.stdout)
            limited = self.ingest_github(*options, "--max-revisions", "1", run_attempt=2)
            self.assertEqual(limited.returncode, 1, limited.stderr)
            limited_status = json.loads(limited.stdout)

        self.assertEqual(requests, ["proposal", "proposal"])
        self.assertEqual(status["state"], "completed_without_review")
        job = Path(status["job"])
        attempt = job / status["last_attempt"]
        (proposal_audit,) = (attempt / "execution").glob("proposal-*/proposal-audit.json")
        self.assertIn("must cite evidence IDs", json.loads(proposal_audit.read_text())["reason"])
        report = json.loads((job / status["run_bundle"] / "report.json").read_text())
        self.assertEqual(report["selection"]["source"], "Fixed rule")
        self.assertEqual(report["model_recovery"]["reason"], "The model proposal was rejected.")
        self.assertEqual(limited_status["state"], "needs_evidence")
        self.assertIsNone(limited_status["run_bundle"])
        limited_attempt = Path(limited_status["job"]) / limited_status["last_attempt"]
        audit = json.loads((limited_attempt / "attempt.json").read_text())
        self.assertIn("revision budget", audit["recovery"]["reason"])

    def test_github_model_recovery_honors_a_valid_evidence_request(self):
        (self.directory / "ci.log").write_text(SYNTHETIC_FAILURE_LOG)

        def respond(packet):
            return 200, {
                "brief_id": packet["brief"]["brief_id"], "action": "request_evidence", "evidence_ids": [],
                "changed_variable": None, "reason": "Obtain the original toolchain version.", "possible_outcomes": [],
            }

        with self.model_endpoint(respond) as api:
            result = self.ingest_github(*api, "--recover-model-errors")
        self.assertEqual(result.returncode, 1, result.stderr)
        status = json.loads(result.stdout)
        self.assertEqual(status["state"], "needs_evidence")
        self.assertIsNone(status["run_bundle"])
        audit = Path(status["job"]) / status["last_attempt"] / "attempt.json"
        self.assertNotIn("recovery", json.loads(audit.read_text()))

    def test_github_model_recovery_keeps_the_report_when_review_is_unavailable(self):
        (self.directory / "ci.log").write_text(SYNTHETIC_FAILURE_LOG)
        requests = []

        def respond(packet):
            requests.append(packet)
            if len(requests) == 1:
                return 503, None
            if packet["step"] == "proposal":
                return 200, proposal_for(packet["brief"])
            return 429, None

        with self.model_endpoint(respond) as api:
            recovered = self.ingest_github(*api, "--recover-model-errors")
        self.assertEqual(recovered.returncode, 0, recovered.stderr)
        status = json.loads(recovered.stdout)
        self.assertEqual(status["state"], "completed_without_review")
        self.assertEqual([request["step"] for request in requests], ["proposal", "proposal", "review"])
        job = Path(status["job"])
        bundle = job / status["run_bundle"]
        self.assertEqual(list(job.glob("attempt-*/execution/run-*")), [bundle])
        report = json.loads((bundle / "report.json").read_text())
        self.assertEqual(report["selection"]["source"], "Chat Completions API proposal")
        self.assertEqual(report["model_recovery"]["action"], "review_unavailable")
        self.assertEqual(report["model_recovery"]["model_calls"], 1)
        self.assertEqual(report["observations"], requests[-1]["feedback"]["observations"])
        self.assertIn("Model review unavailable", (bundle / "report.html").read_text())

    def test_github_model_recovery_leaves_local_configuration_errors_pending(self):
        (self.directory / "ci.log").write_text(SYNTHETIC_FAILURE_LOG)
        self.env.pop(KEY_ENV)
        result = self.ingest_github("--api-base", "http://127.0.0.1:1/v1", "--model", "fixture-model",
                                    "--api-key-env", KEY_ENV, "--recover-model-errors")
        self.assertEqual(result.returncode, 2, result.stderr)
        status = json.loads(result.stdout)
        self.assertEqual(status["state"], "awaiting_proposal")
        self.assertIsNone(status["run_bundle"])
        audit = Path(status["job"]) / status["last_attempt"] / "attempt.json"
        self.assertEqual(json.loads(audit.read_text())["model_calls"], [])

    def test_relay_resumes_and_duplicate_event_keeps_one_comparison(self):
        job = self.start()
        self.assertEqual(self.start(), job)
        self.assertEqual(self.status(job)["state"], "awaiting_proposal")
        request = json.loads((job / "proposal-request.json").read_text())
        answer = self.directory / "answer.json"
        reply = proposal_for(request["brief"])

        relay = ("--job", str(job), "--response", str(answer), "--source", "recorded")
        answer.write_text(json.dumps({**reply, "brief_id": "unrecognized"}))
        rejected = self.run_cli("advance", "--step", "proposal", *relay)
        self.assertEqual(rejected.returncode, 2, rejected.stderr)
        self.assertEqual(self.status(job)["state"], "awaiting_proposal")
        self.assertEqual(list(job.glob("attempt-*/execution/run-*")), [])

        answer.write_text(json.dumps(reply))
        accepted = self.run_cli("advance", "--step", "proposal", *relay)
        self.assertEqual(accepted.returncode, 0, accepted.stderr)
        state = self.status(job)
        self.assertEqual(state["state"], "awaiting_review")
        duplicate = self.run_cli("advance", "--step", "proposal", *relay)
        self.assertEqual(duplicate.returncode, 2)
        self.assertEqual(list(job.glob("attempt-*/execution/run-*")), [job / state["run_bundle"]])

        feedback = json.loads((job / "review-request.json").read_text())["feedback"]
        self.assertEqual(feedback["observations"][0]["actual"], {"baseline": 7, "candidate": 5})
        answer.write_text(json.dumps(review_for(feedback)))
        reviewed = self.run_cli("advance", "--step", "review", *relay)
        self.assertEqual(reviewed.returncode, 0, reviewed.stderr)
        self.assertEqual(self.start(), job)
        self.assertEqual(self.status(job)["state"], "completed")

    def test_review_checks_saved_feedback_before_requesting_a_reply(self):
        job = self.start()
        brief = json.loads((job / "proposal-request.json").read_text())["brief"]
        answer = self.directory / "proposal.json"
        answer.write_text(json.dumps(proposal_for(brief)))
        relay = ("--job", str(job), "--source", "recorded")
        proposed = self.run_cli("advance", "--step", "proposal", *relay, "--response", str(answer))
        self.assertEqual(proposed.returncode, 0, proposed.stderr)

        bundle = job / self.status(job)["run_bundle"]
        feedback = bundle / "feedback.json"
        edited = json.loads(feedback.read_text())
        edited["observations"][0]["actual"]["baseline"] = 99
        feedback.write_text(json.dumps(edited))
        review = self.run_cli("advance", "--step", "review", *relay, "--response", str(self.directory / "unused.json"))
        self.assertEqual(review.returncode, 2)
        self.assertIn("feedback must match the saved report", review.stderr)
        self.assertEqual(self.status(job)["state"], "failed")

    def test_chat_completions_retries_and_claims_the_model_step_once(self):
        (self.directory / "ci.log").write_text(SYNTHETIC_FAILURE_LOG)
        opened = self.ingest_github()
        self.assertEqual(opened.returncode, 0, opened.stderr)
        job = Path(json.loads(opened.stdout)["job"])
        requests = []
        received_proposal = Event()
        release_proposal = Event()

        class ModelEndpoint(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                packet = json.loads(body["messages"][-1]["content"])
                requests.append((self.path, self.headers.get("Authorization"), body, packet))
                if len(requests) == 1:
                    self.send_response(503)
                    self.end_headers()
                    return
                if packet["step"] == "proposal":
                    received_proposal.set()
                    release_proposal.wait(15)
                    result = proposal_for(packet["brief"])
                else:
                    result = review_for(packet["feedback"])
                reply = json.dumps({"choices": [{"message": {"content": json.dumps(result)}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

            def log_message(self, *_args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), ModelEndpoint) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            api = ("--job", str(job), "--api-base", f"http://127.0.0.1:{server.server_port}/v1",
                   "--model", "fixture-model", "--api-key-env", KEY_ENV)
            try:
                unavailable = self.run_cli("advance", "--step", "proposal", *api)
                self.assertEqual(unavailable.returncode, 2)
                self.assertIn("HTTP 503", unavailable.stderr)
                waiting = self.status(job)
                self.assertEqual(waiting["state"], "awaiting_proposal")
                failure = json.loads((job / waiting["last_attempt"] / "attempt.json").read_text())
                self.assertEqual(failure["status"], "model_error")
                with subprocess.Popen(
                    [sys.executable, "-B", "-m", "reprobench", "workflow", "advance", "--step", "proposal", *api],
                    cwd=ROOT, env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                ) as first:
                    try:
                        self.assertTrue(received_proposal.wait(10))
                        duplicate = self.run_cli("advance", "--step", "proposal", *api)
                        self.assertEqual(duplicate.returncode, 2)
                        self.assertIn("running_proposal", duplicate.stderr)
                        fixed = self.ingest_github("--fixed-rule")
                        self.assertEqual(fixed.returncode, 0, fixed.stderr)
                        self.assertEqual(json.loads(fixed.stdout)["state"], "running_proposal")
                        self.assertEqual(list(job.glob("attempt-*/execution/run-*")), [])
                    finally:
                        release_proposal.set()
                    _, stderr = first.communicate(timeout=25)
                    self.assertEqual(first.returncode, 0, stderr)

                reviewed = self.run_cli("advance", "--step", "review", *api)
                self.assertEqual(reviewed.returncode, 0, reviewed.stderr)
            finally:
                server.shutdown()
                thread.join()

        state = self.status(job)
        self.assertEqual(state["state"], "completed")
        self.assertEqual([request[3]["step"] for request in requests], ["proposal", "proposal", "review"])
        self.assertTrue(all(path == "/v1/chat/completions" and auth == f"Bearer {FIXTURE_KEY}"
                            for path, auth, _, _ in requests))
        self.assertEqual(requests[1][2]["response_format"], {"type": "json_object"})
        self.assertNotIn("expected", json.dumps(requests[1][3]))
        self.assertEqual(requests[2][3]["feedback"]["observations"][0]["actual"], {"baseline": 7, "candidate": 5})
        for artifact in job.rglob("*.json"):
            self.assertNotIn(FIXTURE_KEY, artifact.read_text())

    def test_hosted_model_uses_https_proxy_without_sending_its_key_to_the_tunnel(self):
        job = self.start()
        connections = []

        class ModelProxy(BaseHTTPRequestHandler):
            def do_CONNECT(self):
                connections.append((self.path, self.headers.get("Authorization")))
                self.send_error(502)

            def log_message(self, *_args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), ModelProxy) as server:
            self.env.update(https_proxy=f"http://127.0.0.1:{server.server_port}", no_proxy="localhost,127.0.0.1")
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                result = self.run_cli("advance", "--job", str(job), "--step", "proposal", "--api-base",
                                      "https://model.invalid/v1", "--model", "fixture-model", "--api-key-env", KEY_ENV)
            finally:
                server.shutdown()
                thread.join()

        self.assertEqual(connections, [("model.invalid:443", None)])
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(self.status(job)["state"], "awaiting_proposal")


def proposal_for(brief):
    return {
        "brief_id": brief["brief_id"], "action": "compare_revisions", "evidence_ids": ["affected", "control"],
        "changed_variable": "implementation_revision", "reason": "Hold the input fixed.",
        "possible_outcomes": ["A difference supports a revision effect.", "Agreement leaves the cause open."],
    }


def review_for(feedback):
    return {
        "run_id": feedback["run_id"], "evidence_ids": ["affected", "control"],
        "conclusion": "Both runs measured the reported inputs.", "evidence_needed": "Check additional inputs.",
    }
