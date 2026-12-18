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
from time import monotonic, sleep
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
        return self.run_cli(*self.intake_args(*args, **run_overrides))

    def intake_args(self, *args, **run_overrides):
        event = self.directory / "event.json"
        event.write_text(json.dumps({
            "action": "completed",
            "repository": {"id": 17, "full_name": "example/measurements"},
            "workflow_run": {
                "id": 29, "run_attempt": 1, "name": "Measurement tests", "status": "completed",
                "conclusion": "failure", "head_sha": "1" * 40, **run_overrides,
            },
        }))
        return ("ingest-github", "--event", str(event), "--log", str(self.directory / "ci.log"),
                "--test", "test_measurement", "--template", str(self.template),
                "--case", str(self.template / "case.json"), "--output", str(self.jobs), "--simulated", *args)

    def launch_worker(self, *args):
        return subprocess.Popen([sys.executable, "-B", "-m", "reprobench", "workflow", *args],
                                cwd=ROOT, env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    @contextmanager
    def model_endpoint(self, respond, *, received=None, usage=None, raw=False, retry_after=None):
        class ModelEndpoint(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if received is not None:
                    received.append((self.path, self.headers.get("Authorization"), body["model"]))
                if raw:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream" if body.get("stream") else "application/json")
                    self.end_headers()
                    try:
                        respond(body, self.wfile)
                    except (BrokenPipeError, ConnectionResetError):
                        pass  # The client cancels slow responses.
                    return
                response = respond(json.loads(body["messages"][-1]["content"]))
                if response is None:
                    return
                status, answer = response
                self.send_response(status)
                if status != 200:
                    if retry_after is not None:
                        self.send_header("Retry-After", retry_after)
                    self.end_headers()
                    return
                envelope = {"choices": [{"message": {"content": json.dumps(answer)}}]}
                if usage is not None:
                    envelope["usage"] = usage
                reply = json.dumps(envelope).encode()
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

    def test_lost_review_keeps_the_original_measurements_and_does_not_resend(self):
        (self.directory / "ci.log").write_text(SYNTHETIC_FAILURE_LOG)
        received = Event()
        release = Event()
        steps = []

        def respond(packet):
            steps.append(packet["step"])
            if packet["step"] == "proposal":
                return 200, proposal_for(packet["brief"])
            received.set()
            release.wait(15)
            return None

        with self.model_endpoint(respond) as api:
            args = self.intake_args(*api, "--recover-model-errors")
            with self.launch_worker(*args) as worker:
                try:
                    self.assertTrue(received.wait(10))
                    job, = self.jobs.glob("job-*")
                    live = self.status(job)
                    self.assertEqual(live["worker"]["status"], "active")
                    snapshot = json.loads(self.run_cli("metrics", "--jobs", job).stdout)
                    self.assertEqual(snapshot["jobs"]["running_workers"], {"active": 1})
                    self.assertEqual(snapshot["requests"]["reserved"], 1)
                    self.assertEqual(snapshot["requests"]["finished"], 1)
                    bundle = job / live["run_bundle"]
                    before = json.loads((bundle / "report.json").read_text())
                    denied = self.run_cli("recover", "--job", job)
                    self.assertEqual(denied.returncode, 2)
                    self.assertIn("active worker", denied.stderr)
                    sleep(2.1)
                    self.assertGreater(self.status(job)["worker"]["last_heartbeat_utc"],
                                       live["worker"]["last_heartbeat_utc"])
                finally:
                    worker.kill()
                    worker.wait(timeout=5)
                    release.set()
            self.assertEqual(self.status(job)["worker"]["status"], "lost")
            lost = json.loads(self.run_cli("metrics", "--jobs", job).stdout)
            self.assertEqual(lost["jobs"]["running_workers"], {"lost": 1})
            self.assertEqual(lost["jobs"]["attention"], [
                {"job": job.name, "state": "running_review", "worker": "lost"},
            ])
            recovered = self.run_cli(*args)
            self.assertEqual(recovered.returncode, 0, recovered.stderr)
            status = json.loads(recovered.stdout)
            self.assertEqual(json.loads(self.run_cli(*args).stdout), status)
        self.assertEqual(steps, ["proposal", "review"])
        self.assertEqual(status["state"], "completed_without_review")
        self.assertEqual(status["run_bundle"], live["run_bundle"])
        self.assertEqual(status["model_usage"]["calls"], 2)
        self.assertIsNone(status["model_usage"]["total_tokens"])
        self.assertEqual(status["model_usage"]["requests"][1]["status"], "unknown")
        with ZipFile(bundle / "reproduction.zip") as archive:
            report = json.loads(archive.read("report.json"))
        self.assertEqual(report["worker_recovery"]["unknown_calls"], 1)
        self.assertEqual(report["executions"], before["executions"])
        self.assertEqual(report["model_usage"], status["model_usage"])
        self.assertNotIn("model_review", report)
        self.assertIn("Worker recovery", (bundle / "report.html").read_text())
        metrics = json.loads(self.run_cli("metrics", "--jobs", job, self.jobs).stdout)
        self.assertEqual(metrics["jobs"]["count"], 1)
        self.assertEqual(metrics["jobs"]["recovered"], 1)
        self.assertEqual(metrics["jobs"]["attention"], [])
        self.assertEqual(metrics["jobs"]["degradations"], {"review_unavailable": 1})
        self.assertEqual(metrics["requests"]["calls"], 2)
        self.assertEqual(metrics["requests"]["unknown"], 1)
        self.assertIsNone(metrics["steps"]["review"]["timeout_rate"])

    def test_two_recoveries_of_one_lost_proposal_allow_one_fixed_comparison(self):
        (self.directory / "ci.log").write_text(SYNTHETIC_FAILURE_LOG)
        received = Event()
        release = Event()
        requests = []

        def stall(packet):
            requests.append(packet)
            received.set()
            release.wait(15)

        with self.model_endpoint(stall) as api:
            args = self.intake_args(*api, "--recover-model-errors")
            with self.launch_worker(*args) as worker:
                try:
                    self.assertTrue(received.wait(10))
                finally:
                    worker.kill()
                    worker.wait(timeout=5)
                    release.set()
            job, = self.jobs.glob("job-*")
            with self.launch_worker(*args) as first, self.launch_worker(*args) as second:
                for proc in (first, second):
                    _, error = proc.communicate(timeout=15)
                    self.assertEqual(proc.returncode, 0, error)
            status = self.status(job)
            self.assertEqual(len(requests), 1)
        self.assertEqual(status["state"], "completed_without_review")
        self.assertEqual(status["model_usage"]["calls"], 1)
        self.assertEqual(status["worker_recovery"]["unknown_calls"], 1)
        bundle, = job.glob("attempt-*/execution/run-*")
        report = json.loads((bundle / "report.json").read_text())
        self.assertEqual(report["outcome"], "matched")
        self.assertEqual(report["selection"]["source"], "Fixed rule")
        self.assertEqual(report["model_recovery"]["model_calls"], 1)

    def test_manual_recovery_requires_explicit_resume_and_preserves_the_call_budget(self):
        (self.directory / "ci.log").write_text(SYNTHETIC_FAILURE_LOG)
        received = Event()
        release = Event()
        requests = []

        def stall(packet):
            requests.append(packet)
            received.set()
            release.wait(15)

        with self.model_endpoint(stall) as api:
            args = self.intake_args(*api, "--max-model-calls", "1")
            with self.launch_worker(*args) as worker:
                try:
                    self.assertTrue(received.wait(10))
                finally:
                    worker.kill()
                    worker.wait(timeout=5)
                    release.set()
            job, = self.jobs.glob("job-*")
            recovered = self.run_cli("recover", "--job", job)
            self.assertEqual(recovered.returncode, 0, recovered.stderr)
            status = json.loads(recovered.stdout)
            self.assertEqual(status["state"], "awaiting_proposal")
            self.assertEqual(status["model_usage"]["requests"][0]["status"], "unknown")
            repeated = self.run_cli(*args)
            self.assertEqual(json.loads(repeated.stdout), status)
            self.assertIn("workflow advance", repeated.stderr)
            limited = self.run_cli("advance", "--step", "proposal", "--job", job, *api)
            self.assertIn("budget is exhausted", limited.stderr)
        self.assertEqual(len(requests), 1)
        answer = self.directory / "answer.json"
        answer.write_text(json.dumps(proposal_for(requests[0]["brief"])))
        result = self.run_cli("advance", "--step", "proposal", "--job", job, "--response", answer,
                              "--source", "recorded")
        self.assertEqual(result.returncode, 0, result.stderr)
        resumed = self.status(job)
        self.assertEqual(resumed["state"], "awaiting_review")
        self.assertEqual(resumed["model_usage"]["calls"], 1)

    def test_candidate_worker_death_stops_probe_and_retains_baseline_only(self):
        (self.directory / "ci.log").write_text(SYNTHETIC_FAILURE_LOG)
        marker = self.directory / "probe.pid"
        candidate = self.template / "candidate.c"
        candidate.write_text('#include <unistd.h>\n' + candidate.read_text().replace(
            'for (int i', f'FILE *f = fopen("{marker}", "w"); fprintf(f, "%d", getpid()); fclose(f); '
                          'sleep(10);\n    for (int i'))
        registry = self.template / "registry.json"
        document = json.loads(registry.read_text())
        document["revisions"]["candidate"]["sha256"] = sha256(candidate.read_bytes()).hexdigest()
        registry.write_text(json.dumps(document))
        with self.launch_worker(*self.intake_args("--fixed-rule")) as worker:
            try:
                deadline = monotonic() + 10
                while not marker.exists() and monotonic() < deadline and worker.poll() is None:
                    sleep(0.02)
                self.assertTrue(marker.exists())
            finally:
                worker.kill()
                worker.wait(timeout=5)
            worker.communicate(timeout=4)
        job, = self.jobs.glob("job-*")
        pid = int(marker.read_text())
        stat = Path(f"/proc/{pid}/stat")
        self.assertFalse(stat.exists() and stat.read_text().split()[2] not in ("X", "Z"))
        recovered = self.run_cli("recover", "--job", job)
        self.assertEqual(recovered.returncode, 130, recovered.stderr)
        status = json.loads(recovered.stdout)
        self.assertEqual(status["state"], "interrupted")
        self.assertEqual(json.loads(self.ingest_github("--fixed-rule").stdout), status)
        bundle, = job.glob("attempt-*/execution/run-*")
        report = json.loads((bundle / "report.json").read_text())
        self.assertEqual(report["outcome"], "incomplete")
        self.assertEqual(report["pending_revision"], "candidate")
        self.assertEqual(report["observations"][0]["actual"], {"baseline": 7, "candidate": None})
        self.assertIsNone(report["observations"][0]["matched"])
        self.assertIn("unconfirmed", (bundle / "report.html").read_text())

    def test_recovery_reuses_a_saved_reply_or_a_finished_run_at_the_comparison_boundary(self):
        for phase in ("before", "after"):
            with self.subTest(phase=phase):
                self.jobs = self.directory / phase
                job = self.start()
                brief = json.loads((job / "proposal-request.json").read_text())["brief"]
                (job / "answer.json").write_text(json.dumps(proposal_for(brief)))
                script = """
from functools import partial
import os
from pathlib import Path
import sys
from reprobench import compare, record_run_review
from reprobench_models import relay_reply
from reprobench_workflow import advance_workflow

job = Path(sys.argv[1])
def stop_at_boundary(*args, **kwargs):
    if sys.argv[2] == "after":
        assert compare(*args, **kwargs) == 0
    os._exit(71)

reply = partial(relay_reply, path=job / "answer.json", source="recorded")
advance_workflow(job, "proposal", reply, stop_at_boundary, record_run_review)
"""
                stopped = subprocess.run([sys.executable, "-B", "-c", script, job, phase],
                                         cwd=ROOT, capture_output=True, timeout=15)
                self.assertEqual(stopped.returncode, 71, stopped.stderr)
                (job / "answer.json").unlink()
                original = list(job.glob("attempt-*/execution/run-*"))
                self.assertEqual(len(original), int(phase == "after"))
                recovered = self.run_cli("recover", "--job", job)
                self.assertEqual(recovered.returncode, 0, recovered.stderr)
                state = json.loads(recovered.stdout)
                self.assertEqual(state["state"], "awaiting_review")
                self.assertEqual(state["model_usage"]["calls"], 0)
                action = "restore_run" if phase == "after" else "resume_reply"
                self.assertEqual(state["worker_recovery"]["action"], action)
                bundle, = job.glob("attempt-*/execution/run-*")
                if original:
                    self.assertEqual(bundle, original[0])
                feedback = json.loads((job / "review-request.json").read_text())["feedback"]
                self.assertEqual(feedback["run_id"], bundle.name)
                self.assertEqual(json.loads(self.run_cli("recover", "--job", job).stdout), state)
                (job / "review.json").write_text(json.dumps(review_for(feedback)))
                reviewed = self.run_cli("advance", "--job", job, "--step", "review", "--response",
                                        job / "review.json", "--source", "recorded")
                self.assertEqual(reviewed.returncode, 0, reviewed.stderr)
                self.assertEqual(self.status(job)["state"], "completed")

    def test_github_failure_opens_one_job_and_traces_the_measured_report(self):
        raw_log = (b"Earlier job output\r\nSetup complete\r\nRunning tests\r\n"
                   b"\x1b[31mFAIL: test_measurement\x1b[0m\r\n"
                   b"AssertionError: 7 != 5 <marker>\r\nAuthorization: Bearer fixture-credential\r\n"
                   b"MODEL_API_KEY=fixture-secret ghp_fixture-token\r\n"
                   b"Token printed without a label github_pat_fixture-only\r\n"
                   b"Unlabeled credentials AIza1234567890abcdefghijkl AQ.1234567890abcdefghijkl\r\n"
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
                          "github_pat_fixture-only", "1234567890abcdefghijkl", "fixture-user", "fixture@example.com",
                          "Fixture Display Name")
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

    def test_provider_switch_uses_separate_keys_and_records_usage_in_the_bundle(self):
        job = self.start()
        config = self.directory / "providers.toml"
        self.env["OTHER_FIXTURE_KEY"] = "other-synthetic-key"
        received = []
        usage = {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14, "extra": FIXTURE_KEY}

        def respond(packet):
            if packet["step"] == "proposal":
                return 200, {**proposal_for(packet["brief"]), "reason": "Test <offset>."}
            return 200, {**review_for(packet["feedback"]), "conclusion": "Observed 7 < 9."}

        with self.model_endpoint(respond, received=received, usage=usage) as api:
            config.write_text(f"""
[first]
api_base = "{api[1]}/"
model = "first-model"
api_key_env = "{KEY_ENV}"
[second]
api_base = "{api[1]}/alternate"
model = "other-model"
api_key_env = "OTHER_FIXTURE_KEY"
""")
            for step, profile in (("proposal", "first"), ("review", "second")):
                result = self.run_cli("advance", "--job", job, "--step", step, "--provider", profile,
                                      "--providers", config)
                self.assertEqual(result.returncode, 0, result.stderr)

        self.assertEqual(received, [("/v1/chat/completions", f"Bearer {FIXTURE_KEY}", "first-model"),
                                    ("/v1/alternate/chat/completions", "Bearer other-synthetic-key", "other-model")])
        status = self.status(job)
        usage = status["model_usage"]
        self.assertEqual(usage["calls"], 2)
        self.assertEqual(usage["max_calls"], 4)
        self.assertEqual([call["provider"] for call in usage["requests"]], ["first", "second"])
        self.assertEqual((usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"]), (22, 6, 28))
        self.assertGreater(usage["reply_fetch_seconds"], 0)
        bundle = job / status["run_bundle"]
        html = (bundle / "report.html").read_text()
        self.assertIn("Test &lt;offset&gt;", html)
        self.assertIn("Observed 7 &lt; 9.", html)
        self.assertIn("28 total tokens", html)
        with ZipFile(bundle / "reproduction.zip") as archive:
            report = json.loads(archive.read("report.json"))
            self.assertEqual(report["model_usage"], usage)
            self.assertEqual(report["model_review"]["source"], "chat-completions")
        for path in job.rglob("*"):
            if path.is_file():
                content = path.read_bytes()
                for secret in (FIXTURE_KEY, "other-synthetic-key", api[1]):
                    self.assertNotIn(secret.encode(), content)

    def test_provider_configuration_rejects_mixed_flags_credentials_and_unsafe_urls(self):
        (self.directory / "ci.log").write_text(SYNTHETIC_FAILURE_LOG)
        config = self.directory / "providers.toml"
        options = ("--provider", "example", "--providers", config)
        config.write_text('[example]\napi_base="https://example.com/v1"\nmodel="a"\napi_key="private-value"')
        result = self.ingest_github(*options)
        self.assertEqual(result.returncode, 2)
        self.assertNotIn("private-value", result.stderr)
        self.assertIn("api_key_env", result.stderr)
        for url in ("http://example.com", "https://host.invalid/?key=private-value",
                    "https://user:private-value@host.invalid", "https://example.com:bad"):
            config.write_text(f'[example]\napi_base="{url}"\nmodel="a"\napi_key_env="{KEY_ENV}"')
            result = self.ingest_github(*options)
            self.assertEqual(result.returncode, 2)
            self.assertNotIn("private-value", result.stderr)
        for extra in (("--api-base", "https://example.com"), ("--api-key-env", KEY_ENV), ("--model", "b"),
                      ("--fixed-rule",), ("--provider", "unknown")):
            result = self.ingest_github(*options, *extra)
            self.assertEqual(result.returncode, 2)
        self.assertFalse(self.jobs.exists())

    def test_credential_echo_is_discarded_before_writing_a_response(self):
        (self.directory / "ci.log").write_text(SYNTHETIC_FAILURE_LOG)

        def respond(packet):
            return 200, {**proposal_for(packet["brief"]), "reason": FIXTURE_KEY}

        with self.model_endpoint(respond, usage={"total_tokens": 99}) as api:
            result = self.ingest_github(*api, "--recover-model-errors")
        self.assertEqual(result.returncode, 0, result.stderr)
        status = json.loads(result.stdout)
        self.assertEqual(status["state"], "completed_without_review")
        self.assertEqual(status["model_usage"]["total_tokens"], 99)
        self.assertIsNone(status["model_usage"]["prompt_tokens"])
        self.assertNotIn(FIXTURE_KEY, result.stderr + result.stdout)
        job = Path(status["job"])
        self.assertFalse((job / status["last_attempt"] / "response.json").exists())
        self.assertNotIn(FIXTURE_KEY, (job / status["run_bundle"] / "report.json").read_text())

    def test_model_call_budget_survives_reopening_and_does_not_block_file_replies(self):
        (self.directory / "ci.log").write_text(SYNTHETIC_FAILURE_LOG)
        received = []
        with self.model_endpoint(lambda packet: (503, None), received=received) as api:
            failed = self.ingest_github(*api, "--max-model-calls", "1")
            self.assertEqual(failed.returncode, 2)
            job = Path(json.loads(failed.stdout)["job"])
            exhausted = self.run_cli("advance", "--job", job, "--step", "proposal", *api)
            self.assertEqual(exhausted.returncode, 2)
            self.assertIn("budget is exhausted", exhausted.stderr)
            self.assertEqual(self.ingest_github(*api, "--max-model-calls", "2").returncode, 2)
            self.assertEqual(len(received), 1)
        brief = json.loads((job / "proposal-request.json").read_text())["brief"]
        response = self.directory / "answer.json"
        response.write_text(json.dumps(proposal_for(brief)))
        recorded = self.run_cli("advance", "--job", job, "--step", "proposal", "--response", response,
                                "--source", "recorded")
        self.assertEqual(recorded.returncode, 0, recorded.stderr)
        usage = self.status(job)["model_usage"]
        self.assertEqual((usage["calls"], usage["max_calls"]), (1, 1))
        self.assertIsNone(usage["total_tokens"])

    def test_model_budget_bounds_retries_and_reviews(self):
        (self.directory / "ci.log").write_text(SYNTHETIC_FAILURE_LOG)
        requests = []

        def respond(packet):
            requests.append(packet["step"])
            if len(requests) == 1:
                return 503, None
            return 200, proposal_for(packet["brief"])

        with self.model_endpoint(respond, usage={"prompt_tokens": False, "completion_tokens": -1}) as api:
            for index, limit in enumerate((0, 1, 1), 1):
                first = self.ingest_github(*api, "--recover-model-errors", "--max-model-calls", str(limit),
                                           run_attempt=index)
                self.assertEqual(first.returncode, 0, first.stderr)
                status = json.loads(first.stdout)
                self.assertEqual(status["state"], "completed_without_review")
                self.assertEqual(status["model_usage"]["calls"], limit)
                bundle = Path(status["job"]) / status["run_bundle"]
                report = json.loads((bundle / "report.json").read_text())
                self.assertIn("budget is exhausted", report["model_recovery"]["reason"])
                self.assertEqual(report["model_recovery"]["action"], "review_unavailable" if index == 3 else "fixed_rule")
                self.assertEqual(report["model_usage"], status["model_usage"])
                if limit:
                    self.assertIsNone(status["model_usage"]["prompt_tokens"])
                    self.assertIsNone(status["model_usage"]["completion_tokens"])
                    self.assertIsNone(status["model_usage"]["total_tokens"])
                repeated = self.ingest_github(*api, "--recover-model-errors", run_attempt=index)
                self.assertEqual(json.loads(repeated.stdout), status)
        self.assertEqual(requests, ["proposal", "proposal"])

    def test_evaluation_pairs_matched_evidence_and_separates_fallbacks_and_abstentions(self):
        (self.directory / "ci.log").write_text(SYNTHETIC_FAILURE_LOG)
        answers = []

        def respond(packet):
            answers.append(packet["step"])
            if len(answers) == 1:
                return 200, {**proposal_for(packet["brief"]), "evidence_ids": ["affected"]}
            if packet["step"] == "review":
                return 200, {**review_for(packet["feedback"]), "evidence_ids": ["affected"]}
            if len(answers) == 3:
                return 429, None
            return 200, {"brief_id": packet["brief"]["brief_id"], "action": "request_evidence",
                         "evidence_ids": [], "changed_variable": None, "reason": "Check the input.", "possible_outcomes": []}

        pairs = []
        with self.model_endpoint(respond) as api:
            for attempt in range(1, 4):
                self.jobs = self.directory / "fixed"
                fixed = self.ingest_github("--fixed-rule", run_attempt=attempt)
                self.assertEqual(fixed.returncode, 0, fixed.stderr)
                self.jobs = self.directory / "model"
                selected = self.ingest_github(*api, "--recover-model-errors", run_attempt=attempt)
                self.assertEqual(selected.returncode, int(attempt == 3), selected.stderr)
                pairs.extend(["--pair", json.loads(fixed.stdout)["job"], json.loads(selected.stdout)["job"]])

        result = self.run_cli("evaluate", *pairs)
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(result.stdout)
        self.assertEqual(summary["case_count"], 3)
        self.assertEqual(summary["model_comparisons"], 1)
        self.assertEqual(summary["fallbacks"], 1)
        self.assertEqual(summary["evidence_requests"], 1)
        first, second, third = summary["cases"]
        self.assertEqual(first["input_count"], 2)
        self.assertEqual(first["fixed"]["measured_inputs"], 2)
        self.assertEqual(first["model"]["measured_inputs"], 1)
        self.assertEqual(first["model"]["observations"][0]["actual"], {"baseline": 7, "candidate": 5})
        self.assertEqual(first["model"]["model_calls"], 2)
        self.assertTrue(second["model"]["fallback"])
        self.assertEqual(second["model"]["source"], "Fixed rule")
        self.assertIsNone(third["model"]["execution_seconds"])
        self.assertEqual(third["model"]["measured_inputs"], 0)

        metrics = self.run_cli("metrics", "--jobs", self.jobs, *pairs)
        self.assertEqual(metrics.returncode, 0, metrics.stderr)
        summary = json.loads(metrics.stdout)
        self.assertEqual(summary["jobs"]["count"], 3)
        self.assertEqual(summary["jobs"]["degradation_rate"], 1 / 3)
        self.assertEqual(summary["requests"]["rate_limited"], 1)
        self.assertEqual([c["decision"] for c in summary["comparison"]["cases"]],
                         ["same_action", "fallback", "request_evidence"])
        self.assertEqual(summary["comparison"]["cases"][0]["model_inputs"], 1)
        self.assertEqual(summary["comparison"]["cases"][0]["shared_inputs"], 1)
        self.assertEqual(summary["comparison"]["cases"][0]["changed_measurements"], 0)
        self.assertNotIn("github-actions:", metrics.stdout)
        self.assertNotIn("observations", metrics.stdout)
        self.assertEqual(self.run_cli("metrics", "--pair", pairs[1], pairs[5]).returncode, 2)

        for bad_pair in ((pairs[1], pairs[5]), (pairs[2], pairs[1]), (pairs[1], pairs[1])):
            self.assertEqual(self.run_cli("evaluate", "--pair", *bad_pair).returncode, 2)
        self.assertEqual(self.run_cli("evaluate", *pairs, *pairs[:3]).returncode, 2)
        self.jobs = self.directory / "other-budget"
        different = self.ingest_github("--fixed-rule", "--timeout", "9")
        mismatched = self.run_cli("evaluate", "--pair", json.loads(different.stdout)["job"], pairs[2])
        self.assertEqual(mismatched.returncode, 2)
        self.assertIn("experiment budget", mismatched.stderr)

    def test_named_provider_can_choose_an_alternative_for_offline_evaluation(self):
        (self.directory / "ci.log").write_text(SYNTHETIC_FAILURE_LOG)
        catalog = self.directory / "catalog.json"
        catalog.write_text(json.dumps({"compare_profile": {
            "template": "profile", "case": "profile/case.json", "description": "Compare execution profiles.",
        }}))
        profile = self.directory / "profile"
        create_case(profile)
        registry = json.loads((profile / "registry.json").read_text())
        registry["changed_variable"] = "execution_profile"
        # Only one of the two inputs changes when the other profile is selected.
        candidate = profile / "candidate.c"
        candidate.write_bytes((profile / "baseline.c").read_bytes())
        registry["revisions"]["candidate"]["sha256"] = sha256(candidate.read_bytes()).hexdigest()
        alternate_case = json.loads((profile / "case.json").read_text())
        alternate_case["samples"][0]["expected"]["candidate"] = 7
        (profile / "case.json").write_text(json.dumps(alternate_case))
        (profile / "registry.json").write_text(json.dumps(registry))
        fixed = self.ingest_github("--fixed-rule", "--alternatives", catalog)
        self.assertEqual(fixed.returncode, 0, fixed.stderr)

        def respond(packet):
            if packet["step"] == "review":
                return 200, review_for(packet["feedback"])
            return 200, {**proposal_for(packet["brief"]), "action": "compare_profile",
                         "changed_variable": "execution_profile"}

        self.jobs = self.directory / "model"
        config = self.directory / "providers.toml"
        with self.model_endpoint(respond) as api:
            config.write_text(f'[fixture]\napi_base="{api[1]}"\nmodel="test"\napi_key_env="{KEY_ENV}"')
            model = self.ingest_github("--provider", "fixture", "--providers", config, "--alternatives", catalog)
            self.assertEqual(model.returncode, 0, model.stderr)

        result = self.run_cli("evaluate", "--pair", json.loads(fixed.stdout)["job"], json.loads(model.stdout)["job"])
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(result.stdout)
        self.assertEqual(summary["different_actions"], 1)
        case = summary["cases"][0]
        self.assertEqual(case["model"]["action"], "compare_profile")
        self.assertEqual(case["model"]["models"][0]["provider"], "fixture")
        self.assertEqual(case["fixed"]["action"], "compare_revisions")
        dashboard = self.run_cli("metrics", "--pair", json.loads(fixed.stdout)["job"],
                                 json.loads(model.stdout)["job"], "--format", "html")
        self.assertEqual(dashboard.returncode, 0, dashboard.stderr)
        self.assertIn("1 of 1 model comparisons changed the action", dashboard.stdout)
        self.assertIn("compare_profile", dashboard.stdout)
        self.assertIn('data-label="Changed / shared">1 / 2</td>', dashboard.stdout)

    def test_provider_failures_stop_retries_and_skip_new_jobs_without_spending_calls(self):
        (self.directory / "ci.log").write_text(SYNTHETIC_FAILURE_LOG)
        received = []
        with self.model_endpoint(lambda _: (503, None), received=received) as api:
            options = (*api, "--recover-model-errors", "--model-retries", "4", "--max-model-calls", "5")
            result = self.ingest_github(*options)
            self.assertEqual(result.returncode, 0, result.stderr)
            usage = json.loads(result.stdout)["model_usage"]
            self.assertEqual(usage["calls"], 3)
            self.assertGreater(usage["backoff_seconds"], 0)
            self.assertEqual(usage["requests"][-1]["circuit_open_seconds"], 30)

            skipped = self.ingest_github(*options, run_attempt=2)
            self.assertEqual(skipped.returncode, 0, skipped.stderr)
            status = json.loads(skipped.stdout)
            self.assertEqual(status["state"], "completed_without_review")
            self.assertEqual(status["model_usage"]["calls"], 0)
            self.assertEqual(status["model_usage"]["skipped"][0]["status"], "circuit_open")
            repeated = self.ingest_github(*options, run_attempt=2)
            self.assertEqual(json.loads(repeated.stdout), status)
        self.assertEqual(len(received), 3)
        bundle = Path(status["job"]) / status["run_bundle"]
        report = json.loads((bundle / "report.json").read_text())
        self.assertEqual(report["model_recovery"]["action"], "fixed_rule")
        self.assertEqual(report["model_recovery"]["model_calls"], 0)
        self.assertEqual(report["outcome"], "matched")
        self.assertIn("Skipped locally", (bundle / "report.html").read_text())
        self.assertNotIn(api[1], json.dumps(report))
        snapshot = json.loads(self.run_cli("metrics", "--jobs", self.jobs).stdout)
        self.assertEqual(snapshot["jobs"]["degraded"], 2)
        self.assertEqual(snapshot["jobs"]["blocked"], {"circuit_open": 1})
        self.assertEqual(snapshot["requests"]["circuit_opens"], 1)
        self.assertEqual(snapshot["requests"]["calls"], 3)
        self.assertEqual(snapshot["requests"]["retries"], 2)
        self.assertEqual(snapshot["requests"]["skipped"], 1)
        self.assertEqual(snapshot["requests"]["backoff_seconds"], usage["backoff_seconds"])

    def test_provider_retry_after_applies_to_other_jobs_and_allows_another_model(self):
        (self.directory / "ci.log").write_text(SYNTHETIC_FAILURE_LOG)
        received = []
        with self.model_endpoint(lambda _: (429, None), received=received, retry_after="120") as api:
            first = self.ingest_github(*api, "--recover-model-errors")
            self.assertEqual(first.returncode, 0, first.stderr)
            call, = json.loads(first.stdout)["model_usage"]["requests"]
            self.assertEqual(call["http_status"], 429)
            self.assertEqual(call["retry_after_seconds"], 120)
            self.assertEqual(call["circuit_open_seconds"], 120)
            pending = self.ingest_github(*api, run_attempt=2)
            self.assertEqual(pending.returncode, 2)
            status = json.loads(pending.stdout)
            self.assertEqual(status["state"], "awaiting_proposal")
            self.assertEqual(status["model_usage"]["calls"], 0)
            self.assertEqual(status["model_usage"]["skipped"][0]["status"], "circuit_open")
            other = self.ingest_github(*api[:3], "other-model", *api[4:], "--recover-model-errors", run_attempt=2)
            self.assertEqual(other.returncode, 0, other.stderr)
            self.assertEqual(json.loads(other.stdout)["model_usage"]["calls"], 1)
        self.assertEqual([r[2] for r in received], ["fixture-model", "other-model"])

    def test_provider_retry_limit_can_disable_retries_without_disabling_recovery(self):
        (self.directory / "ci.log").write_text(SYNTHETIC_FAILURE_LOG)
        received = []
        with self.model_endpoint(lambda _: (503, None), received=received, retry_after="invalid") as api:
            invalid = self.ingest_github(*api, "--model-retries", "1")
            self.assertEqual(invalid.returncode, 2)
            self.assertIn("--recover-model-errors", invalid.stderr)
            result = self.ingest_github(*api, "--recover-model-errors", "--model-retries", "0")
            self.assertEqual(result.returncode, 0, result.stderr)
            state = json.loads(result.stdout)
            self.assertEqual(state["state"], "completed_without_review")
            self.assertEqual(state["model_usage"]["backoff_seconds"], 0)
            self.assertNotIn("retry_after_seconds", state["model_usage"]["requests"][0])
        self.assertEqual(len(received), 1)

    def test_streaming_provider_records_first_content_and_usage_for_both_steps(self):
        (self.directory / "ci.log").write_text(SYNTHETIC_FAILURE_LOG)
        requests = []

        def respond(body, output):
            requests.append(body)
            packet = json.loads(body["messages"][-1]["content"])
            answer = proposal_for(packet["brief"]) if packet["step"] == "proposal" else review_for(packet["feedback"])
            reply = json.dumps(answer)
            output.write(b': connected\r\n\r\ndata: {"choices":\r\ndata: [{"delta":{"role":"assistant"}}]}\r\n\r\n')
            output.write(delta_event(reply[:10]))
            output.write(delta_event(reply[10:], finish="stop"))
            output.write(b'data: {"choices":[],"usage":{"total_tokens":17,"prompt_tokens":false}}\n\n')
            output.write(b"data: [DONE]\n\n")

        with self.model_endpoint(respond, raw=True) as api:
            config = self.directory / "providers.toml"
            config.write_text(f'[fixture]\napi_base="{api[1]}"\nmodel="local"\napi_key_env="{KEY_ENV}"')
            result = self.ingest_github("--provider", "fixture", "--providers", config, "--stream")
        self.assertEqual(result.returncode, 0, result.stderr)
        status = json.loads(result.stdout)
        self.assertEqual(status["state"], "completed")
        self.assertEqual(len(requests), 2)
        for body in requests:
            self.assertTrue(body["stream"])
            self.assertTrue(body["stream_options"]["include_usage"])
        usage = status["model_usage"]
        self.assertEqual(usage["total_tokens"], 34)
        self.assertIsNone(usage["prompt_tokens"])
        bundle = Path(status["job"]) / status["run_bundle"]
        self.assertEqual(json.loads((bundle / "report.json").read_text())["model_usage"], usage)
        html = (bundle / "report.html").read_text()
        self.assertIn("TTFT", html)
        for call in usage["requests"]:
            self.assertTrue(call["stream"])
            self.assertEqual(call["timeout_seconds"], 30)
            self.assertEqual(call["ttft_timeout_seconds"], 10)
            self.assertEqual(call["idle_timeout_seconds"], 5)
            self.assertGreater(call["ttft_seconds"], 0)
            self.assertLess(call["ttft_seconds"], call["reply_fetch_seconds"])
            self.assertIn(f"{call['ttft_seconds']:.3f} s", html)

    def test_rpc_deadlines_bound_trickles_heartbeats_idle_and_continuous_content(self):
        job = self.start()
        heartbeat = b": keepalive\n\n" + delta_event(" \t")
        cases = [
            (False, b"", b" ", "request"),
            (True, b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n', heartbeat, "ttft"),
            (True, delta_event("{"), heartbeat, "idle"),
            (True, delta_event("{"), delta_event("x"), "request"),
        ]
        for streaming, initial, tick, phase in cases:
            closed = Event()

            def trickle(body, output):
                output.write(initial)
                try:
                    for _ in range(14):
                        output.write(tick)
                        sleep(0.2)
                except (BrokenPipeError, ConnectionResetError):
                    closed.set()

            with self.subTest(phase=phase, stream=streaming), self.model_endpoint(trickle, raw=True) as api:
                flags = ("--stream", "--ttft-timeout", "1", "--idle-timeout", "1") if streaming else ()
                result = self.run_cli("advance", "--job", job, "--step", "proposal", *api, *flags,
                                      "--model-timeout", "1" if phase == "request" else "5")
                self.assertEqual(result.returncode, 2, result.stderr)
                status = json.loads(result.stdout)
                self.assertEqual(status["state"], "awaiting_proposal")
                call = status["model_usage"]["requests"][-1]
                self.assertEqual(call["timeout_phase"], phase)
                self.assertEqual(call["ttft_seconds"] is not None, streaming and phase != "ttft")
                self.assertLess(call["reply_fetch_seconds"], 2.5)
                self.assertTrue(closed.wait(2), "The transport stayed open after the deadline")
        self.assertFalse(list(job.glob("attempt-*/response.json")))
        self.assertFalse(list(job.glob("attempt-*/execution/run-*")))

    def test_streaming_timeout_retry_preserves_measurements_and_charges_each_attempt(self):
        (self.directory / "ci.log").write_text(SYNTHETIC_FAILURE_LOG)
        steps = []
        release = Event()

        def respond(body, output):
            packet = json.loads(body["messages"][-1]["content"])
            steps.append(packet["step"])
            if packet["step"] == "proposal":
                output.write(delta_event(json.dumps(proposal_for(packet["brief"])), finish="stop"))
                output.write(b"data: [DONE]\n\n")
                return
            if len(steps) == 2:
                output.write(delta_event(json.dumps(review_for(packet["feedback"]))))
                output.write(b'data: {"choices":[],"usage":{"total_tokens":9}}\n\n')
            release.wait(6)

        with self.model_endpoint(respond, raw=True) as api:
            try:
                result = self.ingest_github(*api, "--stream", "--recover-model-errors", "--max-model-calls", "3",
                                            "--ttft-timeout", "1", "--idle-timeout", "1")
            finally:
                release.set()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(steps, ["proposal", "review", "review"])
        status = json.loads(result.stdout)
        self.assertEqual(status["state"], "completed_without_review")
        usage = status["model_usage"]
        self.assertEqual(usage["calls"], 3)
        self.assertIsNone(usage["total_tokens"])
        proposal, first, retry = usage["requests"]
        self.assertEqual(proposal["status"], "received")
        self.assertEqual(first["timeout_phase"], "idle")
        self.assertEqual(first["total_tokens"], 9)
        self.assertGreater(first["ttft_seconds"], 0)
        self.assertEqual(retry["timeout_phase"], "ttft")
        self.assertIsNone(retry["ttft_seconds"])
        job = Path(status["job"])
        bundle = job / status["run_bundle"]
        self.assertEqual(list(job.glob("attempt-*/execution/run-*")), [bundle])
        with ZipFile(bundle / "reproduction.zip") as archive:
            report = json.loads(archive.read("report.json"))
        self.assertEqual(report["model_usage"], usage)
        self.assertEqual(report["outcome"], "matched")
        self.assertEqual(report["model_recovery"]["action"], "review_unavailable")
        self.assertNotIn("model_review", report)

    def test_streaming_rejects_incomplete_or_unsafe_replies_before_execution(self):
        (self.directory / "ci.log").write_text(SYNTHETIC_FAILURE_LOG)
        for attempt, mode in enumerate(("eof", "missing_stop", "length", "error", "credential"), start=1):
            def respond(body, output):
                brief = json.loads(body["messages"][-1]["content"])["brief"]
                answer = json.dumps(proposal_for(brief))
                if mode == "credential":
                    output.write(delta_event(FIXTURE_KEY[:5]))
                    answer = FIXTURE_KEY[5:]
                finish = {"length": "length", "missing_stop": None}.get(mode, "stop")
                output.write(delta_event(answer, finish=finish))
                if mode == "error":
                    output.write(b'data: {"error":{"message":"private failure"}}\n\n')
                if mode != "eof":
                    output.write(b"data: [DONE]\n\n")

            with self.subTest(mode=mode), self.model_endpoint(respond, raw=True) as api:
                result = self.ingest_github(*api, "--stream", "--recover-model-errors", run_attempt=attempt)
                self.assertEqual(result.returncode, 0, result.stderr)
                status = json.loads(result.stdout)
                self.assertEqual(status["model_usage"]["calls"], 1)
                self.assertEqual(status["state"], "completed_without_review")
                job = Path(status["job"])
                self.assertFalse(list(job.glob("attempt-*/response.json")))
                report = json.loads((job / status["run_bundle"] / "report.json").read_text())
                self.assertEqual(report["model_recovery"]["action"], "fixed_rule")
                self.assertEqual(report["outcome"], "matched")
                self.assertNotIn("private failure", result.stderr + json.dumps(report))
                self.assertNotIn(FIXTURE_KEY, result.stderr + json.dumps(report))

    def test_streaming_options_require_an_api_and_positive_limits(self):
        (self.directory / "ci.log").write_text(SYNTHETIC_FAILURE_LOG)
        api = ("--api-base", "http://127.0.0.1", "--model", "fixture")
        for flags in (("--fixed-rule", "--stream"), (*api, "--ttft-timeout", "1"),
                      (*api, "--stream", "--idle-timeout", "0"), (*api, "--stream", "--ttft-timeout", "301")):
            result = self.ingest_github(*flags)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("stream", result.stderr.lower())
        self.assertFalse(self.jobs.exists())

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


def delta_event(content, *, finish=None):
    choice = {"index": 0, "delta": {"content": content}, "finish_reason": finish}
    return f'data: {json.dumps({"choices": [choice]})}\n\n'.encode()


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
