"""Check offline snapshots against durable, synthetic request histories."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from reprobench_metrics import collect_metrics, render_metrics
from reprobench_models import ChatProvider
from reprobench_requests import finish_request, reserve_request
from reprobench_workflow import start_workflow


class MetricsTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "runs #1"
        self.job = start_workflow(self.root, "private-event", {"max_model_calls": 120}, {"log": "private-log"})
        self.provider = ChatProvider("fixture", "https://example.invalid/v1", "synthetic", "UNUSED_KEY", 5)

    def test_nearest_rank_counts_only_observed_timings_without_changing_job_files(self):
        for index in range(100, 0, -1):
            call = reserve_request(self.job / f"attempt-{index}", "proposal", self.provider, 120, 0)
            result = {"status": "received", "reply_fetch_seconds": index / 100, "total_tokens": index}
            if index % 2 == 0:
                result["ttft_seconds"] = index / 200
            finish_request(self.job, call, result)

        def fingerprint():
            return {p: sha256(p.read_bytes()).digest() for p in self.root.rglob("*") if p.is_file()}

        before = fingerprint()
        result = collect_metrics([self.root, self.job, self.root], [])
        self.assertEqual(fingerprint(), before)
        self.assertEqual(result["jobs"]["count"], 1)
        self.assertIsNone(result["jobs"]["degradation_rate"])
        calls = result["requests"]
        self.assertEqual(calls["calls"], 100)
        self.assertEqual(calls["retries"], 0)
        self.assertEqual(calls["total_tokens"], 5050)
        self.assertEqual(calls["elapsed_seconds"], {"samples": 100, "p50": 0.5, "p95": 0.95, "p99": 0.99})
        self.assertEqual(calls["ttft_seconds"], {"samples": 50, "p50": 0.25, "p95": 0.48, "p99": 0.5})
        self.assertEqual(result["steps"]["proposal"], calls)

    def test_unknown_calls_missing_tokens_and_local_skips_do_not_bias_rates(self):
        other = ChatProvider("other", "https://other.invalid", "<script>example</script>", "OTHER_KEY", 5)
        for index, phase in enumerate(("ttft", "idle")):
            call = reserve_request(self.job / f"attempt-{index}", "proposal", self.provider, 120, 0)
            finish_request(self.job, call, {"status": "model_error", "timeout_phase": phase, "transient": True,
                                            "reply_fetch_seconds": 1.0, "ttft_seconds": 0.1 if index else None})
        success = reserve_request(self.job / "attempt-1", "proposal", self.provider, 120, 0)
        finish_request(self.job, success, {"status": "received", "reply_fetch_seconds": 0.5, "total_tokens": 23})
        for index in range(6):
            reserve_request(self.job / f"review-{index}", "review", other, 120, 0)
        metrics = collect_metrics([self.job], [])
        self.assertEqual(metrics["jobs"]["blocked"], {"concurrency_limit": 1})
        requests = metrics["requests"]
        self.assertEqual(requests["calls"], 7)
        self.assertEqual(requests["skipped"], 2)
        self.assertEqual(requests["finished"], 3)
        self.assertEqual(requests["reserved"], 4)
        self.assertEqual(requests["timeout_rate"], 2 / 3)
        self.assertEqual(requests["error_rate"], 2 / 3)
        self.assertEqual(requests["timeout_phases"], {"ttft": 1, "idle": 1})
        self.assertEqual(requests["ttft_seconds"]["samples"], 1)
        self.assertEqual(requests["retries"], 1)
        self.assertIsNone(requests["total_tokens"])
        self.assertEqual(requests["reported_tokens"], 23)
        self.assertEqual(requests["calls_with_tokens"], 1)
        first, second = metrics["providers"]
        self.assertEqual(first["timeout_rate"], 2 / 3)
        self.assertIsNone(second["timeout_rate"])
        self.assertIsNone(second["elapsed_seconds"]["p95"])
        html = render_metrics(metrics)
        self.assertIn("&lt;script&gt;example&lt;/script&gt;", html)
        self.assertIn("66.7%", html)
        for private in ("private-event", "private-log", "OTHER_KEY", "other.invalid", str(self.root)):
            self.assertNotIn(private, str(metrics))
            self.assertNotIn(private, html)
        self.assertNotIn("<script>", html)

    def test_older_failures_and_unmetered_jobs_remain_distinguishable(self):
        for i, error in enumerate(("The model request timed out.", "Model endpoint returned HTTP 429.")):
            call = reserve_request(self.job / f"attempt-{i}", "review", self.provider, 120, 0)
            finish_request(self.job, call, {"status": "model_error", "error": error})
        start_workflow(self.root, "older-job", {"max_model_calls": None}, {})
        metrics = collect_metrics([self.root], [])
        self.assertEqual(metrics["jobs"]["unmetered"], 1)
        self.assertEqual(metrics["requests"]["timeout_phases"], {"unspecified": 1})
        self.assertEqual(metrics["requests"]["rate_limited"], 1)
        self.assertEqual(metrics["requests"]["elapsed_seconds"]["samples"], 0)

    def test_empty_directories_and_invalid_inputs(self):
        empty = self.root / "empty"
        empty.mkdir()
        result = collect_metrics([empty], [])
        self.assertEqual(result["jobs"]["count"], 0)
        self.assertIsNone(result["requests"]["timeout_rate"])
        self.assertIn("No provider activity", render_metrics(result))
        with self.assertRaisesRegex(ValueError, "--jobs"):
            collect_metrics([], [])
        with self.assertRaisesRegex(ValueError, "missing"):
            collect_metrics([empty / "missing"], [])
        (empty / "job-broken").mkdir()
        with self.assertRaisesRegex(ValueError, "database missing"):
            collect_metrics([empty], [])
        self.assertFalse((empty / "job-broken/workflow.sqlite3").exists())
