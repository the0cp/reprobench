"""Exercise shared provider admission using independent SQLite connections."""

from concurrent.futures import ThreadPoolExecutor
from email.utils import formatdate
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch

from reprobench_models import ChatProvider, retry_after
from reprobench_requests import Blocked, Reservation, finish_request, reserve_request


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.jobs = [Path(temporary.name) / f"job-{i}" for i in range(8)]
        for job in self.jobs:
            job.mkdir()
        self.provider = ChatProvider("fixture", "https://provider.example/v1", "test", "TEST_KEY", 60)

    def reserve(self, index):
        return reserve_request(self.jobs[index] / "attempt", "proposal", self.provider, 1, 0)

    def test_parallel_jobs_reserve_at_most_four_slots_and_rejections_keep_their_budget(self):
        barrier = Barrier(len(self.jobs))

        def enter(index):
            barrier.wait(timeout=10)
            return self.reserve(index)

        with ThreadPoolExecutor(max_workers=len(self.jobs)) as workers:
            results = list(workers.map(enter, range(len(self.jobs))))
        admitted = [i for i, item in enumerate(results) if isinstance(item, Reservation)]
        blocked = [i for i, item in enumerate(results) if isinstance(item, Blocked)]
        self.assertEqual(len(admitted), 4)
        self.assertEqual(len(blocked), 4)
        self.assertTrue(all(results[i].status == "concurrency_limit" for i in blocked))
        index = admitted[0]
        finish_request(self.jobs[index], results[index], {"status": "received"})
        self.assertEqual(self.reserve(index).status, "budget_exhausted")
        self.assertIsInstance(self.reserve(blocked[0]), Reservation)

    @patch("reprobench_requests.time", return_value=100)
    def test_recovery_is_single_flight_and_old_success_cannot_clear_the_circuit(self, clock):
        calls = [self.reserve(i) for i in range(4)]
        for index in range(3):
            finish_request(self.jobs[index], calls[index], {"status": "model_error", "transient": True})
        finish_request(self.jobs[3], calls[3], {"status": "received"})
        self.assertEqual(self.reserve(4).status, "circuit_open")
        clock.return_value = 130
        probe = self.reserve(4)
        self.assertTrue(probe.probe)
        self.assertEqual(self.reserve(5).status, "circuit_open")
        finish_request(self.jobs[4], probe, {"status": "model_error", "transient": True})
        self.assertEqual(self.reserve(5).status, "circuit_open")
        clock.return_value = 160
        second = self.reserve(5)
        self.assertTrue(second.probe)
        finish_request(self.jobs[5], second, {"status": "received"})
        self.assertFalse(self.reserve(6).probe)
        self.assertFalse(self.reserve(7).probe)

    @patch("reprobench_requests.time", return_value=100)
    def test_lost_worker_releases_capacity_after_its_deadline_without_refunding_the_call(self, clock):
        for index in range(4):
            self.assertIsInstance(self.reserve(index), Reservation)
        self.assertEqual(self.reserve(4).status, "concurrency_limit")
        clock.return_value = 166
        self.assertIsInstance(self.reserve(4), Reservation)
        self.assertEqual(self.reserve(0).status, "budget_exhausted")

    def test_retry_after_supports_http_dates_and_caps_untrusted_delays(self):
        with patch("reprobench_models.time", return_value=100):
            self.assertEqual(retry_after(formatdate(160, usegmt=True)), 60)
            self.assertEqual(retry_after(formatdate(90, usegmt=True)), 0)
        self.assertEqual(retry_after("9999999999"), 86400)
        self.assertEqual(retry_after("00000012"), 12)
        self.assertIsNone(retry_after("invalid"))
