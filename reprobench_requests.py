"""Reserve API calls and coordinate model traffic across jobs in one output directory."""

from contextlib import closing, contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from time import time
from uuid import uuid4

from reprobench_models import ChatProvider


MAX_IN_FLIGHT = 4
FAILURE_THRESHOLD = 3
COOLDOWN_SECONDS = 30


@dataclass(frozen=True)
class Reservation:
    request_id: int
    pool: str
    slot: str
    generation: int
    probe: bool
    last_call: bool


@dataclass(frozen=True)
class Blocked:
    status: str
    reason: str


@contextmanager
def request_transaction(job: Path):
    # Lock both ledgers only for admission or settlement, never during network I/O.
    with closing(sqlite3.connect(job / "workflow.sqlite3")) as db, db:
        db.execute("ATTACH DATABASE ? AS shared", (str(job.parent / ".reprobench-providers.sqlite3"),))
        db.execute("BEGIN IMMEDIATE")
        yield db


def reserve_request(attempt: Path, step: str, provider: ChatProvider, limit: int | None,
                    backoff: float) -> Reservation | Blocked:
    identity = [provider.base_url.rstrip("/"), provider.model]
    pool = sha256(json.dumps(identity).encode()).hexdigest()
    with request_transaction(attempt.parent) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS model_requests (
            id INTEGER PRIMARY KEY, attempt TEXT NOT NULL, step TEXT NOT NULL,
            provider TEXT NOT NULL, model TEXT NOT NULL, result TEXT
        )""")
        count = db.execute("SELECT COUNT(*) FROM model_requests").fetchone()[0]
        if limit is not None and count >= limit:
            return Blocked("budget_exhausted", "The workflow model call budget is exhausted.")
        db.execute("""CREATE TABLE IF NOT EXISTS shared.circuits (
            pool TEXT PRIMARY KEY, failures INTEGER DEFAULT 0, reopen_at REAL DEFAULT 0, generation INTEGER DEFAULT 0
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS shared.slots (
            id TEXT PRIMARY KEY, pool TEXT NOT NULL, expires REAL NOT NULL
        )""")
        db.execute("INSERT OR IGNORE INTO shared.circuits (pool) VALUES (?)", (pool,))
        reopen_at, generation = db.execute(
            "SELECT reopen_at, generation FROM shared.circuits WHERE pool = ?", (pool,)
        ).fetchone()
        now = time()
        db.execute("DELETE FROM shared.slots WHERE expires <= ?", (now,))
        busy = db.execute("SELECT COUNT(*) FROM shared.slots WHERE pool = ?", (pool,)).fetchone()[0]
        probe = reopen_at > 0
        blocked = None
        if now < reopen_at or (probe and busy):
            blocked = Blocked("circuit_open", "The provider circuit is open or a recovery probe is in progress.")
        elif busy >= MAX_IN_FLIGHT:
            blocked = Blocked("concurrency_limit", "The provider concurrency limit was reached.")
        if blocked:
            db.execute("""CREATE TABLE IF NOT EXISTS model_skips (
                attempt TEXT, step TEXT, provider TEXT, model TEXT, status TEXT, reason TEXT, backoff_seconds REAL
            )""")
            db.execute("INSERT INTO model_skips VALUES (?, ?, ?, ?, ?, ?, ?)",
                       (attempt.name, step, provider.name, provider.model, blocked.status, blocked.reason, backoff))
            return blocked

        # Reserve before sending. A crashed worker can still have spent a call,
        # but its capacity slot expires after the request deadline and cleanup.
        slot = uuid4().hex
        db.execute("INSERT INTO shared.slots VALUES (?, ?, ?)", (slot, pool, now + provider.timeout + 5))
        cursor = db.execute("INSERT INTO model_requests (attempt, step, provider, model) VALUES (?, ?, ?, ?)",
                            (attempt.name, step, provider.name, provider.model))
        return Reservation(cursor.lastrowid, pool, slot, generation, probe, count + 1 == limit)


def finish_request(job: Path, reservation: Reservation, call: dict) -> None:
    with request_transaction(job) as db:
        released = db.execute("DELETE FROM shared.slots WHERE id = ?", (reservation.slot,))
        failures, generation = db.execute(
            "SELECT failures, generation FROM shared.circuits WHERE pool = ?", (reservation.pool,)
        ).fetchone()
        call["probe"] = reservation.probe
        # Late calls still belong in their own job ledger. They cannot close a
        # circuit that opened after they started.
        if released.rowcount and generation == reservation.generation:
            reopen_at = 0
            if call.get("transient") or (reservation.probe and call["status"] != "received"):
                failures += 1
                delay = call.get("retry_after_seconds")
                if delay or failures >= FAILURE_THRESHOLD or reservation.probe:
                    cooldown = delay or COOLDOWN_SECONDS
                    reopen_at = time() + cooldown
                    generation += 1
                    call["circuit_open_seconds"] = cooldown
            else:
                failures = 0
            db.execute("UPDATE shared.circuits SET failures = ?, reopen_at = ?, generation = ? WHERE pool = ?",
                       (failures, reopen_at, generation, reservation.pool))
        db.execute("UPDATE model_requests SET result = ? WHERE id = ? AND result IS NULL",
                   (json.dumps(call), reservation.request_id))


def recover_requests(attempt: Path) -> list[dict]:
    # The provider may have accepted a request before the worker disappeared.
    # Keep the charge and let the in-flight slot expire at its original deadline.
    with closing(sqlite3.connect(attempt.parent / "workflow.sqlite3")) as db, db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='model_requests'").fetchone():
            return []
        unknown = {"status": "unknown", "error": "Worker stopped before the request outcome was recorded."}
        db.execute("UPDATE model_requests SET result = ? WHERE attempt = ? AND result IS NULL",
                   (json.dumps(unknown), attempt.name))
        return [json.loads(result) for (result,) in db.execute(
            "SELECT result FROM model_requests WHERE attempt = ? ORDER BY id", (attempt.name,)
        )]
