"""Persist and advance one budgeted investigation per event."""

from collections.abc import Callable
from contextlib import closing, contextmanager
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from random import uniform
import sqlite3
import sys
from time import monotonic, sleep
from uuid import uuid4

from reprobench_models import ChatProvider, ModelReply, ModelRequestError, send_chat_request
from reprobench_proposals import ProposalImport, load_object, make_feedback
from reprobench_report import write_json, write_report_files
from reprobench_requests import Blocked, finish_request, recover_requests, reserve_request
from reprobench_workers import worker_lease, worker_status


def job_name(event_id: str) -> str:
    return "job-" + sha256(event_id.encode()).hexdigest()[:16]


def start_workflow(output: Path, event_id: str, settings: dict, brief: dict, *,
                   intake_files: dict[str, bytes] | None = None) -> Path:
    if not event_id.strip():
        raise ValueError("A workflow requires a nonempty event ID.")
    job = output.resolve() / job_name(event_id)
    job.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(job / "workflow.sqlite3")) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS workflow (
            id INTEGER PRIMARY KEY CHECK (id = 1), event_id TEXT NOT NULL,
            settings TEXT NOT NULL, brief TEXT NOT NULL, state TEXT NOT NULL,
            last_attempt TEXT, run_bundle TEXT
        )""")
        initial_settings = {"max_model_calls": 4, **settings}
        created = db.execute("""INSERT OR IGNORE INTO workflow (id, event_id, settings, brief, state)
            VALUES (1, ?, ?, ?, 'awaiting_proposal')""", (event_id, json.dumps(initial_settings), json.dumps(brief)))
        stored_event, stored_settings, stored_brief = db.execute(
            "SELECT event_id, settings, brief FROM workflow WHERE id = 1"
        ).fetchone()
        saved = json.loads(stored_settings)
        if "max_model_calls" not in settings:
            saved.pop("max_model_calls", None)
        if stored_event != event_id or saved != settings or json.loads(stored_brief) != brief:
            raise ValueError("This event already belongs to a workflow with different inputs or budget.")
        if created.rowcount:
            for name, content in (intake_files or {}).items():
                (job / name).write_bytes(content)
            write_json(job / "proposal-request.json", model_request("proposal", brief))
    return job


def workflow_status(job: Path) -> dict:
    with closing(open_ledger(job)) as db:
        db.execute("BEGIN")
        workflow = read_workflow(db, job)
        usage = read_usage(db, workflow)
    state = workflow["state"]
    next_request = {"awaiting_proposal": "proposal-request.json", "awaiting_review": "review-request.json"}.get(state)
    status = {
        "event_id": workflow["event_id"], "job": str(job.resolve()), "state": state,
        "request": next_request, "last_attempt": workflow["last_attempt"], "run_bundle": workflow["run_bundle"],
        "model_usage": usage,
    }
    if state.startswith("running_"):
        status["worker"] = worker_status(job)
    recovery = job / "worker-recovery.json"
    if recovery.exists():
        status["worker_recovery"] = load_object(recovery.read_text(encoding="utf-8"), "Worker recovery")
    return status


def model_usage(job: Path, workflow: sqlite3.Row) -> dict | None:
    with closing(open_ledger(job)) as db:
        return read_usage(db, workflow)


def read_usage(db: sqlite3.Connection, workflow: sqlite3.Row) -> dict | None:
    limit = json.loads(workflow["settings"]).get("max_model_calls")
    requests = []
    skipped = []
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "model_requests" in tables:
        attempts = set()
        for attempt, step, provider, model, result in db.execute(
            "SELECT attempt, step, provider, model, result FROM model_requests ORDER BY id"
        ):
            details = json.loads(result) if result else {"status": "reserved"}
            requests.append({"step": step, "provider": provider, "model": model, **details,
                             "retry": attempt in attempts})
            attempts.add(attempt)
    if "model_skips" in tables:
        skipped = [dict(row) for row in db.execute(
            "SELECT step, provider, model, status, reason, backoff_seconds FROM model_skips ORDER BY rowid"
        )]
    if limit is None and not requests and not skipped:
        return None  # Jobs created before metering have no historical request counts.
    summary = {"calls": len(requests), "max_calls": limit, "requests": requests, "skipped": skipped}
    summary["backoff_seconds"] = sum(item.get("backoff_seconds", 0) for item in requests + skipped)
    for field in ("prompt_tokens", "completion_tokens", "total_tokens", "reply_fetch_seconds"):
        values = [item.get(field) for item in requests]
        summary[field] = sum(values) if None not in values else None
    return summary


@contextmanager
def claim_step(job: Path, step: str, *, if_waiting: bool):
    workflow = load_workflow(job)
    waiting = f"awaiting_{step}"
    if workflow["state"] != waiting:
        if if_waiting:
            yield workflow, None
            return
        raise ValueError(f"Workflow is {workflow['state']}. A {step} response cannot advance it.")

    with worker_lease(job) as acquired:
        if not acquired:
            if if_waiting:
                yield load_workflow(job), None
                return
            raise ValueError("Another worker owns this workflow.")
        attempt_name = f"attempt-{uuid4().hex}"
        with closing(sqlite3.connect(job / "workflow.sqlite3")) as db, db:
            claimed = db.execute(
                "UPDATE workflow SET state = ?, last_attempt = ? WHERE id = 1 AND state = ? AND last_attempt IS ?",
                (f"running_{step}", attempt_name, waiting, workflow["last_attempt"]),
            )
        if claimed.rowcount != 1:
            if if_waiting:
                yield load_workflow(job), None
                return
            raise ValueError("Another worker advanced this workflow step.")

        attempt = job / attempt_name
        try:
            attempt.mkdir()
            yield workflow, attempt
        except (KeyboardInterrupt, OSError, ValueError, sqlite3.Error) as error:
            report = next((attempt / "execution").glob("run-*/report.json"), None)
            bundle = report.parent.relative_to(job).as_posix() if report else workflow["run_bundle"]
            state = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            finish_step(job, attempt_name, state, bundle)
            raise


def prepare_comparison(compare: Callable[..., int], attempt: Path, workflow: sqlite3.Row, brief: dict):
    settings = json.loads(workflow["settings"])
    brief_path = attempt / "brief.json"
    write_json(brief_path, brief)
    alternatives = settings["alternatives"]
    comparison = partial(
        compare, Path(settings["template"]), Path(settings["case"]), attempt / "execution", settings["timeout"],
        max_revisions=settings["max_revisions"], alternatives_path=Path(alternatives) if alternatives else None,
        ci_failure=settings.get("ci_failure"),
    )
    return comparison, brief_path


def run_fixed_rule(job: Path, compare: Callable[..., int]) -> int:
    with claim_step(job, "proposal", if_waiting=True) as (workflow, attempt):
        if attempt is None:
            return {"needs_evidence": 1, "failed": 2, "interrupted": 130}.get(workflow["state"], 0)
        brief = json.loads(workflow["brief"])
        audit = {"step": "proposal", "source": "Fixed rule", "brief_id": brief["brief_id"], "model_calls": []}
        if "compare_revisions" not in brief["available_actions"]:
            reason = "The revision budget does not allow the fixed comparison."
            write_json(attempt / "attempt.json", {**audit, "action": "request_evidence", "reason": reason})
            print(reason, file=sys.stderr)
            finish_step(job, attempt.name, "needs_evidence", None)
            return 1

        write_json(attempt / "attempt.json", {**audit, "action": "compare_revisions"})
        comparison, brief_path = prepare_comparison(compare, attempt, workflow, brief)
        code = comparison(fixed_brief=brief_path)
        (bundle,) = (attempt / "execution").glob("run-*")
        state = {0: "completed", 1: "needs_evidence", 130: "interrupted"}[code]
        run_bundle = bundle.relative_to(job).as_posix()
        update_report(job, workflow, run_bundle)
        finish_step(job, attempt.name, state, run_bundle)
        return code


def advance_workflow(
    job: Path,
    step: str,
    get_reply: ChatProvider | Callable[[dict], ModelReply],
    compare: Callable[..., int],
    record_review: Callable[..., int],
    *,
    if_waiting: bool = False,
    recover_model_errors: bool = False,
    model_retries: int = 1,
) -> int:
    job = job.resolve()
    recovery = job / "worker-recovery.json"
    if if_waiting and recovery.exists():
        record = load_object(recovery.read_text(encoding="utf-8"), "Worker recovery")
        if (record["action"] == "resume_pending" and record["step"] == step
                and record["attempt"] == load_workflow(job)["last_attempt"]):
            print("Use workflow advance to resume this recovered step explicitly.", file=sys.stderr)
            return 2
    with claim_step(job, step, if_waiting=if_waiting) as (workflow, attempt):
        if attempt is None:
            return 0
        run_bundle = workflow["run_bundle"]
        brief = json.loads(workflow["brief"])
        if step == "review" and run_bundle is None:
            raise ValueError("A workflow review requires a saved run.")
        feedback = load_feedback(job / run_bundle) if step == "review" else None
        request = model_request(step, brief, feedback)
        write_json(attempt / "worker.json", {"recover_model_errors": recover_model_errors})
        write_json(attempt / "request.json", request)
        limit = json.loads(workflow["settings"]).get("max_model_calls")
        reply, audit = request_reply(attempt, request, get_reply, model_retries if recover_model_errors else 0, limit)
        if reply is not None:
            temporary = attempt / ".response.tmp"
            temporary.write_bytes(reply.text.encode("utf-8"))
            temporary.replace(attempt / "response.json")
        return apply_reply(job, workflow, attempt, step, reply, audit, compare, record_review, recover_model_errors)


def apply_reply(job: Path, workflow: sqlite3.Row, attempt: Path, step: str, reply: ModelReply | None,
                audit: dict, compare: Callable, record_review: Callable, recover_model_errors: bool) -> int:
    waiting = f"awaiting_{step}"
    run_bundle = workflow["run_bundle"]
    brief = json.loads(workflow["brief"])
    recoverable = audit["model_calls"] or audit["status"] in ("budget_exhausted", "circuit_open", "concurrency_limit")
    if reply is None and not (recover_model_errors and recoverable):
        if run_bundle is not None:
            update_report(job, workflow, run_bundle)
        finish_step(job, attempt.name, waiting, run_bundle)
        return 2

    answer = attempt / "response.json"
    recovery = None
    review = None
    if step == "review":
        code = record_review(job / run_bundle, answer, reply.source, attempt_id=attempt.name) if reply is not None else 2
        state = "completed" if code == 0 else waiting
        if code == 0:
            review = {"source": reply.source, **load_object(reply.text, "Review")}
        if recover_model_errors and code == 2:
            recovery = "review_unavailable"
            state, code = "completed_without_review", 0
    else:
        comparison, brief_path = prepare_comparison(compare, attempt, workflow, brief)
        code = comparison(imported=ProposalImport(brief_path, answer, reply.source, None)) if reply is not None else 2
        if recover_model_errors and code == 2:
            if "compare_revisions" in brief["available_actions"]:
                recovery = "fixed_rule"
                code = comparison(fixed_brief=brief_path)
            else:
                recovery, code = "needs_evidence", 1

        state = "needs_evidence" if code == 1 else waiting
        runs = list((attempt / "execution").glob("run-*"))
        if runs:
            (bundle,) = runs
            run_bundle = bundle.relative_to(job).as_posix()
            if code == 130:
                state = "interrupted"
            elif recovery is not None:
                state = "completed_without_review"
            else:
                state = "awaiting_review"
                feedback = load_feedback(bundle)
                write_json(job / "review-request.json", model_request("review", brief, feedback))

    decision = None
    if recovery is not None:
        reason = audit["error"] if reply is None else f"The model {step} was rejected."
        if recovery == "needs_evidence":
            reason += " The revision budget does not allow the fixed comparison."
        decision = {"step": step, "action": recovery, "reason": reason, "model_calls": len(audit["model_calls"])}
        audit["recovery"] = decision
        write_json(attempt / "attempt.json", audit)
    if run_bundle is not None:
        update_report(job, workflow, run_bundle, decision, review)
    finish_step(job, attempt.name, state, run_bundle)
    return code


def recover_workflow(job: Path, compare: Callable, record_review: Callable, read_bundle: Callable,
                     *, automatic: bool = False, fixed_only: bool = False) -> int | None:
    """Reconcile one abandoned attempt without resending any model request."""
    job = job.resolve()
    observed = load_workflow(job)
    if not observed["state"].startswith("running_"):
        return None
    if automatic and not (job / ".worker.lock").exists():
        raise ValueError("Untracked worker. Stop older workers before running workflow recover.")
    with worker_lease(job) as acquired:
        if not acquired:
            if automatic:
                return 0
            raise ValueError("The workflow has an active worker.")
        workflow = load_workflow(job)
        if (workflow["state"] != observed["state"] or workflow["last_attempt"] != observed["last_attempt"]):
            return 0
        step = workflow["state"].removeprefix("running_")
        attempt = job / workflow["last_attempt"]
        attempt.mkdir(exist_ok=True)
        audit_path = attempt / "attempt.json"
        audit = load_object(audit_path.read_text(encoding="utf-8"), "Attempt") if audit_path.exists() else {}
        if fixed_only and audit.get("source") != "Fixed rule":
            raise ValueError("Run workflow recover to reconcile the interrupted model step.")
        calls = recover_requests(attempt)
        record = {"attempt": attempt.name, "step": step,
                  "unknown_calls": sum(call["status"] == "unknown" for call in calls)}
        runs = list((attempt / "execution").glob("run-*"))
        if runs:
            if step != "proposal" or len(runs) != 1:
                raise ValueError("Expected one proposal comparison in the abandoned attempt.")
            return recover_comparison(job, workflow, runs[0], record, audit, read_bundle)

        if step == "review":
            bundle = job / workflow["run_bundle"]
            check_checkpoint(bundle, workflow, read_bundle)
            load_feedback(bundle)
        settings = attempt / "worker.json"
        policy = load_object(settings.read_text(encoding="utf-8"), "Worker") if settings.exists() else {}
        answer = attempt / "response.json"
        reply = None
        if answer.exists() and audit.get("status") == "received":
            reply = ModelReply(answer.read_bytes().decode("utf-8"), audit["source"])
            record.update(action="resume_reply", reason="Resumed validation of the saved model response.")
        elif calls and policy.get("recover_model_errors"):
            record.update(action="fallback", reason="No complete response survived. The request was not resent.")
        else:
            record.update(action="resume_pending", reason="Returned the unfinished step to manual processing.")
        write_json(job / "worker-recovery.json", record)
        audit["model_calls"] = calls
        if reply is None:
            audit.update(step=step, status="worker_lost", error=record["reason"])
        write_json(audit_path, audit)
        if record["action"] == "resume_pending":
            if workflow["run_bundle"]:
                update_report(job, workflow, workflow["run_bundle"])
            finish_step(job, attempt.name, f"awaiting_{step}", workflow["run_bundle"])
            return 0
        return apply_reply(job, workflow, attempt, step, reply, audit, compare, record_review,
                           policy.get("recover_model_errors", False))


def check_checkpoint(bundle: Path, workflow: sqlite3.Row, read_bundle: Callable) -> dict:
    report = read_bundle(bundle)
    brief = json.loads(workflow["brief"])
    selection = report.get("selection")
    if (report.get("run_id") != bundle.name or report.get("budget") != brief["budget"]
            or not isinstance(selection, dict)
            or selection.get("brief_id", selection.get("proposal_brief_id")) != brief["brief_id"]):
        raise ValueError("The saved comparison does not match the abandoned workflow.")
    return report


def recover_comparison(job: Path, workflow: sqlite3.Row, bundle: Path, record: dict, audit: dict,
                       read_bundle: Callable) -> int:
    # Creating run-* precedes compilation. Never call the runner again once this
    # boundary has been crossed, even if no measurements reached disk.
    attempt = record["attempt"]
    if not (bundle / "report.json").exists():
        record.update(action="interrupted", reason="Execution started without a saved measurement checkpoint.")
        write_json(job / "worker-recovery.json", record)
        finish_step(job, attempt, "interrupted", None)
        return 130
    report = check_checkpoint(bundle, workflow, read_bundle)
    brief = json.loads(workflow["brief"])
    selection = report["selection"]
    run_bundle = bundle.relative_to(job).as_posix()
    code = 0 if report["outcome"] == "matched" else 1
    decision = audit.get("recovery")
    if report.get("pending_revision") or report["outcome"] == "cancelled":
        state, code = "interrupted", 130
        record.update(action="interrupted", reason="Kept partial measurements. Unconfirmed work was not repeated.")
    else:
        record.update(action="restore_run", reason="Restored the saved comparison without repeating execution.")
        if "proposal_brief_id" in selection:
            feedback = make_feedback(report)
            write_json(bundle / "feedback.json", feedback)
            write_json(job / "review-request.json", model_request("review", brief, feedback))
            state = "awaiting_review"
        elif audit.get("source") == "Fixed rule":
            state = "completed" if code == 0 else "needs_evidence"
        else:
            state = "completed_without_review"
            decision = decision or {"step": "proposal", "action": "fixed_rule",
                                    "reason": audit.get("error", "The model proposal was rejected."),
                                    "model_calls": len(audit["model_calls"])}
    write_json(job / "worker-recovery.json", record)
    update_report(job, workflow, run_bundle, decision)
    finish_step(job, attempt, state, run_bundle)
    return code


def update_report(job: Path, workflow: sqlite3.Row, run_bundle: str,
                  recovery: dict | None = None, review: dict | None = None):
    bundle = job / run_bundle
    report_path = bundle / "report.json"
    report = load_object(report_path.read_text(encoding="utf-8"), "Report")
    if recovery is not None:
        report["model_recovery"] = recovery
    if review is not None:
        report["model_review"] = review
    worker_record = job / "worker-recovery.json"
    if worker_record.exists():
        report["worker_recovery"] = load_object(worker_record.read_text(encoding="utf-8"), "Worker recovery")
    report["model_usage"] = model_usage(job, workflow)
    write_json(report_path, report)
    write_report_files(bundle, report)


def request_reply(
    attempt: Path, request: dict, get_reply: ChatProvider | Callable[[dict], ModelReply],
    retries: int, limit: int | None,
) -> tuple[ModelReply | None, dict]:
    calls = []
    step = request["step"]
    backoff = 0
    for index in range(retries + 1):
        reservation = None
        started = monotonic()
        try:
            if isinstance(get_reply, ChatProvider):
                packet = get_reply.prepare(request)
                reservation = reserve_request(attempt, step, get_reply, limit, backoff)
                if isinstance(reservation, Blocked):
                    audit = {"step": step, "status": reservation.status, "error": reservation.reason,
                             "model_calls": calls}
                    write_json(attempt / "attempt.json", audit)
                    print(reservation.reason, file=sys.stderr)
                    return None, audit
                started = monotonic()
                reply = send_chat_request(packet, get_reply)
            else:
                reply = get_reply(request)
        except (OSError, ValueError) as error:
            reply = None
            call = {"status": "model_error", "error": str(error)}
            if isinstance(error, ModelRequestError):
                call.update(error.usage or {}, ttft_seconds=error.ttft_seconds, timeout_phase=error.timeout_phase,
                            transient=error.retryable or error.http_status == 429)
                if error.http_status is not None:
                    call["http_status"] = error.http_status
                if error.retry_after_seconds is not None:
                    call["retry_after_seconds"] = error.retry_after_seconds
            retry_next = isinstance(error, ModelRequestError) and error.retryable
            print(f"Model step failed. {error}", file=sys.stderr)
        else:
            call = {"status": "received", "source": reply.source, "model": reply.model, **(reply.usage or {})}
            if reservation is not None:
                call["ttft_seconds"] = reply.ttft_seconds
            retry_next = False
        call["reply_fetch_seconds"] = monotonic() - started
        if reservation is not None:
            stream = get_reply.stream
            call.update(provider=get_reply.name, model=get_reply.model, stream=stream is not None,
                        timeout_seconds=get_reply.timeout, backoff_seconds=backoff)
            if stream:
                call.update(ttft_timeout_seconds=stream.ttft, idle_timeout_seconds=stream.idle)
            finish_request(attempt.parent, reservation, call)
            calls.append(call)
        audit = {"step": step, **call, "model_calls": calls}
        write_json(attempt / "attempt.json", audit)
        if not retry_next or index == retries or "circuit_open_seconds" in call:
            break
        if reservation is not None and not reservation.last_call:
            # Full jitter. Do not hold a capacity slot while waiting to retry.
            started = monotonic()
            sleep(uniform(0, 0.25 * 2 ** index))
            backoff = monotonic() - started
    return reply, audit


def model_request(step: str, brief: dict, feedback: dict | None = None) -> dict:
    request = {"step": step, "brief": brief}
    if feedback is not None:
        request["instructions"] = "Review the actual measurements. Return JSON with exactly the fields in review_format."
        request["feedback"] = feedback
    return request


def load_feedback(bundle: Path) -> dict:
    report = load_object((bundle / "report.json").read_text(encoding="utf-8"), "Report")
    stored = load_object((bundle / "feedback.json").read_text(encoding="utf-8"), "Feedback")
    try:
        expected = make_feedback(report)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError("A saved proposal run is required for a workflow review.") from error
    if stored != expected:
        raise ValueError("The feedback must match the saved report before requesting a model review.")
    return expected


def open_ledger(job: Path) -> sqlite3.Connection:
    database = job / "workflow.sqlite3"
    if not database.is_file():
        raise ValueError(f"Workflow database missing from {job}.")
    db = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def load_workflow(job: Path) -> sqlite3.Row:
    with closing(open_ledger(job)) as db:
        return read_workflow(db, job)


def read_workflow(db: sqlite3.Connection, job: Path) -> sqlite3.Row:
    workflow = db.execute("SELECT * FROM workflow WHERE id = 1").fetchone()
    if workflow is None:
        raise ValueError(f"Workflow record missing from {job}.")
    return workflow


def finish_step(job: Path, attempt: str, state: str, run_bundle: str | None):
    with closing(sqlite3.connect(job / "workflow.sqlite3")) as db, db:
        result = db.execute("""UPDATE workflow SET state = ?, run_bundle = ?
            WHERE id = 1 AND last_attempt = ? AND state IN ('running_proposal', 'running_review')""",
            (state, run_bundle, attempt))
        if result.rowcount != 1:
            raise ValueError("This attempt no longer owns the workflow step.")
