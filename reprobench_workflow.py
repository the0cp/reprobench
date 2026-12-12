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
from reprobench_report import write_report_files
from reprobench_requests import Blocked, finish_request, reserve_request


def start_workflow(output: Path, event_id: str, settings: dict, brief: dict, *,
                   intake_files: dict[str, bytes] | None = None) -> Path:
    if not event_id.strip():
        raise ValueError("A workflow requires a nonempty event ID.")
    job_id = sha256(event_id.encode()).hexdigest()[:16]
    job = output.resolve() / f"job-{job_id}"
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
    workflow = load_workflow(job)
    state = workflow["state"]
    next_request = {"awaiting_proposal": "proposal-request.json", "awaiting_review": "review-request.json"}.get(state)
    return {
        "event_id": workflow["event_id"], "job": str(job.resolve()), "state": state,
        "request": next_request, "last_attempt": workflow["last_attempt"], "run_bundle": workflow["run_bundle"],
        "model_usage": model_usage(job, workflow),
    }


def model_usage(job: Path, workflow: sqlite3.Row) -> dict | None:
    limit = json.loads(workflow["settings"]).get("max_model_calls")
    requests = []
    skipped = []
    with closing(sqlite3.connect(job / "workflow.sqlite3")) as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "model_requests" in tables:
            for step, provider, model, result in db.execute(
                "SELECT step, provider, model, result FROM model_requests ORDER BY id"
            ):
                details = json.loads(result) if result else {"status": "reserved"}
                requests.append({"step": step, "provider": provider, "model": model, **details})
        if "model_skips" in tables:
            db.row_factory = sqlite3.Row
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

    attempt_name = f"attempt-{uuid4().hex}"
    with closing(sqlite3.connect(job / "workflow.sqlite3")) as db, db:
        claimed = db.execute(
            "UPDATE workflow SET state = ?, last_attempt = ? WHERE id = 1 AND state = ?",
            (f"running_{step}", attempt_name, waiting),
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
    record_review: Callable[[Path, Path, str], int],
    *,
    if_waiting: bool = False,
    recover_model_errors: bool = False,
    model_retries: int = 1,
) -> int:
    job = job.resolve()
    waiting = f"awaiting_{step}"
    with claim_step(job, step, if_waiting=if_waiting) as (workflow, attempt):
        if attempt is None:
            return 0
        run_bundle = workflow["run_bundle"]
        brief = json.loads(workflow["brief"])
        if step == "review" and run_bundle is None:
            raise ValueError("A workflow review requires a saved run.")
        feedback = load_feedback(job / run_bundle) if step == "review" else None
        request = model_request(step, brief, feedback)
        write_json(attempt / "request.json", request)
        limit = json.loads(workflow["settings"]).get("max_model_calls")
        reply, audit = request_reply(attempt, request, get_reply, model_retries if recover_model_errors else 0, limit)
        recoverable = audit["model_calls"] or audit["status"] in ("budget_exhausted", "circuit_open", "concurrency_limit")
        if reply is None and not (recover_model_errors and recoverable):
            if run_bundle is not None:
                update_report(job, workflow, run_bundle)
            finish_step(job, attempt.name, waiting, run_bundle)
            return 2

        answer = attempt / "response.json"
        if reply is not None:
            answer.write_bytes(reply.text.encode("utf-8"))

        recovery = None
        review = None
        if step == "review":
            code = record_review(job / run_bundle, answer, reply.source) if reply is not None else 2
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


def update_report(job: Path, workflow: sqlite3.Row, run_bundle: str,
                  recovery: dict | None = None, review: dict | None = None):
    bundle = job / run_bundle
    report_path = bundle / "report.json"
    report = load_object(report_path.read_text(encoding="utf-8"), "Report")
    if recovery is not None:
        report["model_recovery"] = recovery
    if review is not None:
        report["model_review"] = review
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


def load_workflow(job: Path) -> sqlite3.Row:
    database = job / "workflow.sqlite3"
    if not database.is_file():
        raise ValueError(f"Workflow database missing from {job}.")
    with closing(sqlite3.connect(database)) as db:
        db.row_factory = sqlite3.Row
        workflow = db.execute("SELECT * FROM workflow WHERE id = 1").fetchone()
    if workflow is None:
        raise ValueError(f"Workflow record missing from {job}.")
    return workflow


def finish_step(job: Path, attempt: str, state: str, run_bundle: str | None):
    with closing(sqlite3.connect(job / "workflow.sqlite3")) as db, db:
        db.execute("UPDATE workflow SET state = ?, run_bundle = ? WHERE id = 1 AND last_attempt = ?",
                   (state, run_bundle, attempt))


def write_json(path: Path, document: dict):
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
