"""Persist and advance one budgeted investigation per event."""

from collections.abc import Callable
from contextlib import closing
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys
from time import monotonic
from uuid import uuid4

from reprobench_models import ModelReply, ModelRequestError
from reprobench_proposals import ProposalImport, load_object, make_feedback
from reprobench_report import write_report_files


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
        created = db.execute("""INSERT OR IGNORE INTO workflow (id, event_id, settings, brief, state)
            VALUES (1, ?, ?, ?, 'awaiting_proposal')""", (event_id, json.dumps(settings), json.dumps(brief)))
        stored_event, stored_settings, stored_brief = db.execute(
            "SELECT event_id, settings, brief FROM workflow WHERE id = 1"
        ).fetchone()
        if stored_event != event_id or json.loads(stored_settings) != settings or json.loads(stored_brief) != brief:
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
    }


def advance_workflow(
    job: Path,
    step: str,
    get_reply: Callable[[dict], ModelReply],
    compare: Callable[..., int],
    record_review: Callable[[Path, Path, str], int],
    *,
    if_waiting: bool = False,
    recover_model_errors: bool = False,
) -> int:
    job = job.resolve()
    workflow = load_workflow(job)
    waiting = f"awaiting_{step}"
    if workflow["state"] != waiting:
        if if_waiting:
            return 0
        raise ValueError(f"Workflow is {workflow['state']}. A {step} response cannot advance it.")

    attempt_name = f"attempt-{uuid4().hex}"
    with closing(sqlite3.connect(job / "workflow.sqlite3")) as db, db:
        claimed = db.execute(
            "UPDATE workflow SET state = ?, last_attempt = ? WHERE id = 1 AND state = ?",
            (f"running_{step}", attempt_name, waiting),
        )
        if claimed.rowcount != 1:
            if if_waiting:
                return 0
            raise ValueError("Another worker advanced this workflow step.")

    attempt = job / attempt_name
    run_bundle = workflow["run_bundle"]
    try:
        attempt.mkdir()
        brief = json.loads(workflow["brief"])
        if step == "review" and run_bundle is None:
            raise ValueError("A workflow review requires a saved run.")
        feedback = load_feedback(job / run_bundle) if step == "review" else None
        request = model_request(step, brief, feedback)
        write_json(attempt / "request.json", request)
        reply, audit = request_reply(attempt, request, get_reply, recover_model_errors)
        if reply is None and (not recover_model_errors or not audit["model_calls"]):
            finish_step(job, attempt_name, waiting, run_bundle)
            return 2

        answer = attempt / "response.json"
        if reply is not None:
            answer.write_bytes(reply.text.encode("utf-8"))

        recovery = None
        if step == "review":
            code = record_review(job / run_bundle, answer, reply.source) if reply is not None else 2
            state = "completed" if code == 0 else waiting
            if recover_model_errors and code == 2:
                recovery = "review_unavailable"
                state, code = "completed_without_review", 0
        else:
            settings = json.loads(workflow["settings"])
            brief_path = attempt / "brief.json"
            write_json(brief_path, brief)
            alternatives = settings["alternatives"]
            comparison = partial(
                compare, Path(settings["template"]), Path(settings["case"]), attempt / "execution", settings["timeout"],
                max_revisions=settings["max_revisions"],
                alternatives_path=Path(alternatives) if alternatives else None,
                ci_failure=settings.get("ci_failure"),
            )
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

        if recovery is not None:
            reason = audit["error"] if reply is None else f"The model {step} was rejected."
            if recovery == "needs_evidence":
                reason += " The revision budget does not allow the fixed comparison."
            decision = {"step": step, "action": recovery, "reason": reason, "model_calls": len(audit["model_calls"])}
            audit["recovery"] = decision
            write_json(attempt / "attempt.json", audit)
            if run_bundle is not None:
                bundle = job / run_bundle
                report_path = bundle / "report.json"
                report = load_object(report_path.read_text(encoding="utf-8"), "Report")
                report["model_recovery"] = decision
                write_json(report_path, report)
                write_report_files(bundle, report)
    except KeyboardInterrupt:
        finish_step(job, attempt_name, "interrupted", run_bundle)
        raise
    except (OSError, ValueError, sqlite3.Error):
        finish_step(job, attempt_name, "failed", run_bundle)
        raise

    finish_step(job, attempt_name, state, run_bundle)
    return code


def request_reply(
    attempt: Path, request: dict, get_reply: Callable[[dict], ModelReply], retry: bool,
) -> tuple[ModelReply | None, dict]:
    calls = []
    for index in range(2 if retry else 1):
        started = monotonic()
        try:
            reply = get_reply(request)
        except (OSError, ValueError) as error:
            reply = None
            call = {"status": "model_error", "error": str(error)}
            attempted = isinstance(error, ModelRequestError)
            retry_next = retry and index == 0 and attempted and error.retryable
            print(f"Model step failed. {error}", file=sys.stderr)
        else:
            call = {"source": reply.source, "model": reply.model}
            attempted = True
            retry_next = False
        call["reply_fetch_seconds"] = monotonic() - started
        if attempted:
            calls.append(call)
        audit = {"step": request["step"], **call}
        if retry:
            audit["model_calls"] = calls
        write_json(attempt / "attempt.json", audit)
        if not retry_next:
            break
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
