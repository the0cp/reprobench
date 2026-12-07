"""Persist and advance one budgeted investigation per event."""

from collections.abc import Callable
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys
from time import monotonic
from uuid import uuid4

from reprobench_models import ModelReply
from reprobench_proposals import ProposalImport, load_object, make_feedback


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
        started = monotonic()
        try:
            reply = get_reply(request)
        except (OSError, ValueError) as error:
            write_json(attempt / "attempt.json", {
                "step": step, "status": "model_error", "error": str(error), "reply_fetch_seconds": monotonic() - started,
            })
            finish_step(job, attempt_name, waiting, run_bundle)
            print(f"Model step failed. {error}", file=sys.stderr)
            return 2

        write_json(attempt / "attempt.json", {
            "step": step, "source": reply.source, "model": reply.model, "reply_fetch_seconds": monotonic() - started,
        })
        answer = attempt / "response.json"
        answer.write_bytes(reply.text.encode("utf-8"))
        if step == "review":
            code = record_review(job / run_bundle, answer, reply.source)
            state = "completed" if code == 0 else waiting
        else:
            settings = json.loads(workflow["settings"])
            brief_path = attempt / "brief.json"
            write_json(brief_path, brief)
            alternatives = settings["alternatives"]
            code = compare(
                Path(settings["template"]), Path(settings["case"]), attempt / "execution", settings["timeout"],
                max_revisions=settings["max_revisions"], imported=ProposalImport(brief_path, answer, reply.source, None),
                alternatives_path=Path(alternatives) if alternatives else None,
                ci_failure=settings.get("ci_failure"),
            )
            runs = list((attempt / "execution").glob("run-*"))
            if runs:
                (bundle,) = runs
                run_bundle = bundle.relative_to(job).as_posix()
                state = "interrupted" if code == 130 else "awaiting_review"
                if state == "awaiting_review":
                    feedback = load_feedback(bundle)
                    write_json(job / "review-request.json", model_request("review", brief, feedback))
            else:
                state = "needs_evidence" if code == 1 else waiting
    except KeyboardInterrupt:
        finish_step(job, attempt_name, "interrupted", run_bundle)
        raise
    except (OSError, ValueError, sqlite3.Error):
        finish_step(job, attempt_name, "failed", run_bundle)
        raise

    finish_step(job, attempt_name, state, run_bundle)
    return code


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
