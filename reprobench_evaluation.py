"""Compare the observations and resource use of paired investigations offline."""

import json
from pathlib import Path
import sqlite3

from reprobench_proposals import load_object
from reprobench_workflow import load_workflow, model_usage


def evaluate_pairs(pairs: list[list[Path]]) -> dict:
    cases = []
    seen = set()
    for fixed_path, model_path in pairs:
        fixed = load_workflow(fixed_path)
        model = load_workflow(model_path)
        brief = json.loads(fixed["brief"])
        event = fixed["event_id"]
        if (event != model["event_id"] or brief != json.loads(model["brief"])
                or json.loads(fixed["settings"]).get("ci_failure") != json.loads(model["settings"]).get("ci_failure")):
            raise ValueError("Paired jobs must share the event, initial evidence, actions, and experiment budget.")
        if fixed_path.resolve() == model_path.resolve():
            raise ValueError("Supply two independent jobs.")
        if event in seen:
            raise ValueError("Use each event only once per evaluation.")
        seen.add(event)
        baseline = read_result(fixed_path, fixed, brief)
        proposed = read_result(model_path, model, brief)
        if baseline["source"] != "Fixed rule" or baseline["fallback"] or baseline["model_calls"]:
            raise ValueError("The first job must use the fixed rule directly.")
        if proposed["source"] == "Fixed rule" and not proposed["fallback"]:
            raise ValueError("The second job must use a model or record a model fallback.")
        cases.append({
            "event_id": event, "brief_id": brief["brief_id"], "budget": brief["budget"],
            "input_count": len(brief["inputs"]), "fixed": baseline, "model": proposed,
        })

    selected = [case for case in cases if not case["model"]["fallback"]
                and case["model"]["action"] != "request_evidence"]
    return {
        "case_count": len(cases),
        "model_comparisons": len(selected),
        "different_actions": sum(case["fixed"]["action"] != case["model"]["action"] for case in selected),
        "fallbacks": sum(case["model"]["fallback"] for case in cases),
        "evidence_requests": sum(case["model"]["action"] == "request_evidence"
                                 and not case["model"]["fallback"] for case in cases),
        "cases": cases,
    }


def read_result(job: Path, workflow: sqlite3.Row, brief: dict) -> dict:
    if workflow["state"] not in ("completed", "completed_without_review", "needs_evidence"):
        raise ValueError(f"Finish the investigation before evaluating it (state {workflow['state']}).")
    usage = model_usage(job, workflow) or {}
    result = {
        "state": workflow["state"], "model_calls": usage.get("calls"), "total_tokens": usage.get("total_tokens"),
        "models": [{"step": call["step"], "provider": call["provider"], "model": call["model"],
                    "ttft_seconds": call.get("ttft_seconds"), "timeout_phase": call.get("timeout_phase")}
                   for call in usage.get("requests", [])],
        "model_seconds": usage.get("reply_fetch_seconds"), "execution_seconds": None,
        "backoff_seconds": usage.get("backoff_seconds"), "skipped": usage.get("skipped", []),
        "outcome": None, "observations": [], "measured_inputs": 0,
    }
    if not workflow["run_bundle"]:
        audit = load_object((job / workflow["last_attempt"] / "attempt.json").read_text(encoding="utf-8"), "Attempt")
        action = "request_evidence" if audit.get("source") != "Fixed rule" and "recovery" not in audit else None
        return {**result, "source": audit.get("source"), "action": action, "fallback": "recovery" in audit}

    path = job / workflow["run_bundle"] / "report.json"
    report = load_object(path.read_text(encoding="utf-8"), "Report")
    plan = report.get("selection", {})
    observations = report.get("observations")
    if (not isinstance(plan, dict) or not plan.get("source") or plan.get("action_id") not in brief["available_actions"]
            or plan.get("brief_id", plan.get("proposal_brief_id")) != brief["brief_id"]
            or report.get("run_id") != path.parent.name or report.get("budget") != brief["budget"]
            or not isinstance(observations, list) or not observations
            or any(not isinstance(row, dict) or "matched" not in row for row in observations)
            or "elapsed_seconds" not in report or "outcome" not in report):
        raise ValueError("The report does not match its workflow and budget.")
    return {
        **result, "source": plan["source"], "action": plan["action_id"],
        "fallback": report.get("model_recovery", {}).get("action") == "fixed_rule",
        "execution_seconds": report["elapsed_seconds"], "outcome": report["outcome"],
        "observations": observations,
        "measured_inputs": sum(row["matched"] is not None for row in observations),
    }
