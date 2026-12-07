"""Prepare an experiment brief and review a hand-relayed proposal."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path


PROPOSAL_SOURCES = {
    "human-relayed": "Human-relayed model proposal",
    "codex-subagent": "Codex subagent proposal",
    "recorded": "Recorded proposal",
    "chat-completions": "Chat Completions API proposal",
}
ACTIONS = {
    "compare_revisions": {"changed_variable": "implementation_revision", "revisions": 2},
    "request_evidence": {"changed_variable": None, "revisions": 0},
}
PROPOSAL_FORMAT = {
    "brief_id": "Copy the brief ID.",
    "action": "Choose one of the available actions.",
    "evidence_ids": "List known input IDs. A comparison requires at least one input.",
    "changed_variable": "Use the value listed for your action.",
    "reason": "Explain the choice or identify the missing evidence.",
    "possible_outcomes": "For a comparison, give two outcomes and explain what each would support. For an evidence request, use an empty list.",
}
REVIEW_FORMAT = {
    "run_id": "Copy the run ID from the feedback.",
    "evidence_ids": "List the sample IDs with observations that support the conclusion.",
    "conclusion": "Explain what the observed comparison supports.",
    "evidence_needed": "Describe the remaining uncertainty and any evidence needed to address it.",
}


@dataclass(frozen=True)
class ProposalImport:
    brief: Path
    response: Path
    source: str
    edited_response: Path | None


@dataclass(frozen=True)
class ComparisonAlternative:
    registry: dict
    case: dict
    sources: dict[str, bytes]
    description: str


def brief_inputs(case: dict) -> list[dict]:
    return [{key: sample[key] for key in ("id", "origin", "hex")} for sample in case["samples"]]


def make_brief(registry: dict, case: dict, budget: dict, context: str,
               alternatives: dict[str, ComparisonAlternative] | None = None) -> dict:
    options = {
        **ACTIONS,
        "compare_revisions": {
            **ACTIONS["compare_revisions"],
            "changed_variable": registry.get("changed_variable", "implementation_revision"),
        },
    }
    if alternatives:
        options.update({
            name: {"changed_variable": alternative.registry.get("changed_variable", "implementation_revision"),
                   "revisions": ACTIONS["compare_revisions"]["revisions"], "description": alternative.description}
            for name, alternative in alternatives.items()
        })
    brief = {
        "schema_version": 1,
        "instructions": "Choose the next step from the initial evidence and available actions. Return one JSON object with exactly the fields in proposal_format.",
        "initial_context": context,
        "inputs": brief_inputs(case),
        "measurement_unit": registry["unit"],
        "available_actions": {
            name: action for name, action in options.items() if action["revisions"] <= budget["max_revisions"]
        },
        "budget": budget,
        "registration_digest": digest(registry),
        "proposal_format": PROPOSAL_FORMAT,
    }
    if alternatives:
        brief["alternative_registrations"] = {name: digest(alternative.registry)
                                               for name, alternative in alternatives.items()}
    return {"brief_id": digest(brief), **brief}


def make_feedback(report: dict) -> dict:
    return {
        "run_id": report["run_id"],
        "brief_id": report["selection"]["proposal_brief_id"],
        "proposal_source": report["selection"]["source"],
        "execution_source": report["execution_source"],
        "outcome": report["outcome"],
        "measurement_unit": report["registry"]["unit"],
        "observations": report["observations"],
        "revision_status": {name: execution["status"] for name, execution in report["executions"].items()},
        "elapsed_seconds": report["elapsed_seconds"],
        "instructions": "Use the initial brief and these observations to explain what the comparison supports and what evidence is still needed.",
        "review_format": REVIEW_FORMAT,
    }


def validate_review(report: dict, feedback_text: str, answer_text: str) -> dict:
    feedback = load_object(feedback_text, "Feedback")
    expected_feedback = make_feedback(report)
    if "run_id" not in feedback and "review_format" not in feedback:
        # Earlier runs exported the same observations before reviews could be recorded.
        del expected_feedback["run_id"], expected_feedback["review_format"]
    if feedback != expected_feedback:
        raise ValueError("The feedback must match the saved report.")

    review = load_object(answer_text, "Review")
    if review.keys() != REVIEW_FORMAT.keys():
        raise ValueError("The review must contain exactly the fields in review_format.")
    if review["run_id"] != report["run_id"]:
        raise ValueError("The review cites a different run.")
    measured_ids = {
        observation["sample_id"] for observation in feedback["observations"]
        if any(value is not None for value in observation["actual"].values())
    }
    evidence_ids = review["evidence_ids"]
    if not isinstance(evidence_ids, list) or not all(
        isinstance(item, str) and item in measured_ids for item in evidence_ids
    ):
        raise ValueError("The review must cite evidence IDs with measurements in the feedback.")
    if measured_ids and not evidence_ids:
        raise ValueError("The review must cite at least one measured input.")
    if len(evidence_ids) != len(set(evidence_ids)):
        raise ValueError("The review repeats an evidence ID.")
    if not all(isinstance(review[key], str) and review[key].strip() for key in ("conclusion", "evidence_needed")):
        raise ValueError("The review requires a conclusion and remaining evidence in text.")
    return review


def validate_brief(content: str, registry: dict, case: dict, budget: dict,
                   alternatives: dict[str, ComparisonAlternative] | None = None) -> dict:
    brief = load_object(content, "Brief")
    context = brief.get("initial_context")
    if not isinstance(context, str) or brief != make_brief(registry, case, budget, context, alternatives):
        raise ValueError("The brief must match the selected inputs, registered sources, and budget.")
    return brief


def review_proposal(files: ProposalImport, registry: dict, case: dict, budget: dict,
                    alternatives: dict[str, ComparisonAlternative] | None = None) -> dict:
    brief_text = files.brief.read_bytes().decode("utf-8")
    original = files.response.read_bytes().decode("utf-8")
    edited = files.edited_response.read_bytes().decode("utf-8") if files.edited_response else None
    audit = {
        "source": PROPOSAL_SOURCES[files.source],
        "brief": brief_text,
        "original_answer": original,
        "edited_answer": edited,
        "was_edited": edited is not None and edited != original,
    }
    try:
        brief = validate_brief(brief_text, registry, case, budget, alternatives)
        proposal = load_object(edited if edited is not None else original, "Proposal")
        validate_proposal(proposal, brief, alternatives)
    except ValueError as error:
        return {**audit, "status": "rejected", "reason": str(error)}

    status = "needs_evidence" if proposal["action"] == "request_evidence" else "approved"
    return {**audit, "status": status, "proposal": proposal}


def validate_proposal(proposal: dict, brief: dict, alternatives: dict[str, ComparisonAlternative] | None = None):
    if proposal.keys() != PROPOSAL_FORMAT.keys():
        raise ValueError("The proposal must contain exactly the fields listed in the brief.")
    if proposal["brief_id"] != brief["brief_id"]:
        raise ValueError("The proposal cites a different brief.")
    action = proposal["action"]
    if not isinstance(action, str) or (action not in ACTIONS and action not in (alternatives or {})):
        raise ValueError("The proposed action is unavailable.")
    selected = brief["available_actions"].get(action)
    if selected is None:
        raise ValueError("The proposed action exceeds the revision budget.")
    if proposal["changed_variable"] != selected["changed_variable"]:
        raise ValueError("The proposed variable does not match the registered action.")

    evidence_ids = proposal["evidence_ids"]
    known_ids = {sample["id"] for sample in brief["inputs"]}
    if not isinstance(evidence_ids, list) or not all(
        isinstance(item, str) and item in known_ids for item in evidence_ids
    ):
        raise ValueError("The proposal must cite evidence IDs from the brief.")
    if len(evidence_ids) != len(set(evidence_ids)):
        raise ValueError("The proposal repeats an evidence ID.")
    comparison = action != "request_evidence"
    if comparison and not evidence_ids:
        raise ValueError("A comparison requires at least one evidence ID.")
    reason = proposal["reason"]
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("The proposal must explain the action.")
    outcomes = proposal["possible_outcomes"]
    expected_count = 2 if comparison else 0
    if not isinstance(outcomes, list) or len(outcomes) != expected_count or not all(
        isinstance(outcome, str) and outcome.strip() for outcome in outcomes
    ):
        raise ValueError(f"This action requires {expected_count} possible outcomes.")


def load_object(content: str, label: str) -> dict:
    try:
        document = json.loads(content.removeprefix("\ufeff"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{label} must be valid JSON ({error.msg}).") from error
    if not isinstance(document, dict):
        raise ValueError(f"{label} must be a JSON object.")
    return document


def digest(document: dict) -> str:
    return sha256(json.dumps(document, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
