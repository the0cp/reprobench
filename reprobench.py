"""Run a controlled comparison between two registered C implementations."""

import argparse
from contextlib import redirect_stdout, suppress
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
from tempfile import mkdtemp
import time

from reprobench_proposals import (
    ACTIONS, PROPOSAL_SOURCES, ComparisonAlternative, ProposalImport, brief_inputs, load_object, make_brief,
    make_feedback, review_proposal, validate_brief, validate_review,
)
from reprobench_report import write_json, write_report_files
from reprobench_workers import command_guard


REVISIONS = ("baseline", "candidate")
INPUT_ORIGINS = ("Historical evidence", "Synthetic input", "Captured input")
COMPILE_FLAGS = ("-std=c11", "-O0", "-Wall", "-Wextra")
INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1


def load_registry(directory: Path):
    registry = json.loads((directory / "registry.json").read_text(encoding="utf-8"))
    if not isinstance(registry, dict) or not all(
        isinstance(registry.get(key), str) and registry[key] for key in ("id", "unit")
    ):
        raise ValueError("Registry requires an id and a measurement unit.")
    width = registry.get("input_bytes")
    if type(width) is not int or not 1 <= width <= 64:
        raise ValueError("Registry input_bytes must be an integer from 1 to 64.")
    variable = registry.get("changed_variable", "implementation_revision")
    if not isinstance(variable, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", variable):
        raise ValueError("Registry changed_variable must be a lowercase identifier.")
    display = registry.get("display")
    if display is not None:
        if not isinstance(display, dict) or not isinstance(display.get("unit"), str) or not display["unit"]:
            raise ValueError("Registry display requires a unit.")
        places = display.get("decimal_places")
        if type(places) is not int or not 0 <= places <= 18:
            raise ValueError("Registry display decimal_places must be an integer from 0 to 18.")
    revisions = registry.get("revisions")
    if not isinstance(revisions, dict) or set(revisions) != set(REVISIONS):
        raise ValueError("Registry requires baseline and candidate revisions.")

    sources = {}
    for name in REVISIONS:
        revision = revisions[name]
        if not isinstance(revision, dict) or not all(
            isinstance(revision.get(key), str) and revision[key]
            for key in ("version", "source_ref", "sha256")
        ):
            raise ValueError(f"The {name} revision requires version, source_ref, and sha256.")
        source = (directory / f"{name}.c").read_bytes()
        if sha256(source).hexdigest() != revision["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {name}.c. Register the reviewed source first.")
        sources[name] = source
    return registry, sources


def load_case(path: Path, registry):
    case = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(case, dict) or case.get("template") != registry["id"]:
        raise ValueError("The case template must match the selected registry id.")
    for key in ("question", "evidence", "if_matched", "if_different", "evidence_needed"):
        if key in case and not isinstance(case[key], str):
            raise ValueError(f"Case field {key} must be text.")
    samples = case.get("samples")
    if not isinstance(samples, list) or not 1 <= len(samples) <= 64:
        raise ValueError("A case requires 1 to 64 samples.")

    ids = set()
    width = registry["input_bytes"] * 2
    for sample in samples:
        if not isinstance(sample, dict):
            raise ValueError("Each sample must be a JSON object.")
        sample_id = sample.get("id")
        if not isinstance(sample_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", sample_id):
            raise ValueError("Each sample id must contain 1 to 64 letters, digits, hyphens, or underscores.")
        if sample_id in ids:
            raise ValueError(f"Duplicate sample id {sample_id}.")
        ids.add(sample_id)
        if sample.get("origin") not in INPUT_ORIGINS:
            raise ValueError(f"Invalid origin for {sample_id}. Use one of {', '.join(INPUT_ORIGINS)}.")
        value = sample.get("hex")
        if not isinstance(value, str) or len(value) != width or not re.fullmatch(r"[0-9a-fA-F]+", value):
            raise ValueError(f"Sample {sample_id} must contain exactly {width} hex digits.")
        expected = sample.get("expected")
        if not isinstance(expected, dict) or set(expected) != set(REVISIONS) or not all(
            type(value) is int and INT64_MIN <= value <= INT64_MAX for value in expected.values()
        ):
            raise ValueError(f"Sample {sample_id} requires signed 64-bit expectations for both revisions.")
    return case


def load_alternatives(path: Path | None, registry: dict, case: dict) -> dict[str, ComparisonAlternative]:
    if path is None:
        return {}
    catalog = load_object(path.read_text(encoding="utf-8"), "Comparison catalog")
    inputs = brief_inputs(case)
    alternatives = {}
    for action, entry in catalog.items():
        if action in ACTIONS or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", action):
            raise ValueError("Alternative actions require distinct lowercase identifiers.")
        if not isinstance(entry, dict) or not all(
            isinstance(entry.get(key), str) and entry[key].strip() for key in ("template", "case", "description")
        ):
            raise ValueError(f"Alternative {action} requires a template, case, and description.")
        registered, sources = load_registry(path.parent / entry["template"])
        alternative_case = load_case(path.parent / entry["case"], registered)
        if (registered["unit"] != registry["unit"] or brief_inputs(alternative_case) != inputs):
            raise ValueError(f"Alternative {action} must use the original input evidence and measurement unit.")
        alternatives[action] = ComparisonAlternative(registered, alternative_case, sources, entry["description"])
    return alternatives


def run_command(argv: list[str], directory: Path, timeout: float, guard):
    start = time.monotonic()
    env = {"PATH": os.defpath, "HOME": str(directory), "TMPDIR": str(directory), "LC_ALL": "C"}
    try:
        process = subprocess.Popen(
            argv, cwd=directory, env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
        )
    except OSError as error:
        return {
            "argv": argv, "status": "launch_failed", "returncode": None,
            "stdout": "", "stderr": str(error), "elapsed_seconds": time.monotonic() - start,
        }

    with process:
        guard.write(f"{process.pid}\n".encode())
        try:
            remaining = max(0, timeout - (time.monotonic() - start))
            stdout, stderr = process.communicate(timeout=remaining)
            status = "completed" if process.returncode == 0 else "failed"
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
            status = "timed_out" if isinstance(error, subprocess.TimeoutExpired) else "cancelled"
            # A compiler can leave its linker or frontend running if only the parent is killed.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
        guard.write(b"0\n")
    return {
        "argv": argv, "status": status, "returncode": process.returncode,
        "stdout": stdout.decode("utf-8", errors="replace"),
        "stderr": stderr.decode("utf-8", errors="replace"),
        "elapsed_seconds": time.monotonic() - start,
    }


def run_revision(compiler: str, name: str, inputs: list[str], directory: Path, timeout: int, guard):
    start = time.monotonic()
    build = run_command([compiler, *COMPILE_FLAGS, f"{name}.c", "-o", "probe"], directory, timeout, guard)
    result = {"status": build["status"], "build": build, "run": None, "measurements": None}
    if build["status"] != "completed":
        return result

    remaining = timeout - (time.monotonic() - start)
    if remaining <= 0:
        result["status"] = "timed_out"
        return result
    run = run_command(["./probe", *inputs], directory, remaining, guard)
    result.update(status=run["status"], run=run)
    if run["status"] != "completed":
        return result

    lines = run["stdout"].splitlines()
    if len(lines) == len(inputs) and all(re.fullmatch(r"-?[0-9]{1,19}", line) for line in lines):
        measurements = [int(line) for line in lines]
        if all(INT64_MIN <= value <= INT64_MAX for value in measurements):
            result["measurements"] = measurements
            return result
    result["status"] = "invalid_output"
    return result


def compare(
    template_dir: Path,
    case_path: Path,
    output_dir: Path,
    timeout: int,
    *,
    max_revisions: int = len(REVISIONS),
    imported: ProposalImport | None = None,
    alternatives_path: Path | None = None,
    fixed_brief: Path | None = None,
    ci_failure: dict | None = None,
):
    registry, sources = load_registry(template_dir)
    case = load_case(case_path, registry)
    budget = {"max_revisions": max_revisions, "timeout_seconds_per_revision": timeout}
    alternatives = load_alternatives(alternatives_path, registry, case)
    audit = review_proposal(imported, registry, case, budget, alternatives) if imported else None
    brief_text = fixed_brief.read_text(encoding="utf-8") if fixed_brief else None
    brief = validate_brief(brief_text, registry, case, budget, alternatives) if brief_text is not None else None
    if audit is None and max_revisions < len(REVISIONS):
        raise ValueError("A fixed-rule comparison requires a budget of two revisions.")

    output_dir.mkdir(parents=True, exist_ok=True)
    if audit is not None and audit["status"] != "approved":
        decision = Path(mkdtemp(prefix="proposal-", dir=output_dir))
        save_proposal_audit(decision, audit)
        if audit["status"] == "rejected":
            print(f"Proposal rejected. {audit['reason']} Audit saved to {decision}", file=sys.stderr)
            return 2
        print(f"Proposal requests more evidence. Audit saved to {decision}")
        return 1

    action = audit["proposal"]["action"] if audit is not None else "compare_revisions"
    alternative = alternatives.get(action)
    if alternative is not None:
        registry, case, sources = alternative.registry, alternative.case, alternative.sources
    bundle = Path(mkdtemp(prefix="run-", dir=output_dir))
    if brief_text is not None:
        (bundle / "selection-brief.json").write_text(brief_text, encoding="utf-8")
    if audit is not None:
        save_proposal_audit(bundle, audit)
        cited_ids = set(audit["proposal"]["evidence_ids"])
        samples = [sample for sample in case["samples"] if sample["id"] in cited_ids]
        if len(samples) < len(case["samples"]):
            case = {key: value for key, value in case.items() if key not in ("if_matched", "if_different")}
            case["samples"] = samples
    for name in REVISIONS:
        (bundle / f"{name}.c").write_bytes(sources[name])
    for name, document in (("case.json", case), ("registry.json", registry)):
        (bundle / name).write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")

    plan = {
        "source": "Fixed rule",
        "action_id": action,
        "action": alternative.description if alternative else "Compare the two registered C variants",
        "held_constant": "Input bytes, compiler, flags, and host environment",
        "changed": registry.get("changed_variable", "implementation_revision").replace("_", " ").capitalize(),
        "if_matched": case.get("if_matched", "The experiment reproduced the expected readings."),
        "if_different": case.get("if_different", "Review the actual readings and recorded environment."),
    }
    if brief is not None:
        plan["brief_id"] = brief["brief_id"]
    if audit is not None:
        plan.update(
            source=audit["source"],
            reason=audit["proposal"]["reason"],
            proposal_brief_id=audit["proposal"]["brief_id"],
            proposal_was_edited=audit["was_edited"],
            evidence_ids=[sample["id"] for sample in case["samples"]],
        )
    print(f"{plan['source']} selected {action} using identical input bytes.", flush=True)
    inputs = [sample["hex"] for sample in case["samples"]]
    compiler = shutil.which("cc", path=os.defpath) or "cc"
    started_at = datetime.now(timezone.utc).isoformat()
    distribution = "Linux"
    with suppress(OSError):
        distribution = platform.freedesktop_os_release().get("PRETTY_NAME", distribution)
    report = {
        "schema_version": 1,
        "run_id": bundle.name,
        "started_at_utc": started_at,
        "case": case,
        "registry": registry,
        "selection": plan,
        "environment": {
            "distribution": distribution, "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "budget": budget,
        "executions": {},
        "rerun_from_bundle": [
            "python3", "-m", "reprobench", "compare", "--template", ".", "--case", "case.json",
            "--output", "../reruns", "--timeout", str(timeout),
        ],
    }
    if ci_failure is not None:
        report["ci_failure"] = ci_failure
    report_path = bundle / "report.json"
    executions = report["executions"]
    start = time.monotonic()
    with command_guard() as (root, guard):
        compiler_info = run_command([compiler, "--version"], root, timeout, guard)
        report["environment"]["compiler"] = compiler_info
        if compiler_info["status"] == "completed":
            for name in REVISIONS:
                # An interrupted revision may already have run. Save the previous
                # measurements before crossing each execution boundary.
                report["pending_revision"] = name
                save_measurements(report_path, report, start)
                directory = root / name
                directory.mkdir()
                (directory / f"{name}.c").write_bytes(sources[name])
                executions[name] = run_revision(compiler, name, inputs, directory, timeout, guard)
                if executions[name]["status"] == "cancelled":
                    break
    report.pop("pending_revision", None)
    save_measurements(report_path, report, start)
    observations = report["observations"]
    elapsed = report["elapsed_seconds"]
    outcome = report["outcome"]
    if audit is not None:
        write_json(bundle / "feedback.json", make_feedback(report))

    print(f"Measured values in {registry['unit']} (baseline -> candidate)")
    for sample, observation in zip(case["samples"], observations):
        actual = observation["actual"]
        baseline = actual["baseline"] if actual["baseline"] is not None else "unavailable"
        candidate = actual["candidate"] if actual["candidate"] is not None else "unavailable"
        print(f"  {sample['id']} ({sample['origin']}, 0x{sample['hex']})  {baseline} -> {candidate}")
    if compiler_info["status"] != "completed":
        print(f"Compiler check {compiler_info['status']}. See the report for diagnostics.")
    for name, execution in executions.items():
        seconds = sum(execution[phase]["elapsed_seconds"] for phase in ("build", "run") if execution[phase])
        print(f"  {name} {execution['status']} in {seconds:.3f} seconds (build and execution).")
    print(f"Comparison {outcome} in {elapsed:.3f} seconds.")
    print(f"Report saved to {report_path}")
    write_report_files(bundle, report)
    print(f"Open {bundle / 'report.html'} to inspect the comparison and download the reproduction ZIP.")
    return {"matched": 0, "different": 1, "incomplete": 1, "cancelled": 130}[outcome]


def save_measurements(path: Path, report: dict, start: float):
    executions = report["executions"]
    case = report["case"]
    compiler_info = report["environment"]["compiler"]
    observations = []
    for index, sample in enumerate(case["samples"]):
        actual = dict.fromkeys(REVISIONS)
        for name, execution in executions.items():
            if execution["measurements"] is not None:
                actual[name] = execution["measurements"][index]
        matched = None if None in actual.values() else actual == sample["expected"]
        observations.append({"sample_id": sample["id"], "actual": actual, "matched": matched})

    outcome = "matched" if all(item["matched"] for item in observations) else "different"
    if any(item["matched"] is None for item in observations):
        outcome = "incomplete"
    if compiler_info["status"] == "cancelled" or any(
        execution["status"] == "cancelled" for execution in executions.values()
    ):
        outcome = "cancelled"
    report.update(
        observations=observations, outcome=outcome, elapsed_seconds=time.monotonic() - start,
        execution_source="Measured during this run" if any(
            execution["measurements"] is not None for execution in executions.values()
        ) else "Measurement unavailable",
    )
    write_json(path, report)


def save_proposal_audit(directory: Path, audit: dict):
    record = {"id": directory.name, "reviewed_at_utc": datetime.now(timezone.utc).isoformat(), **audit}
    write_json(directory / "proposal-audit.json", record)


def record_run_review(bundle: Path, response: Path, source: str, *, attempt_id: str | None = None) -> int:
    report = load_object((bundle / "report.json").read_text(encoding="utf-8"), "Report")
    selection = report.get("selection")
    if (report.get("schema_version") != 1 or not isinstance(report.get("run_id"), str)
            or not isinstance(selection, dict) or "proposal_brief_id" not in selection):
        raise ValueError("A saved proposal run is required to record a review.")

    feedback = (bundle / "feedback.json").read_bytes().decode("utf-8")
    original = response.read_bytes().decode("utf-8")
    record = {
        "run_id": report["run_id"],
        "reviewed_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "feedback": feedback,
        "original_answer": original,
    }
    try:
        review = validate_review(report, feedback, original)
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        record.update(status="rejected", reason=str(error))
    else:
        record.update(status="recorded", review=review)

    reviews = bundle / "reviews"
    reviews.mkdir(exist_ok=True)
    directory = reviews / f"review-{attempt_id}" if attempt_id else Path(mkdtemp(prefix="review-", dir=reviews))
    directory.mkdir(exist_ok=True)
    destination = directory / "review.json"
    write_json(destination, record)
    if record["status"] == "rejected":
        print(f"Review rejected. {record['reason']} Audit saved to {destination}", file=sys.stderr)
        return 2
    print(f"Review recorded at {destination}")
    return 0


def read_bundle(bundle: Path) -> dict:
    report = json.loads((bundle / "report.json").read_text(encoding="utf-8"))
    if not isinstance(report, dict) or report.get("schema_version") != 1:
        raise ValueError("Expected a Reprobench report with schema version 1.")
    registry, _ = load_registry(bundle)
    case = load_case(bundle / "case.json", registry)
    if report.get("case") != case or report.get("registry") != registry:
        raise ValueError("The saved case and registry must match the report to regenerate its archive.")
    return report


def render_bundle(bundle: Path):
    report = read_bundle(bundle)
    try:
        write_report_files(bundle, report)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"Invalid comparison data in report.json ({error}).") from error
    print(f"Report page saved to {bundle / 'report.html'}")
    print(f"Reproduction ZIP saved to {bundle / 'reproduction.zip'}")


def prepare_brief(args: argparse.Namespace, *, context: str | None = None) -> dict:
    registry, _ = load_registry(args.template)
    case = load_case(args.case, registry)
    alternatives = load_alternatives(args.alternatives, registry, case)
    if context is None:
        context = args.context.read_text(encoding="utf-8-sig") if args.context else ""
    budget = {"max_revisions": args.max_revisions, "timeout_seconds_per_revision": args.timeout}
    return make_brief(registry, case, budget, context, alternatives)


def workflow_command(args: argparse.Namespace) -> int:
    from reprobench_models import relay_reply
    from reprobench_workflow import advance_workflow, recover_workflow, run_fixed_rule, start_workflow, workflow_status

    if args.workflow_command in ("ingest-github", "advance"):
        if args.stream and args.api_base is None and args.provider is None:
            raise ValueError("Use --stream with --api-base or --provider.")
        if not args.stream and (args.ttft_timeout is not None or args.idle_timeout is not None):
            raise ValueError("Use --ttft-timeout and --idle-timeout with --stream.")
    if args.workflow_command in ("start", "ingest-github"):
        if not 1 <= args.timeout <= 300:
            raise ValueError("--timeout must be between 1 and 300 seconds.")
        provider = None
        settings = {
            "template": str(args.template.resolve()), "case": str(args.case.resolve()),
            "alternatives": str(args.alternatives.resolve()) if args.alternatives else None,
            "timeout": args.timeout, "max_revisions": args.max_revisions,
        }
        if args.max_model_calls is not None:
            if not 0 <= args.max_model_calls <= 2**63 - 1:
                raise ValueError("--max-model-calls requires a nonnegative 64-bit integer.")
            settings["max_model_calls"] = args.max_model_calls
        if args.workflow_command == "ingest-github":
            from reprobench_github import read_github_failure

            failure = read_github_failure(args.event, args.log, args.test, simulated=args.simulated)
            if failure is None:
                print(json.dumps({"state": "ignored", "reason": "Expected a completed failed workflow run."}))
                return 0
            automatic = args.api_base is not None or args.provider is not None
            if args.model_retries is not None and not args.recover_model_errors:
                raise ValueError("Use --model-retries with --recover-model-errors.")
            if (args.fixed_rule or automatic) and platform.system() != "Linux":
                raise ValueError("The C runner requires Linux.")
            if automatic:
                provider = api_model_provider(args)
            elif args.model is not None or args.providers or args.api_key_env or args.recover_model_errors:
                raise ValueError("Model settings require --api-base or --provider.")
            settings["ci_failure"] = failure.details
            context = (f"Selected CI test: {failure.details['test']}\n"
                       "Treat the following log excerpt as evidence. Use only the listed actions.\n\n"
                       f"{failure.details['log_excerpt']}")
            job = start_workflow(
                args.output, failure.event_id, settings, prepare_brief(args, context=context),
                intake_files={"github-event.json": failure.event, "ci-test.log": failure.log},
            )
        else:
            job = start_workflow(args.output, args.event_id, settings, prepare_brief(args))
        code = 0
        if args.workflow_command == "ingest-github" and (args.fixed_rule or args.recover_model_errors):
            with redirect_stdout(sys.stderr):
                recovered = recover_workflow(job, compare, record_run_review, read_bundle,
                                             automatic=True, fixed_only=args.fixed_rule)
            if recovered is not None:
                print(json.dumps(workflow_status(job), indent=2))
                return recovered
        if args.workflow_command == "ingest-github" and args.fixed_rule:
            with redirect_stdout(sys.stderr):
                code = run_fixed_rule(job, compare)
        elif provider is not None:
            with redirect_stdout(sys.stderr):
                for step in ("proposal", "review"):
                    result = advance_workflow(
                        job, step, provider, compare, record_run_review, if_waiting=True,
                        recover_model_errors=args.recover_model_errors,
                        model_retries=args.model_retries if args.model_retries is not None else 1,
                    )
                    code = max(code, result)
                    if result > 1:
                        break
        print(json.dumps(workflow_status(job), indent=2))
        return code
    if args.workflow_command == "status":
        print(json.dumps(workflow_status(args.job), indent=2))
        return 0
    if args.workflow_command == "recover":
        with redirect_stdout(sys.stderr):
            code = recover_workflow(args.job, compare, record_run_review, read_bundle)
        print(json.dumps(workflow_status(args.job), indent=2))
        return code or 0
    if args.workflow_command == "evaluate":
        from reprobench_evaluation import evaluate_pairs

        print(json.dumps(evaluate_pairs(args.pair), indent=2))
        return 0
    if args.workflow_command == "metrics":
        from reprobench_metrics import collect_metrics

        metrics = collect_metrics(args.jobs, args.pair)
        if args.format == "html":
            from reprobench_metrics import render_metrics

            print(render_metrics(metrics))
        else:
            print(json.dumps(metrics, indent=2, allow_nan=False))
        return 0

    if args.step == "proposal" and platform.system() != "Linux":
        raise ValueError("The C runner requires Linux.")
    if args.response:
        if not args.source or args.model or args.providers or args.api_key_env:
            raise ValueError("Use --source with --response to record how the reply was obtained.")
        provider = partial(relay_reply, path=args.response, source=args.source)
    else:
        if args.source:
            raise ValueError("Use --source with --response to record how the reply was obtained.")
        provider = api_model_provider(args)

    code = advance_workflow(args.job, args.step, provider, compare, record_run_review)
    print(json.dumps(workflow_status(args.job), indent=2))
    return code


def api_model_provider(args: argparse.Namespace):
    from reprobench_models import ChatProvider, StreamTimeouts, load_provider

    stream = None
    if args.stream:
        stream = StreamTimeouts(args.ttft_timeout if args.ttft_timeout is not None else StreamTimeouts.ttft,
                                args.idle_timeout if args.idle_timeout is not None else StreamTimeouts.idle)
    if args.provider is not None:
        if args.model is not None or args.api_key_env is not None:
            raise ValueError("Set model and api_key_env in the selected provider profile.")
        path = args.providers or Path.home() / ".config/reprobench/providers.toml"
        return load_provider(path, args.provider, args.model_timeout, stream)
    if args.providers:
        raise ValueError("Use --providers with --provider.")
    if not args.model:
        raise ValueError("Use --model with --api-base.")
    key_env = "REPROBENCH_MODEL_API_KEY" if args.api_key_env is None else args.api_key_env
    return ChatProvider("custom", args.api_base, args.model, key_env, args.model_timeout, stream)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("compare", help="Compile and compare two registered revisions.")
    prepare = commands.add_parser("brief", help="Export initial evidence for a model proposal.")
    workflow = commands.add_parser("workflow", help="Run a resumable failure investigation.")
    workflow_commands = workflow.add_subparsers(dest="workflow_command", required=True)
    start = workflow_commands.add_parser("start", help="Create or find an investigation for an event.")
    ingest = workflow_commands.add_parser("ingest-github", help="Open an investigation from a failed GitHub Actions run.")
    for command in (run, prepare, start, ingest):
        command.add_argument("--template", required=True, type=Path, help="Operator-trusted registry directory.")
        command.add_argument("--case", required=True, type=Path, help="JSON file with inputs and assertions.")
        command.add_argument("--output", required=True, type=Path, help="Directory for generated files.")
        command.add_argument("--timeout", type=int, default=10, help="Seconds per revision, including compilation (default 10).")
        command.add_argument("--max-revisions", type=int, choices=range(3), default=2, help="Revision budget (default 2).")
        command.add_argument("--alternatives", type=Path, help="Operator-trusted catalog of alternative comparisons.")
    for command in (prepare, start):
        command.add_argument("--context", type=Path, help="Reviewed UTF-8 excerpt containing initial evidence.")
    for command in (start, ingest):
        command.add_argument("--max-model-calls", type=int, help="API request limit per new job, including retries (default 4).")
    start.add_argument("--event-id", required=True, help="Stable ID from the source event or investigation.")
    ingest.add_argument("--event", required=True, type=Path, help="Saved workflow_run event payload.")
    ingest.add_argument("--log", required=True, type=Path, help="Plain-text test log from the selected GitHub Actions run.")
    ingest.add_argument("--test", required=True, help="Test name to select from the failure log.")
    ingest.add_argument("--simulated", action="store_true", help="Label the event as a local simulation in reports.")
    selection = ingest.add_mutually_exclusive_group()
    selection.add_argument("--fixed-rule", action="store_true", help="Run the registered comparison without a model.")
    selection.add_argument("--api-base", help="Automatically process pending model steps at this Chat Completions API base URL.")
    ingest.add_argument("--recover-model-errors", action="store_true",
                        help="Retry temporary failures and complete with available evidence if needed.")
    ingest.add_argument("--model-retries", type=int, choices=range(5),
                        help="Retries per step with --recover-model-errors, within the job call budget (default 1).")
    status = workflow_commands.add_parser("status", help="Show the saved investigation state.")
    status.add_argument("--job", required=True, type=Path, help="Workflow job directory.")
    recover = workflow_commands.add_parser("recover", help="Resume a lost local worker from its last checkpoint.")
    recover.add_argument("--job", required=True, type=Path, help="Workflow job directory.")
    evaluate = workflow_commands.add_parser("evaluate", help="Compare saved fixed-rule and model jobs offline.")
    evaluate.add_argument("--pair", type=Path, nargs=2, action="append", required=True, metavar=("FIXED", "MODEL"),
                          help="Two jobs for the same event and brief. Repeat for multiple cases.")
    metrics = workflow_commands.add_parser("metrics", help="Summarize saved jobs, provider latency and recovery.")
    metrics.add_argument("--jobs", type=Path, nargs="+", default=[], metavar="DIR",
                         help="One or more job directories or output directories containing job-* folders.")
    metrics.add_argument("--pair", type=Path, nargs=2, action="append", default=[], metavar=("FIXED", "MODEL"),
                         help="Include the model job and compare it with its fixed baseline. Repeat for more pairs.")
    metrics.add_argument("--format", choices=("json", "html"), default="json", help="Print JSON or standalone HTML.")
    advance = workflow_commands.add_parser("advance", help="Process a proposal or review response.")
    advance.add_argument("--job", required=True, type=Path, help="Workflow job directory.")
    advance.add_argument("--step", required=True, choices=("proposal", "review"), help="Expected model step.")
    transport = advance.add_mutually_exclusive_group(required=True)
    transport.add_argument("--response", type=Path, help="Model reply relayed as a local file.")
    transport.add_argument("--api-base", help="Chat Completions API base URL.")
    advance.add_argument("--source", choices=("human-relayed", "codex-subagent", "recorded"), help="Source of a relayed reply.")
    for command, group in ((ingest, selection), (advance, transport)):
        group.add_argument("--provider", help="Use a named Chat Completions provider profile.")
        command.add_argument("--providers", type=Path, help="Trusted TOML file (default ~/.config/reprobench/providers.toml).")
        command.add_argument("--model", help="API model name.")
        command.add_argument("--api-key-env", help="API credential variable (default REPROBENCH_MODEL_API_KEY).")
        command.add_argument("--model-timeout", type=int, default=30, help="Total seconds per API attempt (default 30).")
        command.add_argument("--stream", action="store_true", help="Request Chat Completions server-sent events.")
        command.add_argument("--ttft-timeout", type=int, help="Seconds to first nonblank stream content (default 10).")
        command.add_argument("--idle-timeout", type=int, help="Seconds between nonblank stream updates (default 5).")
    run.add_argument("--brief", type=Path, help="The initial brief for the model or fixed-rule comparison.")
    run.add_argument("--proposal", type=Path, help="The original JSON response.")
    run.add_argument("--edited-proposal", type=Path, help="A human-edited JSON response to review in its place.")
    run.add_argument("--proposal-source", choices=PROPOSAL_SOURCES, help="How the response was obtained.")
    render = commands.add_parser("render", help="Generate an HTML report and ZIP from a saved run.")
    render.add_argument("--bundle", required=True, type=Path, help="Saved run directory containing report.json.")
    review = commands.add_parser("record-review", help="Record a model's review of a saved proposal run.")
    review.add_argument("--bundle", required=True, type=Path, help="Saved proposal run with feedback.json.")
    review.add_argument("--response", required=True, type=Path, help="The original JSON review response.")
    review.add_argument("--source", choices=PROPOSAL_SOURCES, required=True, help="How the review was obtained.")
    args = parser.parse_args()
    try:
        if args.command == "workflow":
            return workflow_command(args)
        if args.command == "render":
            render_bundle(args.bundle)
            return 0
        if args.command == "record-review":
            return record_run_review(args.bundle, args.response, args.source)
        if not 1 <= args.timeout <= 300:
            parser.error("--timeout must be between 1 and 300 seconds.")
        if args.command == "brief":
            brief = prepare_brief(args)
            args.output.mkdir(parents=True, exist_ok=True)
            destination = args.output / f"brief-{brief['brief_id'][:16]}.json"
            destination.write_text(json.dumps(brief, indent=2) + "\n", encoding="utf-8")
            print(f"Brief saved to {destination}")
            return 0
        if platform.system() != "Linux":
            parser.error("The C runner requires Linux.")
        imported = None
        if any((args.proposal, args.proposal_source, args.edited_proposal)):
            if not all((args.brief, args.proposal, args.proposal_source)):
                parser.error("--brief, --proposal, and --proposal-source are required together.")
            imported = ProposalImport(args.brief, args.proposal, args.proposal_source, args.edited_proposal)
        return compare(args.template, args.case, args.output, args.timeout, max_revisions=args.max_revisions,
                       imported=imported, alternatives_path=args.alternatives,
                       fixed_brief=args.brief if imported is None else None)
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(2, f"reprobench: {error}\n")
    except KeyboardInterrupt:
        print("reprobench: Interrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
