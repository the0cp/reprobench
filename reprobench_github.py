"""Turn a saved GitHub Actions failure and its log into investigation input."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re

from reprobench_proposals import load_object


ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
FAILURE = re.compile(r"\b(?:fail(?:ed|ure)?|error)\b", re.IGNORECASE)
SECRET_LINE = re.compile(
    r'''(?i)::add-mask::.*|\b(?:authorization|proxy-authorization|[\w.-]*(?:token|api[_-]?key|secret|password|passwd))["']?\s*[:=].*'''
)
SECRET_VALUE = re.compile(r"\b(?:gh[oprsu]_|github_pat_|sk-)[\w-]+|\b(?:AIza|AQ\.)[\w-]{20,}|(?<=://)[^\s/@]+:[^\s/@]+@")
HOME_PATH = r"(?:/(?:home|Users)/|/mnt/[a-z]/Users/|[a-z]:[\\/]Users[\\/])"
IDENTIFIER = re.compile(
    r"[\w.+-]+@[\w.-]+\.[a-z]{2,}|"
    rf'''(?<="){HOME_PATH}[^"]+(?=")|(?<='){HOME_PATH}[^']+(?=')|{HOME_PATH}[^\s"'<>]+''',
    re.IGNORECASE,
)


@dataclass(frozen=True)
class GitHubFailure:
    event_id: str
    details: dict
    event: bytes
    log: bytes


def read_github_failure(event_path: Path, log_path: Path, test: str, *, simulated: bool) -> GitHubFailure | None:
    event = event_path.read_bytes()
    payload = load_object(event.decode("utf-8-sig"), "GitHub Actions event")
    run = payload.get("workflow_run")
    if not isinstance(run, dict) or payload.get("action") not in ("requested", "in_progress", "completed"):
        raise ValueError("Expected a GitHub Actions workflow_run event.")
    if payload["action"] != "completed":
        return None
    if run.get("status") != "completed" or not isinstance(run.get("conclusion"), str):
        raise ValueError("Expected a completed workflow_run with a conclusion.")
    if run["conclusion"] != "failure":
        return None

    repository = payload.get("repository")
    if not isinstance(repository, dict):
        raise ValueError("The GitHub Actions event is missing its repository.")
    repo_id, run_id, run_attempt = repository.get("id"), run.get("id"), run.get("run_attempt")
    if any(type(value) is not int or value < 1 for value in (repo_id, run_id, run_attempt)):
        raise ValueError("Expected positive GitHub repository, workflow run, and run attempt IDs.")
    name, workflow, head_sha = repository.get("full_name"), run.get("name"), run.get("head_sha")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9-]+/[A-Za-z0-9_.-]+", name):
        raise ValueError("Expected a GitHub repository name in owner/repository form.")
    if not isinstance(workflow, str) or not workflow.strip() or not isinstance(head_sha, str) or not re.fullmatch(
        r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})", head_sha
    ):
        raise ValueError("Expected a workflow name and a full head commit SHA.")
    if not test.strip() or not test.isprintable():
        raise ValueError("Supply a nonempty, single-line test name.")

    log = log_path.read_bytes()
    lines = ANSI.sub("", log.decode("utf-8-sig", errors="replace")).splitlines()
    test_name = re.compile(rf"(?<![\w-]){re.escape(test)}(?![\w-])")
    for index, line in enumerate(lines):
        if test_name.search(line) and FAILURE.search(line):
            break
    else:
        raise ValueError(f"The CI log has no failure line for {test!r}.")

    excerpt = []
    for line in lines[max(0, index - 2):index + 13]:
        safe = SECRET_LINE.sub("[redacted credential]", line)
        safe = SECRET_VALUE.sub("[redacted credential]", safe)
        safe = IDENTIFIER.sub("[redacted identifier]", safe)
        excerpt.append(safe if len(safe) <= 500 else safe[:497] + "...")
    details = {
        "source": "Simulated GitHub Actions event" if simulated else "GitHub Actions event",
        "repository": name, "workflow": workflow, "run_id": run_id, "run_attempt": run_attempt,
        "head_sha": head_sha.lower(), "test": test, "log_sha256": sha256(log).hexdigest(),
        "log_excerpt": "\n".join(excerpt).strip(),
    }
    return GitHubFailure(f"github-actions:{repo_id}:{run_id}:{run_attempt}", details, event, log)
