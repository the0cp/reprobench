"""Render a saved comparison as a local HTML report and a replay archive."""

from datetime import datetime
from decimal import Decimal
from html import escape
import json
from pathlib import Path
from shlex import join
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


REVISIONS = ("baseline", "candidate")
BUNDLE_FILES = ("report.json", "case.json", "registry.json", "baseline.c", "candidate.c")

STYLES = """
:root { color-scheme: light; font-family: system-ui, sans-serif; color: #192934;
        background: #f4f6f7; line-height: 1.5; }
* { box-sizing: border-box; }
body { margin: 0; }
main { max-width: 980px; width: calc(100% - 32px); margin: 40px auto 64px; }
header { padding: 0 0 20px; }
h1 { font-size: clamp(1.7rem, 4vw, 2.5rem); line-height: 1.15; letter-spacing: -.025em;
     max-width: 36ch; margin: 12px 0; overflow-wrap: anywhere; }
h2 { margin: 0 0 12px; font-size: 1.2rem; }
h3 { margin: 16px 0 6px; font-size: 1rem; }
p { margin: 0 0 12px; }
section { background: white; border: 1px solid #d7e0e4; padding: 20px 24px;
          margin-bottom: 16px; border-radius: 10px; }
.meta, small, caption { color: #4a606d; }
.label { display: inline-block; font-weight: 650; font-size: .875rem; padding: 3px 10px;
         border-radius: 5px; background: #e4ebef; color: #253b4a; }
.matched { background: #dbf0e7; color: #16553d; }
.different { background: #f8e5d0; color: #743b0a; }
.links { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 16px; }
a { color: #125580; text-underline-offset: .15em; }
.primary { display: inline-block; background: #165676; color: white; padding: 9px 14px;
           border-radius: 6px; font-weight: 650; text-decoration: none; }
.primary:hover { background: #12455f; }
a:focus-visible, summary:focus-visible { outline: 2px solid #176a9a; outline-offset: 3px; }
.table-wrap { overflow-x: auto; }
.table-wrap + p { margin-top: 12px; }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
caption { text-align: left; margin-bottom: 8px; }
th, td { padding: 10px; text-align: left; vertical-align: top; border-bottom: 1px solid #e2e9ec; }
thead { background: #eef3f5; }
tbody tr:last-child > * { border-bottom: 0; }
.number { text-align: right; white-space: nowrap; }
td small { display: block; }
dl { display: grid; grid-template-columns: max-content 1fr; gap: 6px 16px; }
dt { font-weight: 650; }
dd { margin: 0; overflow-wrap: anywhere; }
code, pre { font-family: ui-monospace, Consolas, monospace; }
pre { white-space: pre-wrap; overflow-wrap: anywhere; padding: 10px 12px; background: #eef3f5;
      border-radius: 5px; max-height: 24rem; overflow: auto; margin: 8px 0 12px; }
details { border-top: 1px solid #e2e9ec; padding: 10px 0; }
summary { cursor: pointer; font-weight: 650; }
@media (max-width: 600px) {
    main { margin-top: 22px; }
    section { padding: 14px; }
    .readings thead { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }
    .readings tbody tr { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
                        align-items: start; border-top: 1px solid #e2e9ec; padding: 6px 0; }
    .readings tbody tr > * { min-width: 0; padding: 4px 6px; border: 0; overflow-wrap: anywhere; }
    .readings .number { text-align: left; white-space: normal; }
    .readings .number::before { display: block; content: attr(data-label); color: #4a606d; font-size: .85rem; }
    .readings .assertion { grid-column: 1 / -1; }
    .readings .assertion::before { content: 'Assertion · '; color: #4a606d; }
}
"""


def write_json(path: Path, document: dict):
    # A killed worker must leave the previous complete checkpoint readable.
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_report_files(bundle: Path, report: dict):
    page = render_report(report)
    with TemporaryDirectory(prefix=".report-", dir=bundle) as directory:
        staging = Path(directory)
        with ZipFile(staging / "reproduction.zip", "w", compression=ZIP_DEFLATED) as archive:
            for name in BUNDLE_FILES:
                archive.write(bundle / name, arcname=name)
        (staging / "report.html").write_text(page, encoding="utf-8")
        (staging / "reproduction.zip").replace(bundle / "reproduction.zip")
        (staging / "report.html").replace(bundle / "report.html")


def render_report(report: dict) -> str:
    case = report["case"]
    plan = report["selection"]
    title = text(case.get("question") or "C revision comparison")
    outcome = report["outcome"]
    started_at = report["started_at_utc"]
    started_label = datetime.fromisoformat(started_at).strftime("%Y-%m-%d %H:%M:%S UTC")
    conclusion = {
        "matched": plan.get("if_matched", case.get("if_matched", "The experiment reproduced the expected readings.")),
        "different": plan.get("if_different", case.get("if_different", "Review the readings and recorded environment.")),
        "incomplete": "Check the execution details for the revisions with unavailable measurements.",
        "cancelled": "The comparison was interrupted. The report retains any completed measurements.",
    }[outcome]
    evidence = f"<h3>Recorded evidence</h3><pre>{text(case['evidence'])}</pre>" if case.get("evidence") else ""
    needed = f"<p><strong>Evidence still needed</strong> {text(case['evidence_needed'])}</p>" if case.get("evidence_needed") else ""
    recovery = report.get("model_recovery")
    worker = report.get("worker_recovery")
    usage = report.get("model_usage")
    review = report.get("model_review")
    reason = f"<dt>Rationale</dt><dd>{text(plan['reason'])}</dd>" if "reason" in plan else ""

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'">
  <title>{title} | Reprobench</title>
  <style>{STYLES}</style>
</head>
<body>
<main>
  <header>
    <span class="label {text(outcome)}">{text(outcome.capitalize())}</span>
    <h1>{title}</h1>
    <p class="meta">{text(report['execution_source'])} · {text(report['run_id'])} ·
      <time datetime="{text(started_at)}">{started_label}</time></p>
    <p class="links">
      <a class="primary" href="reproduction.zip" download>Download reproduction ZIP</a>
      <a href="report.json">Raw JSON report</a>
    </p>
  </header>
  {ci_section(report['ci_failure']) if 'ci_failure' in report else ''}
  <section aria-labelledby="results-heading">
    <h2 id="results-heading">Measured comparison</h2>
    <p>{text(conclusion)}</p>
    {observations_table(report)}
    {needed}
  </section>
  {execution_section(report)}
  {usage_section(usage) if usage and (usage['calls'] or usage.get('skipped')) else ''}
  {recovery_section(recovery) if recovery else ''}
  {worker_section(worker) if worker else ''}
  <section aria-labelledby="plan-heading">
    <h2 id="plan-heading">Evidence and plan</h2>
    <dl>
      <dt>Selected by</dt><dd>{text(plan['source'])}</dd>
      {reason}
      <dt>Held constant</dt><dd>{text(plan['held_constant'])}</dd>
      <dt>Changed</dt><dd>{text(plan['changed'])}</dd>
    </dl>
    {evidence}
  </section>
  {review_section(review) if review else ''}
  <section aria-labelledby="replay-heading">
    <h2 id="replay-heading">Repeat the comparison</h2>
    <p>With Reprobench installed, extract the ZIP and run this command from the extracted directory.</p>
    <pre>{text(join(report['rerun_from_bundle']))}</pre>
  </section>
</main>
</body>
</html>
"""


def usage_section(usage: dict) -> str:
    rows = []
    for call in usage["requests"]:
        seconds = call.get("reply_fetch_seconds")
        duration = f"{seconds:.3f} s" if seconds is not None else "Unknown"
        first = call.get("ttft_seconds")
        ttft = f"{first:.3f} s" if first is not None else "Unknown"
        if call.get("stream") is False:
            ttft = "N/A"
        result = text(call.get("error", call["status"]))
        if call.get("probe"):
            result = "Recovery probe · " + result
        if call.get("circuit_open_seconds"):
            result += f" Circuit opened for {text(call['circuit_open_seconds'])} s."
        rows.append(f"""<tr><td>{text(call['step'])}</td>
          <td>{text(call['provider'])} · {text(call['model'])}</td>
          <td>{result}</td><td>{ttft}</td><td>{duration}</td>
          <td class="number">{text(call.get('prompt_tokens', 'Unknown'))}</td>
          <td class="number">{text(call.get('completion_tokens', 'Unknown'))}</td>
          <td class="number">{text(call.get('total_tokens', 'Unknown'))}</td></tr>""")
    limit = f" of {usage['max_calls']}" if usage["max_calls"] is not None else ""
    tokens = usage["total_tokens"]
    token_label = f"{tokens} total tokens" if tokens is not None else "Total token usage unknown"
    for item in usage.get("skipped", []):
        rows.append(f"""<tr><td>{text(item['step'])}</td>
          <td>{text(item['provider'])} · {text(item['model'])}</td>
          <td colspan="6">Skipped locally. {text(item['reason'])}</td></tr>""")
    backoff = usage.get("backoff_seconds", 0)
    waiting = f" · {backoff:.3f} s retry backoff" if backoff else ""
    return f"""<section aria-labelledby="usage-heading">
      <h2 id="usage-heading">Model requests</h2>
      <p>{text(usage['calls'])}{text(limit)} calls · {text(token_label)}{waiting}</p>
      <div class="table-wrap"><table>
        <thead><tr><th>Step</th><th>Provider and model</th><th>Result</th><th>TTFT</th><th>Elapsed</th>
          <th class="number">Input</th><th class="number">Output</th><th class="number">Total</th></tr></thead>
        <tbody>{''.join(rows)}</tbody>
      </table></div>
    </section>"""


def worker_section(worker: dict) -> str:
    return f"""<section aria-labelledby="worker-heading">
      <h2 id="worker-heading">Worker recovery</h2>
      <p>{text(worker['reason'])}</p>
      <dl><dt>Interrupted step</dt><dd>{text(worker['step'])}</dd>
          <dt>Requests with unknown outcomes</dt><dd>{text(worker['unknown_calls'])}</dd></dl>
    </section>"""


def review_section(review: dict) -> str:
    return f"""<section aria-labelledby="review-heading">
      <h2 id="review-heading">Model review</h2>
      <p class="meta">{text(review['source'])} · Cited samples: {text(', '.join(review['evidence_ids']))}</p>
      <p>{text(review['conclusion'])}</p>
      <p><strong>Evidence still needed</strong> {text(review['evidence_needed'])}</p>
    </section>"""


def recovery_section(recovery: dict) -> str:
    label = {"fixed_rule": "Fixed-rule fallback", "review_unavailable": "Model review unavailable"}[recovery["action"]]
    return f"""<section aria-labelledby="recovery-heading">
      <h2 id="recovery-heading">{text(label)}</h2>
      <p>{text(recovery['reason'])}</p>
      <dl><dt>Model request attempts</dt><dd>{text(recovery['model_calls'])}</dd></dl>
    </section>"""


def ci_section(failure: dict) -> str:
    return f"""<section aria-labelledby="ci-heading">
      <h2 id="ci-heading">CI failure</h2>
      <p class="meta">{text(failure['source'])} · {text(failure['repository'])} · {text(failure['workflow'])}</p>
      <dl>
        <dt>Run</dt><dd>{text(failure['run_id'])} · attempt {text(failure['run_attempt'])}</dd>
        <dt>Head commit</dt><dd><code>{text(failure['head_sha'])}</code></dd>
        <dt>Test</dt><dd><code>{text(failure['test'])}</code></dd>
      </dl>
      <details><summary>Selected test log excerpt</summary><pre>{text(failure['log_excerpt'])}</pre></details>
    </section>"""


def observations_table(report: dict) -> str:
    registry = report["registry"]
    display = registry.get("display") or {"unit": registry["unit"], "decimal_places": 0}
    by_id = {observation["sample_id"]: observation for observation in report["observations"]}
    rows = []
    for sample in report["case"]["samples"]:
        observation = by_id[sample["id"]]
        cells = []
        for name in REVISIONS:
            actual = observation["actual"][name]
            expected = sample["expected"][name]
            note = ""
            if actual != expected:
                note = f"<small>Expected {measurement(expected, display['decimal_places'])}</small>"
            reading = measurement(actual, display["decimal_places"])
            cells.append(f'<td class="number" data-label="{name.capitalize()}">{reading}{note}</td>')
        assertion = {True: "Matched", False: "Different", None: "Unavailable"}[observation["matched"]]
        rows.append(f"""<tr><th scope="row"><code>0x{text(sample['hex'])}</code><br>
          <small>{text(sample['id'])}</small></th><td>{text(sample['origin'])}</td>
          {''.join(cells)}<td class="assertion">{assertion}</td></tr>""")

    return f"""<div class="table-wrap">
      <table class="readings">
        <caption>Values in {text(display['unit'])}</caption>
        <thead><tr><th scope="col">Input</th><th scope="col">Source</th>
          <th scope="col" class="number">Baseline</th><th scope="col" class="number">Candidate</th>
          <th scope="col">Assertion</th></tr></thead>
        <tbody>{''.join(rows)}</tbody>
      </table>
    </div>"""


def execution_section(report: dict) -> str:
    environment = report["environment"]
    compiler = environment["compiler"]
    budget = report["budget"]
    revisions = []
    for name in REVISIONS:
        revision = report["registry"]["revisions"][name]
        execution = report["executions"].get(name)
        reference = revision["source_ref"]
        source = text(reference)
        if reference.startswith(("https://", "http://")):
            source = f'<a href="{source}">Upstream source</a>'
        phases = ""
        status = "unconfirmed" if name == report.get("pending_revision") else "skipped"
        if execution:
            seconds = execution["build"]["elapsed_seconds"]
            phases = command_details("Build", execution["build"])
            if execution["run"] is not None:
                seconds += execution["run"]["elapsed_seconds"]
                phases += command_details("Execution", execution["run"])
            status = f"{execution['status'].replace('_', ' ')} · {seconds:.3f} s"
        revisions.append(f"""<details><summary>{name.capitalize()} · {text(status)}</summary>
          <dl><dt>Version</dt><dd><code>{text(revision['version'])}</code></dd>
            <dt>Source</dt><dd>{source}</dd>
            <dt>SHA-256</dt><dd><code>{text(revision['sha256'])}</code></dd></dl>
          {phases}</details>""")

    return f"""<section aria-labelledby="execution-heading">
      <h2 id="execution-heading">Execution and cost</h2>
      <p><strong>{report['elapsed_seconds']:.3f} s</strong> elapsed ·
        limit of {text(budget['max_revisions'])} revisions and
        {text(budget['timeout_seconds_per_revision'])} s per revision</p>
      <p class="meta">{text(environment['distribution'])} · Python {text(environment['python'])}</p>
      {''.join(revisions)}
      <details><summary>Toolchain and host</summary>
        <p>{text(environment['platform'])}</p>
        {command_details('Compiler version check', compiler)}
      </details>
    </section>"""


def command_details(phase: str, result: dict) -> str:
    status = text(result["status"].replace("_", " "))
    exit_status = f" · exit {text(result['returncode'])}" if result["returncode"] is not None else ""
    output = "".join(f"<h3>{stream}</h3><pre>{text(result[stream])}</pre>"
                     for stream in ("stdout", "stderr") if result[stream])
    return f"""<h3>{phase}</h3>
      <p class="meta">{status} · {result['elapsed_seconds']:.3f} s{exit_status}</p>
      <pre>{text(join(result['argv']))}</pre>{output}"""


def measurement(value: int | None, places: int) -> str:
    if value is None:
        return "Unavailable"
    if type(value) is not int:
        raise ValueError("Measurements must be integers or null.")
    return f"{Decimal(value).scaleb(-places):,.{places}f}"


def text(value: object) -> str:
    return escape(str(value))
