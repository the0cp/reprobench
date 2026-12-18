"""Summarize local workflow ledgers without sending requests or rerunning experiments."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from math import ceil, isfinite
from pathlib import Path

from reprobench_evaluation import evaluate_pairs
from reprobench_proposals import load_object
from reprobench_report import STYLES, text
from reprobench_workflow import job_name, workflow_status


def collect_metrics(roots: list[Path], pairs: list[list[Path]]) -> dict:
    if not roots and not pairs:
        raise ValueError("Supply --jobs or --pair to select investigations.")
    jobs = {model.resolve() for _, model in pairs}
    for root in roots:
        if not root.is_dir():
            raise ValueError(f"Job directory missing from {root}.")
        if (root / "workflow.sqlite3").is_file():
            jobs.add(root.resolve())
        else:
            jobs.update(path.resolve() for path in root.glob("job-*") if path.is_dir())

    states = Counter()
    outcomes = Counter()
    workers = Counter()
    recoveries = Counter()
    degraded = Counter()
    blocks = Counter()
    settled = unmetered = 0
    calls = []
    skipped = []
    attention = []
    # Independent, read-only ledgers can have high per-file latency on WSL.
    with ThreadPoolExecutor(max_workers=4) as readers:
        snapshots = list(readers.map(read_job, sorted(jobs)))
    for status, outcome, recovery in snapshots:
        state = status["state"]
        states[state] += 1
        if outcome:
            outcomes[outcome] += 1
        worker = status.get("worker", {}).get("status")
        if worker:
            workers[worker] += 1
        if worker in ("lost", "untracked") or state in ("failed", "interrupted"):
            attention.append({"job": job_name(status["event_id"]), "state": state, "worker": worker})
        if "worker_recovery" in status:
            recoveries[status["worker_recovery"]["action"]] += 1

        usage = status["model_usage"]
        if usage is None:
            unmetered += 1
        else:
            calls.extend(usage["requests"])
            skipped.extend(usage["skipped"])
            blocks.update({item["status"] for item in usage["skipped"]})

        if state in ("completed", "completed_without_review", "needs_evidence"):
            if recovery or (usage and (usage["calls"] or usage["skipped"])):
                settled += 1
            if recovery:
                degraded[recovery["action"]] += 1

    providers = defaultdict(lambda: {"calls": [], "skipped": []})
    steps = defaultdict(lambda: {"calls": [], "skipped": []})
    for kind, group in (("calls", calls), ("skipped", skipped)):
        for item in group:
            providers[item["provider"], item["model"]][kind].append(item)
            steps[item["step"]][kind].append(item)
    result = {
        "jobs": {
            "count": len(jobs), "states": dict(states), "outcomes": dict(outcomes),
            "unmetered": unmetered, "running_workers": dict(workers), "attention": attention,
            "recovered": recoveries.total(), "worker_recoveries": dict(recoveries),
            "blocked": dict(blocks), "settled_model_jobs": settled,
            "degraded": degraded.total(), "degradations": dict(degraded),
            "degradation_rate": degraded.total() / settled if settled else None,
        },
        "requests": request_metrics(calls, skipped),
        "providers": [{"provider": provider, "model": model, **request_metrics(**items)}
                      for (provider, model), items in sorted(providers.items())],
        "steps": {step: request_metrics(**items) for step, items in sorted(steps.items())},
    }
    if pairs:
        evaluation = evaluate_pairs(pairs)
        cases = evaluation.pop("cases")
        result["comparison"] = {**evaluation, "cases": [decision_summary(case) for case in cases]}
    return result


def read_job(job: Path) -> tuple[dict, str | None, dict | None]:
    status = workflow_status(job)
    # A report repeats the ledger for replay. Only read its final decision
    # and outcome here so a request is never counted twice.
    if status["run_bundle"]:
        bundle = job / status["run_bundle"]
        report = load_object((bundle / "report.json").read_text(encoding="utf-8"), "Report")
        if report.get("run_id") != bundle.name or report.get("outcome") not in (
            "matched", "different", "incomplete", "cancelled"
        ):
            raise ValueError(f"Saved report does not match the run in {job}.")
        return status, report["outcome"], report.get("model_recovery")
    if status["state"] == "needs_evidence" and status["last_attempt"]:
        path = job / status["last_attempt"] / "attempt.json"
        audit = load_object(path.read_text(encoding="utf-8"), "Attempt")
        return status, None, audit.get("recovery")
    return status, None, None


def request_metrics(calls: list[dict], skipped: list[dict]) -> dict:
    blocked = Counter(item["status"] for item in skipped)
    statuses = Counter(call["status"] for call in calls)
    finished = [call for call in calls if call["status"] in ("received", "model_error")]
    timeouts = Counter()
    for call in finished:
        if call.get("timeout_phase"):
            timeouts[call["timeout_phase"]] += 1
        elif call.get("error") == "The model request timed out.":
            # Earlier ledgers did not distinguish idle, first content or total time.
            timeouts["unspecified"] += 1
    tokens = [call["total_tokens"] for call in calls if call.get("total_tokens") is not None]
    return {
        "calls": len(calls), "finished": len(finished), "received": statuses["received"],
        "errors": statuses["model_error"], "unknown": statuses["unknown"], "reserved": statuses["reserved"],
        "error_rate": statuses["model_error"] / len(finished) if finished else None,
        "retries": sum(call["retry"] for call in calls),
        "backoff_seconds": sum(item.get("backoff_seconds", 0) for item in calls + skipped),
        "timeouts": timeouts.total(), "timeout_phases": dict(timeouts),
        "timeout_rate": timeouts.total() / len(finished) if finished else None,
        "rate_limited": sum(call.get("http_status") == 429 or call.get("error") == "Model endpoint returned HTTP 429."
                            for call in finished),
        "circuit_opens": sum("circuit_open_seconds" in call for call in calls),
        "probes": sum(bool(call.get("probe")) for call in calls),
        "skipped": blocked.total(), "skip_reasons": dict(blocked),
        "elapsed_seconds": percentiles(finished, "reply_fetch_seconds"),
        "ttft_seconds": percentiles(finished, "ttft_seconds"),
        "total_tokens": sum(tokens) if len(tokens) == len(calls) else None,
        "calls_with_tokens": len(tokens), "reported_tokens": sum(tokens),
    }


def percentiles(calls: list[dict], field: str) -> dict:
    values = [call[field] for call in calls if call.get(field) is not None]
    if any(type(v) not in (float, int) or not isfinite(v) or v < 0 for v in values):
        raise ValueError(f"Invalid {field} in the model ledger.")
    values.sort()
    # Nearest rank returns an observed duration even with one or two samples.
    return {"samples": len(values), **{
        f"p{p}": values[ceil(p * len(values) / 100) - 1] if values else None for p in (50, 95, 99)
    }}


def decision_summary(case: dict) -> dict:
    fixed = case["fixed"]
    model = case["model"]
    if model["fallback"]:
        decision = "fallback"
    elif model["action"] == "request_evidence":
        decision = "request_evidence"
    elif model["action"] != fixed["action"]:
        decision = "different_action"
    else:
        decision = "same_action"
    baseline = {row["sample_id"]: row["actual"] for row in fixed["observations"] if row["matched"] is not None}
    proposed = {row["sample_id"]: row["actual"] for row in model["observations"] if row["matched"] is not None}
    shared = baseline.keys() & proposed.keys()
    return {
        "job": job_name(case["event_id"]),
        "decision": decision, "fixed_action": fixed["action"], "model_action": model["action"],
        "fixed_outcome": fixed["outcome"], "model_outcome": model["outcome"],
        "fixed_inputs": fixed["measured_inputs"], "model_inputs": model["measured_inputs"],
        "shared_inputs": len(shared), "changed_measurements": sum(baseline[i] != proposed[i] for i in shared),
        "model_seconds": model["model_seconds"], "total_tokens": model["total_tokens"],
    }


def duration(value: float | None) -> str:
    return "—" if value is None else f"{value * 1000:,.0f} ms"


def percent(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def render_metrics(metrics: dict) -> str:
    jobs = metrics["jobs"]
    requests = metrics["requests"]
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    attention = ""
    if jobs["attention"]:
        entries = "".join(f"<li><code>{text(item['job'])}</code> · {text(item['state'])}"
                          + (f" · worker {text(item['worker'])}" if item["worker"] else "") + "</li>"
                          for item in jobs["attention"])
        attention = f"""<section class="attention"><h2>Needs attention</h2>
          <p>Inspect each job with <code>reprobench workflow status --job DIR</code> before recovery.</p>
          <ul>{entries}</ul></section>"""

    coverage = f"{requests['calls_with_tokens']} of {requests['calls']} calls reported token usage."
    if requests["calls_with_tokens"]:
        coverage += f" Reported subtotal · {requests['reported_tokens']:,} tokens."
    if jobs["unmetered"]:
        coverage += f" Jobs without historical metering · {jobs['unmetered']}."
    providers = sorted(metrics["providers"], key=lambda p: p["timeout_rate"] if p["timeout_rate"] is not None else -1,
                       reverse=True)
    provider_rows = "".join(f"""<tr>
      <th scope="row">{text(p['provider'])}<small>{text(p['model'])}</small></th>
      <td data-label="Calls">{p['calls']}</td><td data-label="Errors">{p['errors']}<small>{percent(p['error_rate'])}</small></td>
      <td data-label="HTTP 429">{p['rate_limited']}</td>
      <td data-label="Timeout rate">{percent(p['timeout_rate'])}<small>{p['timeouts']} / {p['finished']} settled</small></td>
      <td data-label="P95 elapsed">{duration(p['elapsed_seconds']['p95'])}</td>
      <td data-label="P95 TTFT">{duration(p['ttft_seconds']['p95'])}</td>
      <td data-label="Skipped">{p['skipped']}</td></tr>""" for p in providers)
    if not provider_rows:
        provider_rows = '<tr><td colspan="8">No provider activity recorded.</td></tr>'

    rows = []
    scale = requests["elapsed_seconds"]["p99"] or 0.001
    for label, group in (("All requests", requests), *metrics["steps"].items()):
        for field, metric in (("elapsed_seconds", "Elapsed"), ("ttft_seconds", "TTFT")):
            distribution = group[field]
            cells = []
            for rank in ("p50", "p95", "p99"):
                value = distribution[rank]
                bar = ""
                if value is not None:
                    bar = f'<span class="bar" style="width:{min(100, value / scale * 100):.2f}%"></span>'
                cells.append(f'<td data-label="{rank.upper()}">{duration(value)}{bar}</td>')
            rows.append(f"""<tr class="{field}"><th scope="row">{text(label.capitalize())}</th>
              <td>{metric}</td><td data-label="Samples">{distribution['samples']}</td>{''.join(cells)}</tr>""")

    groups = []
    for title, counts in (
        ("Job state", jobs["states"]), ("Experiment outcome", jobs["outcomes"]),
        ("Model degradation", jobs["degradations"]), ("Worker recovery", jobs["worker_recoveries"]),
        ("Timeout phase", requests["timeout_phases"]), ("Skipped requests", requests["skip_reasons"]),
    ):
        entries = "".join(f"<dt>{'TTFT' if name == 'ttft' else text(name.replace('_', ' ').capitalize())}</dt><dd>{count}</dd>"
                          for name, count in sorted(counts.items()))
        content = f"<dl>{entries}</dl>" if entries else '<p class="meta">None recorded</p>'
        groups.append(f"<div><h3>{title}</h3>{content}</div>")

    comparison = ""
    if "comparison" in metrics:
        pairs = metrics["comparison"]
        comparisons = "".join(f"""<tr><th scope="row"><code>{text(c['job'])}</code>
          <small>{text(c['decision'].replace('_', ' '))}</small></th>
          <td data-label="Fixed rule">{text(c['fixed_action'])}<small>{text(c['fixed_outcome'])} · {c['fixed_inputs']} inputs</small></td>
          <td data-label="Model path">{text(c['model_action'] or '—')}<small>{text(c['model_outcome'] or 'No run')} · {c['model_inputs']} inputs</small></td>
          <td data-label="Changed / shared">{c['changed_measurements']} / {c['shared_inputs']}</td>
          <td data-label="API time">{duration(c['model_seconds'])}</td>
          <td data-label="Tokens">{text(c['total_tokens'] if c['total_tokens'] is not None else '—')}</td></tr>"""
          for c in pairs["cases"])
        comparison = f"""<section><h2>Paired decisions</h2>
          <p>{pairs['different_actions']} of {pairs['model_comparisons']} model comparisons changed the action.
          Measurement changes count only inputs measured in both runs.</p>
          <div class="table-wrap"><table class="pairs"><thead><tr><th>Job</th><th>Fixed rule</th><th>Model path</th>
          <th>Changed / shared</th><th>API time</th><th>Tokens</th></tr></thead><tbody>{comparisons}</tbody></table></div></section>"""

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Workflow health · Reprobench</title>
<style>{STYLES}
main {{ max-width: 1100px }}
header {{ border-top: 4px solid #165676; padding-top: 18px }}
header p {{ display:flex; flex-wrap:wrap; justify-content:space-between; gap:8px }}
header strong {{ color:#165676; letter-spacing:0.1em; font-size:.85rem }}
h1 {{ margin-bottom:0 }} h3 {{ margin:0 0 8px }}
.stats, .details {{ display:grid; gap:20px; grid-template-columns:repeat(auto-fit,minmax(min(210px,100%),1fr)) }}
.stats {{ background:#12374a; color:white; border:none }}
.stats b {{ display:block; font-size:2rem; font-variant-numeric:tabular-nums }}
.stats small {{ color:#c8e1eb }}
.attention {{ border-left:4px solid #b8631a }}
.details {{ grid-template-columns:repeat(auto-fit,minmax(min(260px,100%),1fr)) }}
.details dl {{ margin:0; grid-template-columns:1fr auto; gap:4px 16px }}
.details dd {{ font-weight:650 }}
th small {{ display:block; font-weight:400 }} tbody th {{ background:white }}
.bar {{ display:block; height:4px; margin-top:5px; border-radius:2px; background:#1e729c }}
.ttft_seconds .bar {{ background:#13836f }}
td {{ font-variant-numeric:tabular-nums; white-space:nowrap }}
table {{ min-width:650px }} .meta {{ font-size:.9rem }} .table-wrap + p {{ margin-bottom:0 }}
@media (max-width:840px) {{
  .stats {{ grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px }}
  .stats div {{ font-size:.92rem }} .stats small {{ display:block }}
  table, tbody {{ display:block; min-width:0 }}
  thead {{ position:absolute; clip-path:inset(50%); width:1px; height:1px; overflow:hidden }}
  tr {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:8px; padding:14px 0;
        border-top:1px solid #d7e0e4; align-items:center }}
  .pairs tr {{ grid-template-columns:repeat(2,minmax(0,1fr)) }}
  th,td {{ font-size:.88rem; white-space:normal; padding:0; border:none; overflow-wrap:anywhere }}
  th,td[colspan] {{ grid-column:1/-1 }}
  .latency th {{ grid-column:auto }}
  td[data-label]::before {{ content:attr(data-label); display:block; font-size:.78rem; color:#526777 }}
}}
</style></head><body><main>
<header><p><strong>REPROBENCH</strong><span class="meta">Local snapshot · {timestamp}</span></p>
<h1>Workflow health</h1></header>
<section class="stats" aria-label="Overview">
<div>Investigations<b>{jobs['count']}</b><small>{jobs['recovered']} recovered · {jobs['running_workers'].get('lost', 0)} lost workers</small></div>
<div>API reservations<b>{requests['calls']}</b><small>{requests['retries']} retries · {requests['skipped']} skipped locally</small></div>
<div>Timeout rate<b>{percent(requests['timeout_rate'])}</b><small>{requests['timeouts']} of {requests['finished']} settled calls</small></div>
<div>Degradation rate<b>{percent(jobs['degradation_rate'])}</b><small>{jobs['degraded']} of {jobs['settled_model_jobs']} settled model jobs</small></div>
</section>
{attention}
<section><h2>Provider health</h2>
<p>{requests['received']} replies · {requests['errors']} errors · {requests['reserved']} reserved · {requests['unknown']} unknown</p>
<div class="table-wrap"><table><thead><tr><th>Provider / model</th><th>Calls</th><th>Errors</th><th>HTTP 429</th>
<th>Timeout rate</th><th>P95 elapsed</th><th>P95 TTFT</th><th>Skipped</th></tr></thead><tbody>{provider_rows}</tbody></table></div>
<p class="meta">{coverage}</p></section>
<section><h2>Request latency</h2>
<p class="meta">Elapsed includes failed calls. Time to first token (TTFT) starts at dispatch and ends at the first nonblank content.</p>
<div class="table-wrap"><table class="latency"><thead><tr><th>Step</th><th>Measure</th><th>Samples</th>
<th>P50</th><th>P95</th><th>P99</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p class="meta">Nearest rank · Bars scaled to overall P99 · — indicates no data. Retry backoff is separate ({duration(requests['backoff_seconds'])}).</p></section>
<section><h2>Outcomes and recovery</h2>
<p>Circuit openings <b>{requests['circuit_opens']}</b> · Recovery probes <b>{requests['probes']}</b> ·
Jobs blocked by an open circuit <b>{jobs['blocked'].get('circuit_open', 0)}</b></p>
<div class="details">{''.join(groups)}</div></section>
{comparison}
</main></body></html>"""
