# Reprobench

Reprobench turns a failed test into a repeatable experiment. A fixed rule or a model selects a registered comparison. Reprobench checks the evidence and budget, runs the C implementations, and saves the measurements and a replay bundle.

## Quick start

Use Linux or WSL with Python 3.11+ and `cc` in `/usr/bin` or `/bin`.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install .

scratch=$(mktemp -d)
python3 tests/synthetic_case.py "$scratch/input"
reprobench compare --template "$scratch/input" --case "$scratch/input/case.json" \
  --output "$scratch/runs"
```

This run uses the fixed rule and needs no model key. The affected input `05` produces `7 → 5` and the control `03` produces `3 → 3`. Open `report.html` in the printed run directory. `Matched` means the measurements agree with the case assertions, including the expected faulty baseline.

## Start an investigation

Supply a completed, failed `workflow_run` event and its plain-text test log. In a receiving GitHub Actions workflow, `GITHUB_EVENT_PATH` points to the event JSON. Choose the test name and its trusted experiment inputs. [GitHub Actions events](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#workflow_run)

```sh
reprobench workflow ingest-github --event event.json --log failed-job.log --test test_measurement \
  --template "$scratch/input" --case "$scratch/input/case.json" --output "$scratch/jobs"
```

Use `--simulated` for locally generated events. Repeating the same event and inputs opens the saved job. A new GitHub run attempt gets its own job. The job keeps the original event and log locally. The model receives a bounded excerpt with common credentials and identifiers filtered. Review excerpts before enabling hosted inference.

For other sources, start a job with a stable event ID.

```sh
reprobench workflow start --event-id example-ci-run-17 --template "$scratch/input" \
  --case "$scratch/input/case.json" --output "$scratch/jobs"
```

## Select and review an experiment

Set `$job` to the saved job directory. Give `proposal-request.json` to a model and save its original reply as `proposal.json`. The proposal step validates the action, cited inputs, and budget, runs the approved comparison, and writes `review-request.json` with the measurements. Give that request to the model and save the reply as `review.json`.

```sh
reprobench workflow advance --job "$job" --step proposal --response proposal.json --source human-relayed
reprobench workflow advance --job "$job" --step review --response review.json --source human-relayed
reprobench workflow status --job "$job"
```

Use `codex-subagent` or `recorded` for those reply sources. The workflow saves requests, replies, and results. It claims each step before requesting a reply. A model error leaves the step ready to retry. Delivering the same CI event resumes the pending step or returns the completed status.

For a service that supports Chat Completions with JSON output, set `REPROBENCH_MODEL_API_KEY` in the calling process. Pass `--api-base "$MODEL_BASE_URL" --model "$MODEL_NAME"` to `workflow advance` for one step or `workflow ingest-github` for both. Reprobench appends `/chat/completions` and uses the system HTTPS proxy settings. Automatic ingestion writes JSON status to stdout and diagnostics to stderr.

Add `--recover-model-errors` to automatic ingestion to retry a timeout or HTTP 408, 500, 502, 503, or 504 once within the same claimed step. Each request attempt has a local audit record. An unavailable or rejected proposal falls back to the fixed comparison when the revision budget allows it. Otherwise the investigation ends as `needs_evidence`. A failed review keeps the existing measurements. A finished comparison without a review records the recovery in its report and ends as `completed_without_review`. Valid requests for more evidence and local configuration errors retain their own states.

### Compare selection policies

Export a shared brief with `reprobench brief`. Use `--context` for a reviewed excerpt of the initial evidence. Assertions stay local.

```sh
reprobench brief --template "$scratch/input" --case "$scratch/input/case.json" \
  --output "$scratch/brief"
reprobench compare --template "$scratch/input" --case "$scratch/input/case.json" \
  --brief "$scratch/brief"/brief-*.json --output "$scratch/fixed"
```

Add `--proposal proposal.json --proposal-source human-relayed` to use a model's validated choice. Keep the brief, timeout, and revision budget the same across policies. Add `--alternatives catalog.json` to both commands to offer more comparisons. The catalog maps actions to `template`, `case`, and `description`. Alternatives share the ordered sample IDs, origins, input bytes, and measurement unit. Their registries can declare a `changed_variable`.

Use `--edited-proposal` to save an edit alongside the original reply. For a standalone run, give `feedback.json` to the model and save a reply matching `review_format`. Record it with `reprobench record-review --bundle path/to/run --response review.json --source human-relayed`.

## Register a comparison

Use files from a trusted directory.

- `baseline.c` and `candidate.c` take one fixed-width hexadecimal argument per sample and print one signed 64-bit decimal integer per input, in order. Send diagnostics to stderr. Reprobench builds with `cc -std=c11 -O0 -Wall -Wextra` and supplies a minimal environment.
- `registry.json` defines a versioned `id`, measurement `unit`, `input_bytes` from 1 to 64, and `baseline` and `candidate` entries under `revisions` with `version`, `source_ref`, and `sha256`. Generate digests with `sha256sum baseline.c candidate.c`. Optional `display` settings use `unit` and `decimal_places` to format fixed-point readings.
- `case.json` sets `template` to the registry ID and lists 1 to 64 `samples` with unique `id` values, `origin`, `hex`, and `expected` measurements for both revisions. Origins are `Historical evidence`, `Synthetic input`, and `Captured input`. Optional fields are `question`, `evidence`, `if_matched`, `if_different`, and `evidence_needed`.

A comparison uses two revisions. With a smaller `--max-revisions` budget, a model can request more evidence. `--timeout` applies to each revision's combined build and execution and separately to the compiler version check.

## Read a report and replay

The run directory contains `report.html`, `report.json`, and `reproduction.zip`. The report shows input provenance, what changed, measurements, assertions, commands, outputs, and elapsed time. Keep private evidence in a local output directory.

Extract a reviewed ZIP and run the command below inside the extracted directory. For a custom timeout, use the saved `rerun_from_bundle` command. Use `reprobench render --bundle path/to/run` to regenerate the page and ZIP for a saved run.

```sh
reprobench compare --template . --case case.json --output ../reruns
```

Comparison exit codes are `0` for matched assertions, `1` for a difference, incomplete measurement, or request for more evidence, `2` for invalid input or a rejected proposal, and `130` for interruption.

## Test

```sh
python3 -B -m unittest discover -s tests -v
```

Tests use generated C inputs and a local model endpoint. GitHub Actions runs the synthetic comparison and links its report and replay artifact from the job summary.
