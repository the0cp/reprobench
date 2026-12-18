# Reprobench

Turn a failed test into a repeatable controlled experiment.

Given two registered C implementations (baseline and candidate), Reprobench:

1. Compiles and runs them
2. Measures results on fixed inputs
3. Checks assertions and produces a reproducible report + replay bundle

It supports a fixed selection rule, or letting a model choose and review experiments within a budget.

## Quick start

Requires Linux or WSL, Python 3.11+, and system `cc`.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install .

scratch=$(mktemp -d)
python3 tests/synthetic_case.py "$scratch/input"
reprobench compare \
  --template "$scratch/input" \
  --case "$scratch/input/case.json" \
  --output "$scratch/runs"
```

This run uses the fixed rule and needs no model key. Input `05` produces `7 → 5`, control input `03` produces `3 → 3`. Open `report.html` in the printed run directory. `Matched` means the measurements agree with the case assertions (including the expected faulty baseline).

## Main commands

| Command | Purpose |
| --- | --- |
| `reprobench compare` | Run a comparison directly |
| `reprobench brief` | Export initial evidence for a model proposal |
| `reprobench workflow` | Start a resumable investigation from a CI failure |
| `reprobench render` | Regenerate HTML report and ZIP from a saved run |
| `reprobench record-review` | Record a model's review of a saved run |

## Start an investigation from a GitHub Actions failure

Feed a completed failed `workflow_run` event and its log:

```sh
reprobench workflow ingest-github \
  --event event.json \
  --log failed-job.log \
  --test test_measurement \
  --template "$scratch/input" \
  --case "$scratch/input/case.json" \
  --output "$scratch/jobs"
```

The job waits for a proposal by default. Add `--fixed-rule` to run both revisions without a model key. A budget below two revisions yields `needs_evidence`. Use `--simulated` for locally generated events. Duplicate deliveries reuse the job in the same output directory. A new run attempt gets its own job.

Advance the investigation after the model returns a proposal or review:

```sh
reprobench workflow advance --job "$job" --step proposal --response proposal.json --source human-relayed
reprobench workflow advance --job "$job" --step review   --response review.json   --source human-relayed
reprobench workflow status  --job "$job"
```

To try the hosted demo, open **Actions → Synthetic measurement test → Run workflow** on the default branch. The baseline test fails on input `05`. Follow its summary to **Investigate measurement failure** and select the matching run number and attempt. Its artifact contains the HTML report, JSON, and replay ZIP.

## Recover a stopped worker

Run `reprobench workflow status --job "$job"` on the same Linux host. A running step shows the worker status and its last heartbeat. If the worker is `lost`, run:

```sh
reprobench workflow recover --job "$job"
```

The local worker holds an exclusive file lock until it exits. A delayed heartbeat cannot transfer ownership. Repeating intake with `--fixed-rule` or `--recover-model-errors` also checks for lost workers. For older jobs marked `untracked`, stop any older workers before manual recovery.

Recovery never contacts a model. It validates a saved reply or uses the original fallback policy. A request with no recorded outcome stays charged as `unknown`. If the step returns to manual processing, use `workflow advance` to resume it explicitly.

If no comparison started, recovery can start the registered comparison. Once a run exists, recovery reuses it. An interrupted revision stays unconfirmed, with earlier measurements preserved in the report. An interrupted comparison exits with code 130.

## Model providers and budgets

For a Chat Completions endpoint that supports JSON responses, set the key in the calling process's environment. Add a profile to a trusted `~/.config/reprobench/providers.toml` file:

```toml
[gemini]
api_base = "https://generativelanguage.googleapis.com/v1beta/openai/"
model = "gemini-3.5-flash-lite"
api_key_env = "REPROBENCH_MODEL_API_KEY"

[other]
api_base = "https://provider.example/v1"
model = "your-model"
api_key_env = "OTHER_API_KEY"
```

Add `--provider gemini` to `workflow ingest-github` to automate selection and review, or to `workflow advance` for one step. Use `--providers FILE` for a different file. For one-off calls use `--api-base URL --model NAME [--api-key-env VAR]`. Reprobench appends `/chat/completions`.

New jobs allow four API requests by default. Set `--max-model-calls` at creation to cap attempts across retries and resumes. With `--recover-model-errors`, automated intake retries eligible failures once per step, then falls back to the fixed rule or keeps the measurements without a review. Set `--model-retries 0` to skip retries or choose up to four. The random wait before each retry ranges from zero to 0.25, 0.5, 1 or 2 seconds respectively.

`--model-timeout 30` limits each attempt from startup through the complete response. For providers supporting Chat Completions SSE with usage reporting, add `--stream --ttft-timeout 10 --idle-timeout 5`. These values are the defaults in seconds. The earliest deadline wins.

TTFT measures time to the first nonblank content received by the client. Further nonblank content resets only the idle timer. Heartbeats and role updates do neither. A stream must finish with `stop` and `[DONE]` before validation. Responses are limited to 1 MiB. Check `model_usage.requests` for timings and the timeout phase (`ttft`, `idle`, or `request`).

Jobs sharing a local output directory, API base and model share four in-flight slots. Three consecutive transient failures open the circuit for 30 seconds. HTTP 429 is never retried immediately. A positive `Retry-After` on 429 or 503 opens the circuit for the requested delay, capped at one day. After cooldown, one request probes recovery.

Busy or unavailable providers trigger local fallback with recovery enabled. Otherwise the step stays pending. Check `model_usage.skipped` for local rejections, which spend no API calls. Reports separate backoff from request time and show unknown token usage when the provider omits it. Coordination uses `.reprobench-providers.sqlite3` in the output directory and does not span independent CI runners.

The hosted demo uses the fixed rule by default. To enable model calls for the synthetic test, set the repository variables `REPROBENCH_API_BASE` and `REPROBENCH_MODEL` and the Actions secret `REPROBENCH_MODEL_API_KEY`. The demo allows two API requests.

## Compare decisions offline

Ingest the same failure twice with separate output directories, once with `--fixed-rule` and once with a model. Use the printed job paths:

```sh
reprobench workflow evaluate --pair "$fixed_job" "$model_job"
```

Repeat `--pair` for additional events. Each pair must share the initial evidence, actions, and experiment budget. The JSON shows selected actions, measured inputs, observations, time, and token usage. Fallbacks and requests for evidence are counted separately.

## Inspect workflow health

Read saved jobs without contacting a provider, recovering workers or running C code:

```sh
reprobench workflow metrics --jobs "$scratch/jobs"
reprobench workflow metrics --jobs "$scratch/jobs" --format html > health.html
reprobench workflow metrics --pair "$fixed_job" "$model_job" --format html > comparison.html
```

`--jobs` accepts job folders or their parent directories. Each resolved job path counts once. Each `--pair` adds the model job and compares its measurements with a verified baseline on shared inputs. A changed result alone cannot establish a better diagnosis.

The snapshot groups requests by step and provider/model. P50, P95 and P99 use the nearest rank of recorded durations, including failures. Timeout rates exclude pending, unknown and locally skipped calls. Degradation rates count settled model jobs that used a fallback, lost a review or needed evidence after a model failure. Missing measurements stay unknown.

## Register a comparison

Prepare these files in a trusted directory:

**baseline.c / candidate.c**  
Each program takes one fixed-width hexadecimal argument per sample and prints one signed 64-bit decimal integer per input, in order. Diagnostics go to stderr. Reprobench builds with:

```
cc -std=c11 -O0 -Wall -Wextra
```

**registry.json**  
Defines `id`, measurement `unit`, `input_bytes` (1–64), and the baseline/candidate revisions (`version`, `source_ref`, `sha256`).

**case.json**  
Points to the registry and lists 1–64 samples. Each sample has:

- `id`
- `origin` (`Historical evidence` / `Synthetic input` / `Captured input`)
- `hex`
- `expected` (values for both revisions)

Optional fields: `question`, `evidence`, `if_matched`, `if_different`, `evidence_needed`.

## Reports and replay

Every run produces:

- `report.html` — human-readable report
- `report.json` — machine-readable result
- `reproduction.zip` — full replay bundle

To re-run from an extracted bundle:

```sh
reprobench compare --template . --case case.json --output ../reruns
```

Exit codes:

- `0` — all assertions matched
- `1` — difference, incomplete measurement, or more evidence requested
- `2` — invalid input or rejected proposal
- `130` — interrupted

## Test

```sh
python3 -B -m unittest discover -s tests -v
```

GitHub Actions runs the synthetic comparison and links the report and replay artifact from the job summary.
