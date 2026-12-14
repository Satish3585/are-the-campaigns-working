# Solution README

## Run

From the repository root:

```powershell
py code/main.py --no-llm --output output.csv
```

This deterministic run requires only the Python standard library and the supplied dataset. It uses each request's `as_of` cutoff, confirmed primary and secondary evidence, eligibility, scope and ad limits, and reconciles allocations to the request budget.

## Model-backed run

Set `GEMINI_API_KEY` and optionally `GEMINI_MODEL` (defaults to `gemini-2.5-flash`), `GEMINI_VISION_MODEL`, and pricing variables, then run:

```powershell
py code/main.py --output output.csv
```

Model calls are optional; the baseline never claims model-backed reasoning.

## Evaluation

From the `code/` directory, run the focused and planner unit tests:

```powershell
python -m unittest discover -s tests -v
```

From the repository root, evaluate the current `output.csv`:

```powershell
py code/evaluation/main.py
```

The evaluator checks case coverage, required JSON object fields and types, finite non-negative allocations, request-specific ad/scope/campaign eligibility, spend caps, budget reconciliation, cutoff-visible evidence references, pending-result status, and proposed-test structure, pricing, budget fit, and deadline uncertainty. It does not independently judge the agent's metric calculations or the quality of its rationale and creative analysis.

## Outputs

- `output.csv`: generated allocation submission
- `code/evaluation/scored_agent_traces.jsonl`: evidence and stage trace per case
- `code/evaluation/evaluation.md`: per-case verdict report
- `code/evaluation/usage_report.md`: full-run usage report
