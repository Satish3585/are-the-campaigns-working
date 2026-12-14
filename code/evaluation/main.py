"""Deterministic evaluator for the full campaign-agent run."""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from data import Dataset, JSON_COLUMNS, OUTPUT_COLUMNS
from planner import (
    _candidate_metrics,
    _eligible_for_funding,
    _settled,
)

METRIC_STATUSES = {"confirmed", "pending", "unavailable", "partial_window", "projected"}
COMPARISON_STATUSES = {"analyzed", "proposed"}


def _finite_number(value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _validate_scope(value: Any, label: str, issues: list[str]) -> str | None:
    if not isinstance(value, dict) or not _nonempty_string(value.get("scope_id")):
        issues.append(f"{label} must contain a non-empty scope_id")
        return None
    return value["scope_id"]


def _validate_metric_entry(item: dict[str, Any], index: int, issues: list[str]) -> None:
    label = f"decision_metrics_json[{index}]"
    if not _nonempty_string(item.get("ad_variant_id")):
        issues.append(f"{label}.ad_variant_id must be a non-empty string")
    _validate_scope(item.get("scope"), f"{label}.scope", issues)
    if not _finite_number(item.get("spend_usd")) or item["spend_usd"] < 0:
        issues.append(f"{label}.spend_usd must be finite and non-negative")
    outcomes = item.get("qualifying_outcomes")
    if outcomes is not None and (
        not isinstance(outcomes, int) or isinstance(outcomes, bool) or outcomes < 0
    ):
        issues.append(f"{label}.qualifying_outcomes must be a non-negative integer or null")
    if not isinstance(item.get("eligible"), bool):
        issues.append(f"{label}.eligible must be a boolean")

    primary = item.get("primary")
    if not isinstance(primary, dict):
        issues.append(f"{label}.primary must be an object")
    else:
        if not _nonempty_string(primary.get("name")) or not _nonempty_string(primary.get("unit")):
            issues.append(f"{label}.primary name and unit must be non-empty strings")
        _validate_status(primary, f"{label}.primary", issues)

    secondary = item.get("secondary")
    if not isinstance(secondary, dict):
        issues.append(f"{label}.secondary must be an object")
    else:
        if not _nonempty_string(secondary.get("name")) or not _nonempty_string(secondary.get("unit")):
            issues.append(f"{label}.secondary name and unit must be non-empty strings")
        _validate_status(secondary, f"{label}.secondary", issues)
        operator = secondary.get("operator")
        if not isinstance(operator, str) or operator not in {"<=", "<", ">=", ">", "=="}:
            issues.append(f"{label}.secondary.operator is invalid")
        if not _finite_number(secondary.get("limit")):
            issues.append(f"{label}.secondary.limit must be finite")
        if secondary.get("meets_limit") not in (True, False, None):
            issues.append(f"{label}.secondary.meets_limit must be boolean or null")
        for field in ("numerator", "denominator", "sample_size"):
            if field in secondary and secondary[field] is not None and (
                not isinstance(secondary[field], int)
                or isinstance(secondary[field], bool)
                or secondary[field] < 0
            ):
                issues.append(f"{label}.secondary.{field} must be a non-negative integer or null")
        if "wilson_95" in secondary:
            interval = secondary["wilson_95"]
            if interval is not None and (
                not isinstance(interval, list)
                or len(interval) != 2
                or any(not _finite_number(bound) for bound in interval)
            ):
                issues.append(f"{label}.secondary.wilson_95 must be two finite numbers or null")


def _validate_status(metric: dict[str, Any], label: str, issues: list[str]) -> None:
    status = metric.get("status")
    if not isinstance(status, str) or status not in METRIC_STATUSES:
        issues.append(f"{label}.status is invalid")
    value = metric.get("value")
    if value is not None and not _finite_number(value):
        issues.append(f"{label}.value must be finite or null")
    if status == "pending" and value is not None:
        issues.append(f"{label} reports a pending result with a confirmed value")


def _validate_comparison(
    item: dict[str, Any], index: int, request: dict[str, str],
    unallocated: float | None, issues: list[str],
) -> None:
    label = f"comparisons_json[{index}]"
    status = item.get("status")
    if not isinstance(status, str) or status not in COMPARISON_STATUSES:
        issues.append(f"{label}.status is invalid")
    arms = item.get("arms")
    if not isinstance(arms, list) or len(arms) < 2 or any(not _nonempty_string(arm) for arm in arms):
        issues.append(f"{label}.arms must contain at least two non-empty strings")
    for field in ("varied", "held_fixed"):
        values = item.get(field)
        if not isinstance(values, list) or any(not _nonempty_string(value) for value in values):
            issues.append(f"{label}.{field} must be an array of non-empty strings")

    comparison_id = item.get("comparison_id")
    if status == "analyzed":
        if not _nonempty_string(comparison_id):
            issues.append(f"{label}.comparison_id must identify a completed comparison")
        if not _nonempty_string(item.get("finding")):
            issues.append(f"{label}.finding must be a non-empty string")
    elif status == "proposed":
        if comparison_id is not None:
            issues.append(f"{label}.comparison_id must be null for a proposed test")
        if not _nonempty_string(item.get("decision_rule")):
            issues.append(f"{label}.decision_rule must be a non-empty string")

    cost_fields = {"estimated_cost_usd", "available_for_test_usd", "fits_budget"}
    if cost_fields.intersection(item):
        if not cost_fields.issubset(item):
            issues.append(f"{label} must provide test cost, available budget, and budget fit together")
        estimated = item.get("estimated_cost_usd")
        available = item.get("available_for_test_usd")
        fits = item.get("fits_budget")
        if not _finite_number(estimated) or estimated < 0:
            issues.append(f"{label}.estimated_cost_usd must be finite and non-negative")
        if not _finite_number(available) or available < 0:
            issues.append(f"{label}.available_for_test_usd must be finite and non-negative")
        if not isinstance(fits, bool):
            issues.append(f"{label}.fits_budget must be a boolean")
        elif _finite_number(estimated) and _finite_number(available) and fits != (estimated <= available):
            issues.append(f"{label}.fits_budget does not match the test cost and available budget")
        if (
            _finite_number(available)
            and unallocated is not None
            and abs(float(available) - unallocated) > 0.02
        ):
            issues.append(f"{label}.available_for_test_usd does not match unallocated budget")

    if "fits_deadline" in item and item["fits_deadline"] not in (True, False, None):
        issues.append(f"{label}.fits_deadline must be boolean or null when timing is unknown")
    asks_deadline = bool(re.search(
        r"\b(review date|result by|results by|deadline|settle in time)\b",
        request.get("question", ""),
        re.IGNORECASE,
    ))
    if asks_deadline and request.get("decision_deadline") and "fits_deadline" not in item:
        issues.append(f"{label}.fits_deadline is required when the request asks about its deadline")
    has_timing_evidence = bool(re.search(
        r"\b\d+\s*(?:hours?|days?|weeks?)\b", request.get("question", ""), re.IGNORECASE
    ))
    if asks_deadline and not has_timing_evidence and item.get("fits_deadline") is not None:
        issues.append(f"{label}.fits_deadline must be null without delivery/reporting timing evidence")


def _quoted_test_cost(question: str) -> float | None:
    per_arm_patterns = (
        re.compile(
            r"\$\s*(\d+(?:\.\d+)?)\s*(?:of\s+[^.;,$]{1,40}?\s+)?per[- ]arm\b",
            re.IGNORECASE,
        ),
        re.compile(r"\$\s*(\d+(?:\.\d+)?)[^.;,$]{0,24}\beach arm\b", re.IGNORECASE),
    )
    prices = {
        (match.start(), match.end()): float(match.group(1))
        for pattern in per_arm_patterns
        for match in pattern.finditer(question)
    }
    if len(prices) != 1:
        return None
    fees = (
        re.compile(
            r"\bone[- ]time\b[^.;$]{0,40}\$\s*(\d+(?:\.\d+)?)[^.;$]{0,30}\b[\w-]*fee\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\$\s*(\d+(?:\.\d+)?)[^.;$]{0,30}\bone[- ]time\b[^.;$]{0,30}\b[\w-]*fee\b",
            re.IGNORECASE,
        ),
    )
    fee_values = {
        (match.start(), match.end()): float(match.group(1))
        for pattern in fees
        for match in pattern.finditer(question)
    }
    return 2 * next(iter(prices.values())) + sum(fee_values.values())


def _parse_arrays(row: dict[str, Any], issues: list[str]) -> dict[str, list[Any]]:
    arrays: dict[str, list[Any]] = {}
    for column in JSON_COLUMNS:
        try:
            value = json.loads(row.get(column))
        except (json.JSONDecodeError, TypeError):
            issues.append(f"{column} is missing or invalid JSON")
            continue
        if not isinstance(value, list):
            issues.append(f"{column} must be a JSON array")
        else:
            arrays[column] = value
            if any(not isinstance(item, dict) for item in value):
                issues.append(f"{column} must contain only JSON objects")
    return arrays


def _validate_row(request: dict[str, str], row: dict[str, Any], dataset: Dataset) -> list[str]:
    issues: list[str] = []
    case_id = request["case_id"]
    if None in row:
        issues.append("output row has extra CSV fields")
    if row.get("case_id") != case_id:
        issues.append("case_id does not match the requested case")
    if not isinstance(row.get("rationale"), str) or not row["rationale"].strip():
        issues.append("rationale must be a non-empty string")
    arrays = _parse_arrays(row, issues)

    budget = float(request["budget_usd"])
    try:
        unallocated = float(row.get("unallocated_budget_usd"))
    except (TypeError, ValueError, OverflowError):
        unallocated = math.nan
    if not math.isfinite(unallocated) or unallocated < 0:
        issues.append("unallocated_budget_usd must be finite and non-negative")
        unallocated_value = None
    else:
        unallocated_value = unallocated

    context = dataset.request_context(request)
    candidates = _candidate_metrics(context)
    candidate_by_key = {
        (candidate["scope"]["scope_id"], candidate["ad"]["ad_id"]): candidate
        for candidate in candidates
    }
    scopes = {scope["scope_id"]: scope for scope in context["scopes"]}
    source_ids = {case_id}
    source_ids.update(scopes)
    test_arms: dict[str, set[str]] = {}
    for evidence in context["evidence"]:
        delivery = evidence["delivery"]
        source_ids.update((evidence["ad"]["ad_id"], delivery["delivery_id"]))
        source_ids.update(row["report_id"] for row in evidence["outcomes"] + evidence["secondary"])
        source_ids.update(segment["segment_report_id"] for segment in evidence["segments"])
        for test in evidence["tests"]:
            source_ids.add(test["comparison_id"])
            test_arms.setdefault(test["comparison_id"], set()).add(test["arm_id"])

    allocations = arrays.get("allocations_json", [])
    allocated_total = 0.0
    by_scope: dict[str, float] = {}
    by_scope_ad: dict[tuple[str, str], float] = {}
    for index, item in enumerate(allocations):
        if not isinstance(item, dict):
            continue
        label = f"allocations_json[{index}]"
        ad_id = item.get("ad_variant_id")
        scope_id = _validate_scope(item.get("scope"), f"{label}.scope", issues)
        amount = item.get("allocation_usd")
        if not _nonempty_string(ad_id):
            issues.append(f"{label}.ad_variant_id must be a non-empty string")
        if not _finite_number(amount) or amount < 0:
            issues.append(f"{label}.allocation_usd must be finite and non-negative")
            continue
        allocated_total += float(amount)
        if scope_id is None or not _nonempty_string(ad_id):
            continue
        by_scope[scope_id] = by_scope.get(scope_id, 0.0) + float(amount)
        key = (scope_id, ad_id)
        by_scope_ad[key] = by_scope_ad.get(key, 0.0) + float(amount)

        scope = scopes.get(scope_id)
        if scope is None:
            issues.append(f"{label} uses a scope outside this request")
        elif scope.get("eligible") != 1:
            issues.append(f"{label} uses an ineligible scope")
        ad = dataset.ads.get(ad_id) if isinstance(ad_id, str) else None
        if ad is None or ad.get("campaign_id") != request["campaign_id"]:
            issues.append(f"{label} uses an ad outside the requested campaign")
        candidate = candidate_by_key.get(key)
        if candidate is None or not _eligible_for_funding(candidate, request["objective"]):
            issues.append(f"{label} lacks eligible, settled primary and passing secondary evidence")

    if abs(allocated_total + (unallocated_value if unallocated_value is not None else 0.0) - budget) > 0.02:
        issues.append("budget reconciliation failed")
    if allocated_total > budget + 0.01:
        issues.append("allocation exceeds request budget")

    for scope_id, amount in by_scope.items():
        scope = scopes.get(scope_id)
        cap = scope.get("max_spend_usd") if scope else None
        if cap is not None and amount > float(cap) + 0.01:
            issues.append(f"scope spend cap exceeded for {scope_id}")
    for (scope_id, ad_id), amount in by_scope_ad.items():
        candidate = candidate_by_key.get((scope_id, ad_id))
        limit = dataset.latest_limit(scope_id, ad_id, context["cutoff"])
        if not limit:
            continue
        cap = float(limit["max_spend_usd"]) if limit.get("max_spend_usd") is not None else math.inf
        capacity = limit.get("remaining_capacity")
        if capacity is not None and candidate and candidate["qualifying_outcomes"]:
            cap = min(cap, int(capacity) * candidate["spend_usd"] / candidate["qualifying_outcomes"])
        if amount > cap + 0.01:
            issues.append(f"ad spend/capacity limit exceeded for {scope_id}/{ad_id}")

    for index, item in enumerate(arrays.get("decision_metrics_json", [])):
        if not isinstance(item, dict):
            continue
        _validate_metric_entry(item, index, issues)
        scope_value = item.get("scope")
        metric_scope_id = scope_value.get("scope_id") if isinstance(scope_value, dict) else None
        metric_ad_id = item.get("ad_variant_id")
        key = (
            (metric_scope_id, metric_ad_id)
            if _nonempty_string(metric_scope_id) and _nonempty_string(metric_ad_id)
            else None
        )
        candidate = candidate_by_key.get(key)
        if candidate is None:
            issues.append(f"decision_metrics_json[{index}] describes an ad/scope outside this request")
        else:
            primary = item.get("primary")
            secondary = item.get("secondary")
            if isinstance(primary, dict) and primary.get("name") != request["objective"]:
                issues.append(f"decision_metrics_json[{index}].primary.name does not match the request objective")
            if isinstance(secondary, dict) and secondary.get("name") != request["secondary_metric"]:
                issues.append(f"decision_metrics_json[{index}].secondary.name does not match the request metric")
            if item.get("eligible") is not candidate["eligible"]:
                issues.append(f"decision_metrics_json[{index}].eligible does not match the request scope")
            if isinstance(primary, dict) and primary.get("status") == "confirmed" and candidate["primary"]["status"] != "confirmed":
                issues.append(f"decision_metrics_json[{index}] confirms a primary outcome that is not settled by as_of")
            if isinstance(secondary, dict) and secondary.get("status") == "confirmed" and candidate["secondary"]["status"] != "confirmed":
                issues.append(f"decision_metrics_json[{index}] confirms a secondary result that is not settled by as_of")

    for index, item in enumerate(arrays.get("creative_recommendations_json", [])):
        if not isinstance(item, dict):
            continue
        label = f"creative_recommendations_json[{index}]"
        if item.get("ad_variant_id") is not None and not _nonempty_string(item.get("ad_variant_id")):
            issues.append(f"{label}.ad_variant_id must be a non-empty string or null")
        for field in ("element", "proposed_change"):
            if not _nonempty_string(item.get(field)):
                issues.append(f"{label}.{field} must be a non-empty string")
        for field in ("reference", "source_id", "visual_observation", "asset_path"):
            if field in item and item[field] is not None and not isinstance(item[field], str):
                issues.append(f"{label}.{field} must be a string or null")
        ad_id = item.get("ad_variant_id")
        if ad_id is not None:
            ad = dataset.ads.get(ad_id) if isinstance(ad_id, str) else None
            if ad is None or ad.get("campaign_id") != request["campaign_id"]:
                issues.append(f"{label}.ad_variant_id is outside the requested campaign")
        source_id = item.get("source_id")
        if isinstance(source_id, str) and source_id not in source_ids:
            issues.append(f"{label}.source_id cites an unknown or post-as_of source")

    for index, item in enumerate(arrays.get("comparisons_json", [])):
        if not isinstance(item, dict):
            continue
        _validate_comparison(item, index, request, unallocated_value, issues)
        comparison_id = item.get("comparison_id")
        if item.get("status") == "analyzed":
            if not isinstance(comparison_id, str) or comparison_id not in test_arms:
                issues.append(f"comparisons_json[{index}] cites a comparison unavailable by as_of")
            elif (
                isinstance(item.get("arms"), list)
                and all(_nonempty_string(arm) for arm in item["arms"])
                and not set(item["arms"]).issubset(test_arms[comparison_id])
            ):
                issues.append(f"comparisons_json[{index}] includes an arm absent from the cited comparison")
            if isinstance(comparison_id, str) and comparison_id in test_arms:
                pending = False
                for evidence in context["evidence"]:
                    if not any(test["comparison_id"] == comparison_id for test in evidence["tests"]):
                        continue
                    reports = evidence["outcomes"]
                    latest = max(reports, key=lambda report: (report["reported_on"], report["report_id"])) if reports else None
                    if latest is None or not _settled(latest, context["cutoff"]):
                        pending = True
                if pending and "pending" not in str(item.get("finding", "")).lower():
                    issues.append(f"comparisons_json[{index}] presents pending outcomes as settled")

    for index, item in enumerate(arrays.get("evidence_refs_json", [])):
        if not isinstance(item, dict):
            continue
        label = f"evidence_refs_json[{index}]"
        source_id = item.get("source_id")
        if not _nonempty_string(source_id) or not _nonempty_string(item.get("detail")):
            issues.append(f"{label} requires non-empty source_id and detail strings")
        elif source_id not in source_ids:
            issues.append(f"{label} cites an unknown or post-as_of source {source_id}")

    quoted_cost = _quoted_test_cost(request.get("question", ""))
    if quoted_cost is not None:
        proposed = [
            item for item in arrays.get("comparisons_json", [])
            if isinstance(item, dict) and item.get("status") == "proposed"
        ]
        if not proposed:
            issues.append("priced test request has no proposed comparison")
        for index, item in enumerate(proposed):
            estimate = item.get("estimated_cost_usd")
            if not _finite_number(estimate) or abs(float(estimate) - quoted_cost) > 0.02:
                issues.append(f"proposed comparison cost does not include both arms and quoted fees (expected ${quoted_cost:.2f})")
    return issues


def _write_reports(dataset: Dataset, verdicts: list[str], passes: int, usage: dict[str, Any]) -> None:
    report = [
        "# Evaluation Report",
        "",
        f"Scored cases: {len(dataset.requests)}",
        f"Passed: {passes}",
        f"Failed: {len(dataset.requests) - passes}",
        "",
        "## Verdicts",
        "",
        *verdicts,
    ]
    (CODE / "evaluation" / "evaluation.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8", newline="\n"
    )
    models = usage.get("models", {}) if isinstance(usage, dict) else {}
    request_count = len(dataset.requests)
    total_calls = total_input = total_output = 0
    lines = [
        "# Token Usage and Cost Analysis",
        "",
        f"Run mode: `{usage.get('run_mode', 'unknown') if isinstance(usage, dict) else 'unknown'}`",
        f"Requests in run: {usage.get('request_count', request_count) if isinstance(usage, dict) else request_count}",
        "",
        "## Models",
        "",
        "| Provider | Model | Calls | Input tokens | Output tokens | Total tokens | Estimated cost USD |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    if not models:
        lines.append("| None | None | 0 | 0 | 0 | 0 | 0.0000 |")
    else:
        for model, values in sorted(models.items()):
            calls = int(values["calls"])
            input_tokens = int(values["input_tokens"])
            output_tokens = int(values["output_tokens"])
            total_calls += calls
            total_input += input_tokens
            total_output += output_tokens
            lines.append(
                f"| OpenAI-compatible | {model} | {calls} | {input_tokens} | {output_tokens} "
                f"| {input_tokens + output_tokens} | Not available |"
            )
    total_tokens = total_input + total_output
    lines.extend([
        "",
        "## Overall Totals",
        "",
        f"- Model calls: {total_calls}",
        f"- Input tokens: {total_input}",
        f"- Output tokens: {total_output}",
        f"- Total tokens: {total_tokens}",
        f"- Average tokens per request: {total_tokens / request_count if request_count else 0:.2f}",
        "- Estimated total cost USD: 0.0000 for the deterministic run",
        "- Estimated cost per request USD: 0.0000",
    ])
    (CODE / "evaluation" / "usage_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
    )


def evaluate() -> int:
    try:
        dataset = Dataset.load(ROOT)
        with (ROOT / "output.csv").open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != OUTPUT_COLUMNS:
                raise ValueError("output.csv header does not match the submission contract")
            rows = list(reader)
    except (OSError, ValueError, KeyError) as error:
        print(f"Evaluation could not start: {error}", file=sys.stderr)
        return 2

    by_id: dict[str, dict[str, Any]] = {}
    duplicate_ids: set[str] = set()
    extra_ids: set[str] = set()
    expected_ids = {request["case_id"] for request in dataset.requests}
    for row in rows:
        case_id = row.get("case_id")
        if case_id in by_id:
            duplicate_ids.add(case_id)
        elif case_id not in expected_ids:
            extra_ids.add(str(case_id))
        else:
            by_id[case_id] = row

    verdicts: list[str] = []
    passes = 0
    for request in dataset.requests:
        case_id = request["case_id"]
        row = by_id.get(case_id)
        issues = ["duplicate output case_id"] if case_id in duplicate_ids else []
        if row is None:
            issues.append("missing output row")
        else:
            issues.extend(_validate_row(request, row, dataset))
        if not issues:
            passes += 1
        summary = "; ".join(issues) if issues else (
            "schema, cutoff-visible citations, eligibility, caps, budget, and test structure checked"
        )
        verdicts.append(f"- {case_id}: {'PASS' if not issues else 'FAIL'} — {summary}")
    for case_id in sorted(extra_ids):
        verdicts.append(f"- {case_id}: FAIL — unexpected output case_id")

    if len(rows) != len(dataset.requests):
        verdicts.append(
            f"- output.csv: FAIL — expected {len(dataset.requests)} rows, found {len(rows)}"
        )
    usage_path = CODE / "evaluation" / "usage.json"
    try:
        usage = json.loads(usage_path.read_text(encoding="utf-8")) if usage_path.exists() else {}
    except (OSError, json.JSONDecodeError):
        usage = {}
    _write_reports(dataset, verdicts, passes, usage)
    failed = len(verdicts) - passes
    print(f"Evaluated {len(rows)} output rows: {passes} passed, {failed} failed.")
    return 0 if failed == 0 and len(rows) == len(dataset.requests) else 1


if __name__ == "__main__":
    raise SystemExit(evaluate())
