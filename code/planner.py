"""Evidence aggregation, constrained allocation, and output-plan construction."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from datetime import date
from typing import Any


def _settled(row: dict[str, Any], cutoff: date) -> bool:
    settles_on = row.get("settles_on")
    return row.get("count") is not None and (not settles_on or date.fromisoformat(settles_on) <= cutoff)


def _secondary_settled(row: dict[str, Any], cutoff: date) -> bool:
    settles_on = row.get("settles_on")
    return row.get("numerator") is not None and (not settles_on or date.fromisoformat(settles_on) <= cutoff)


def _round(value: float | None, places: int = 2) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return round(value, places)


def _within(value: float, operator: str, limit: float) -> bool:
    return {
        "<=": value <= limit,
        "<": value < limit,
        ">=": value >= limit,
        ">": value > limit,
        "==": value == limit,
    }.get(operator, False)


def _wilson_interval(successes: int, total: int) -> list[float] | None:
    if total <= 0:
        return None
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denominator
    return [_round(max(0.0, center - margin), 4), _round(min(1.0, center + margin), 4)]


def _float(value: Any) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _unit_value(request: dict[str, str], ad_id: str) -> float | None:
    explicit = _float(request.get("outcome_value_usd"))
    text = request.get("question", "")
    escaped_id = re.escape(ad_id)
    match = re.search(rf"\b{escaped_id}\b[^.\n]{{0,100}}?\$\s*(\d+(?:\.\d+)?)", text, re.IGNORECASE)
    if match:
        return float(match.group(1))
    match = re.search(rf"\$\s*(\d+(?:\.\d+)?)[^.\n]{{0,100}}?\b{escaped_id}\b", text, re.IGNORECASE)
    if match:
        return float(match.group(1))
    return explicit


def _candidate_metrics(context: dict[str, Any]) -> list[dict[str, Any]]:
    request = context["request"]
    cutoff = context["cutoff"]
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for evidence in context["evidence"]:
        grouped[(evidence["scope"]["scope_id"], evidence["ad"]["ad_id"])].append(evidence)

    candidates: list[dict[str, Any]] = []
    for (scope_id, ad_id), records in grouped.items():
        scope, ad = records[0]["scope"], records[0]["ad"]
        spent = sum(float(item["delivery"]["spend_usd"]) for item in records)

        outcome_rows = []
        secondary_rows = []
        for item in records:
            if item["outcomes"]:
                outcome_rows.append(max(item["outcomes"], key=lambda row: (row["reported_on"], row["report_id"])))
            if item["secondary"]:
                secondary_rows.append(max(item["secondary"], key=lambda row: (row["reported_on"], row["report_id"])))

        have_all_outcomes = len(outcome_rows) == len(records) and all(_settled(row, cutoff) for row in outcome_rows)
        outcome_count = sum(int(row["count"]) for row in outcome_rows if row["count"] is not None)
        if have_all_outcomes:
            primary_status = "confirmed"
            primary_value: float | None = None
        elif outcome_rows and any(row.get("count") is None or not _settled(row, cutoff) for row in outcome_rows):
            primary_status, primary_value = "pending", None
        else:
            primary_status, primary_value = "unavailable", None

        if primary_status == "confirmed":
            objective = request["objective"]
            if objective == "cost_per_outcome":
                primary_value = spent / outcome_count if outcome_count > 0 else None
            elif objective == "max_confirmed_outcomes":
                primary_value = float(outcome_count)
            elif objective == "net_value":
                unit_value = _unit_value(request, ad_id)
                primary_value = (
                    outcome_count * (unit_value - (_float(request.get("incentive_cost_usd")) or 0.0))
                    - spent
                    if unit_value is not None else None
                )
                if unit_value is None:
                    primary_status = "unavailable"
            else:
                raise ValueError(f"Unsupported objective {objective!r} in {request['case_id']}")

        all_secondary = len(secondary_rows) == len(records) and all(
            _secondary_settled(row, cutoff) for row in secondary_rows
        )
        secondary_n = sum(int(row["numerator"]) for row in secondary_rows if row["numerator"] is not None)
        secondary_d = sum(int(row["denominator"]) for row in secondary_rows if row["denominator"] is not None)
        if all_secondary and secondary_d > 0:
            secondary_status = "confirmed"
            secondary_value = secondary_n * 100.0 / secondary_d
            meets_limit: bool | None = _within(
                secondary_value,
                request["secondary_operator"],
                _float(request["secondary_limit_pct"]) or 0.0,
            )
        elif secondary_rows and any(not _secondary_settled(row, cutoff) for row in secondary_rows):
            secondary_status, secondary_value, meets_limit = "pending", None, None
        else:
            secondary_status, secondary_value, meets_limit = "unavailable", None, None

        objective = request["objective"]
        primary = {
            "name": objective,
            "value": _round(primary_value),
            "unit": "outcomes" if objective == "max_confirmed_outcomes" else "USD",
            "status": primary_status,
        }
        secondary = {
            "name": request["secondary_metric"],
            "value": _round(secondary_value),
            "unit": "percent",
            "status": secondary_status,
            "operator": request["secondary_operator"],
            "limit": _float(request["secondary_limit_pct"]),
            "meets_limit": meets_limit,
        }
        if secondary_rows:
            secondary["numerator"] = secondary_n if all_secondary else None
            secondary["denominator"] = secondary_d if all_secondary else None
            secondary["sample_size"] = secondary_d if all_secondary else None
            secondary["wilson_95"] = _wilson_interval(secondary_n, secondary_d) if all_secondary else None

        candidates.append({
            "ad": ad,
            "scope": scope,
            "records": records,
            "spend_usd": spent,
            "qualifying_outcomes": outcome_count if primary_status == "confirmed" else None,
            "primary": primary,
            "secondary": secondary,
            "eligible": scope.get("eligible") == 1,
            "report_ids": [row["report_id"] for row in outcome_rows + secondary_rows],
            "delivery_ids": [item["delivery"]["delivery_id"] for item in records],
        })
    return candidates


def _rank_key(candidate: dict[str, Any], objective: str) -> tuple[float, float, str, str]:
    value = candidate["primary"]["value"]
    if objective == "cost_per_outcome":
        return (0 if value is not None else 1, value if value is not None else math.inf,
                candidate["scope"]["scope_id"], candidate["ad"]["ad_id"])
    return (0 if value is not None else 1, -(value or 0),
            candidate["scope"]["scope_id"], candidate["ad"]["ad_id"])


def _eligible_for_funding(candidate: dict[str, Any], objective: str) -> bool:
    if not candidate["eligible"]:
        return False
    if candidate["primary"]["status"] != "confirmed":
        return False
    if candidate["secondary"]["status"] != "confirmed" or candidate["secondary"]["meets_limit"] is not True:
        return False
    value = candidate["primary"]["value"]
    if value is None:
        return False
    if objective in {"cost_per_outcome", "max_confirmed_outcomes"}:
        return (candidate["qualifying_outcomes"] or 0) > 0
    return value > 0


def _allocate(
    context: dict[str, Any],
    candidates: list[dict[str, Any]],
    candidate_order: list[tuple[str, str]] | None = None,
) -> tuple[list[dict[str, Any]], float]:
    request, cutoff = context["request"], context["cutoff"]
    remaining = _float(request["budget_usd"]) or 0.0
    scope_room = {
        scope["scope_id"]: (
            _float(scope["max_spend_usd"])
            if scope.get("max_spend_usd") is not None else math.inf
        )
        for scope in context["scopes"]
        if scope.get("eligible") == 1
    }
    allocations: list[dict[str, Any]] = []
    fundable = [
        candidate for candidate in candidates
        if _eligible_for_funding(candidate, request["objective"])
    ]
    if candidate_order is None:
        candidates = sorted(fundable, key=lambda candidate: _rank_key(candidate, request["objective"]))
    else:
        order = {key: position for position, key in enumerate(candidate_order)}
        candidates = sorted(
            (candidate for candidate in fundable
             if (candidate["scope"]["scope_id"], candidate["ad"]["ad_id"]) in order),
            key=lambda candidate: order[(candidate["scope"]["scope_id"], candidate["ad"]["ad_id"])],
        )
    for candidate in candidates:
        if remaining <= 0:
            break
        scope, ad = candidate["scope"], candidate["ad"]
        room = scope_room.get(scope["scope_id"], 0.0)
        limit = context["dataset"].latest_limit(scope["scope_id"], ad["ad_id"], cutoff)
        if limit:
            if limit.get("max_spend_usd") is not None:
                room = min(room, float(limit["max_spend_usd"]))
            capacity = limit.get("remaining_capacity")
            if capacity is not None:
                outcome_count = candidate["qualifying_outcomes"]
                unit_cost = (
                    candidate["spend_usd"] / outcome_count
                    if outcome_count else None
                )
                if unit_cost is not None:
                    room = min(room, int(capacity) * unit_cost)
                elif int(capacity) == 0:
                    room = 0.0
        amount = min(remaining, room)
        if amount <= 0:
            continue
        allocations.append({
            "ad_variant_id": ad["ad_id"],
            "scope": {"scope_id": scope["scope_id"]},
            "allocation_usd": _round(amount),
        })
        remaining -= amount
        if math.isfinite(scope_room[scope["scope_id"]]):
            scope_room[scope["scope_id"]] = max(0.0, scope_room[scope["scope_id"]] - amount)
    return allocations, _round(max(remaining, 0.0)) or 0.0


def _evidence_refs(context: dict[str, Any], candidates: list[dict[str, Any]]) -> list[dict[str, str]]:
    refs: dict[str, str] = {}
    refs[context["request"]["case_id"]] = "Request budget, objective, cutoff, event definition, and secondary limit."
    for candidate in candidates:
        scope, ad = candidate["scope"], candidate["ad"]
        refs[scope["scope_id"]] = (
            f"{scope['region'] or scope['country']} scope; eligibility={scope['eligible']}; "
            f"spend cap={scope['max_spend_usd']}."
        )
        refs[ad["ad_id"]] = f"Ad catalog copy/CTA and creative asset reference for {ad['brand']}."
        for item in candidate["records"]:
            delivery = item["delivery"]
            refs[delivery["delivery_id"]] = (
                f"{ad['ad_id']} delivery in {scope['region'] or scope['country']} on "
                f"{delivery['delivery_date']}; spend ${delivery['spend_usd']:.2f}."
            )
            for report in item["outcomes"] + item["secondary"]:
                refs[report["report_id"]] = (
                    f"{report.get('event', report.get('metric'))} report for {delivery['delivery_id']}; "
                    f"published {report['reported_on']}."
                )
    for record in context["evidence"]:
        for segment in record["segments"]:
            refs[segment["segment_report_id"]] = (
                f"Video segment {segment['segment_start_ms']}–{segment['segment_end_ms']} ms "
                f"engagement data for {record['delivery']['delivery_id']}."
            )
    return [{"source_id": key, "detail": detail} for key, detail in sorted(refs.items())]


def _comparisons(context: dict[str, Any]) -> list[dict[str, Any]]:
    by_comparison: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for evidence in context["evidence"]:
        for row in evidence["tests"]:
            by_comparison[row["comparison_id"]].append({**row, "evidence": evidence})
    result: list[dict[str, Any]] = []
    for comparison_id, rows in sorted(by_comparison.items()):
        by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            by_arm[row["arm_id"]].append(row)
        if len(by_arm) < 2:
            continue
        arm_details: list[str] = []
        for arm_id, arm_rows in sorted(by_arm.items()):
            spend = sum(float(row["evidence"]["delivery"]["spend_usd"]) for row in arm_rows)
            outcomes = 0
            outcome_complete = True
            secondary_n = secondary_d = 0
            secondary_complete = True
            for row in arm_rows:
                evidence = row["evidence"]
                outcome_rows = evidence["outcomes"]
                outcome = max(outcome_rows, key=lambda item: (item["reported_on"], item["report_id"])) if outcome_rows else None
                if outcome is None or not _settled(outcome, context["cutoff"]):
                    outcome_complete = False
                else:
                    outcomes += int(outcome["count"])
                secondary_rows = evidence["secondary"]
                secondary = max(secondary_rows, key=lambda item: (item["reported_on"], item["report_id"])) if secondary_rows else None
                if secondary is None or not _secondary_settled(secondary, context["cutoff"]):
                    secondary_complete = False
                else:
                    secondary_n += int(secondary["numerator"])
                    secondary_d += int(secondary["denominator"])
            cpo = spend / outcomes if outcome_complete and outcomes else None
            detail = (
                f"{arm_id}: spend ${spend:.2f}, qualifying outcomes "
                f"{outcomes if outcome_complete else 'pending'}, "
                f"cost/outcome ${cpo:.2f}" if cpo is not None else
                f"{arm_id}: spend ${spend:.2f}, qualifying outcomes "
                f"{outcomes if outcome_complete else 'pending'}, cost/outcome unavailable"
            )
            if secondary_complete and secondary_d:
                rate = secondary_n * 100 / secondary_d
                detail += f", {context['request']['secondary_metric']} {rate:.2f}% ({secondary_n}/{secondary_d})"
            arm_details.append(detail)
        first = rows[0]
        result.append({
            "status": "analyzed",
            "comparison_id": comparison_id,
            "arms": sorted(by_arm),
            "varied": [first["changed_element"]],
            "held_fixed": [first["held_fixed"]],
            "finding": " ".join(arm_details),
        })
    return result


def _creative_recommendations(context: dict[str, Any], candidates: list[dict[str, Any]],
                              allocations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    request = context["request"]
    ask = request["question"].lower()
    chosen = {
        (allocation["scope"]["scope_id"], allocation["ad_variant_id"])
        for allocation in allocations
    }
    recommendations: list[dict[str, Any]] = []
    for candidate in candidates:
        key = (candidate["scope"]["scope_id"], candidate["ad"]["ad_id"])
        if key not in chosen:
            continue
        ad = candidate["ad"]
        creative_line = ad.get("ad_copy") or ""
        if ad.get("cta"):
            creative_line = f"{creative_line} [CTA: {ad['cta']}]".strip()
        if creative_line:
            recommendations.append({
                "ad_variant_id": ad["ad_id"],
                "element": "approved copy and CTA",
                "proposed_change": f"Retain the cataloged message: {creative_line}",
                "reference": f"ad catalog record {ad['ad_id']}",
            })

    explicit_test = any(term in ask for term in (
        "propose a test", "follow-up test", "opening", "creative edit",
        "test the", "what to test", "copy experiment", "testable sentence",
        "specify a follow-up", "propose an approved",
    ))
    if explicit_test:
        allocated_keys = {
            (allocation["scope"]["scope_id"], allocation["ad_variant_id"])
            for allocation in allocations
        }
        candidate = next((item for item in candidates
                          if (item["scope"]["scope_id"], item["ad"]["ad_id"]) in allocated_keys), None)
        if candidate is None:
            eligible = [item for item in candidates if _eligible_for_funding(item, request["objective"])]
            if eligible:
                candidate = sorted(
                    eligible, key=lambda item: _rank_key(item, request["objective"])
                )[0]
        if candidate:
            relevant_segments = [
                (record["delivery"], segment)
                for record in candidate["records"]
                for segment in record["segments"]
            ]
            if relevant_segments:
                _, segment = max(
                    relevant_segments,
                    key=lambda pair: (
                        (pair[1]["cta_clicks"] or 0) / pair[1]["playbacks_at_start"]
                        if pair[1]["playbacks_at_start"] else -1
                    ),
                )
                start, end = segment["segment_start_ms"], segment["segment_end_ms"]
                timestamp = (
                    f"{start // 60000:02d}:{(start // 1000) % 60:02d}–"
                    f"{end // 60000:02d}:{(end // 1000) % 60:02d}"
                )
                recommendations.append({
                    "ad_variant_id": candidate["ad"]["ad_id"],
                    "element": "video opening",
                    "proposed_change": (
                        "Test leading with the existing segment shown at this timestamp; "
                        "verify the scene and copy in the linked asset before production."
                    ),
                    "reference": timestamp,
                    "source_id": segment["segment_report_id"],
                })
    return recommendations


def _proposed_comparisons(context: dict[str, Any], candidates: list[dict[str, Any]],
                          allocations: list[dict[str, Any]], unallocated: float) -> list[dict[str, Any]]:
    question = context["request"]["question"]
    lowered = question.lower()
    asks_test = any(term in lowered for term in (
        "propose a test", "follow-up test", "testable sentence", "specify a follow-up",
        "propose an approved", "test the", "copy experiment", "isolate the",
    )) or bool(re.search(
        r"\b(?:propose|recommend|design|what)\b.{0,60}\b(?:a/b\s+)?(?:test|comparison|experiment)\b",
        lowered,
    ))
    if not asks_test:
        return []
    allocated_keys = {
        (allocation["scope"]["scope_id"], allocation["ad_variant_id"])
        for allocation in allocations
    }
    candidate = next((item for item in candidates
                      if (item["scope"]["scope_id"], item["ad"]["ad_id"]) in allocated_keys), None)
    if candidate is None:
        eligible = [item for item in candidates if _eligible_for_funding(item, context["request"]["objective"])]
        if eligible:
            candidate = sorted(eligible, key=lambda item: _rank_key(item, context["request"]["objective"]))[0]
    if candidate is None:
        return []

    varied = next(
        (element for keyword, element in (
            ("size cue", "earlier size cue"),
            ("opening", "opening scene"),
            ("delivery message", "approved delivery-message copy"),
            ("verification", "verification sentence"),
            ("framing", "product framing"),
            ("copy", "one approved copy line"),
            ("language", "ad-copy language"),
        ) if keyword in lowered),
        "one creative element identified in the request",
    )
    arm_a = f"Current approved creative ({candidate['ad']['ad_id']})"
    arm_b = f"Matched creative changing only {varied}"
    scope = candidate["scope"]
    held_fixed = [
        f"eligible audience in {scope['region'] or scope['country']}",
        scope["platform"],
        scope["channel"],
        "offer",
        "delivery dates",
        "spend per arm",
    ]
    primary_metric = context["request"]["objective"].replace("_", " ")
    secondary_metric = context["request"]["secondary_metric"]
    decision_rule = (
        f"Switch only if the confirmed {primary_metric} improves and "
        f"{secondary_metric} meets {context['request']['secondary_operator']} "
        f"{context['request']['secondary_limit_pct']}% after both arms settle."
    )
    comparison: dict[str, Any] = {
        "status": "proposed",
        "comparison_id": None,
        "arms": [arm_a, arm_b],
        "varied": [varied],
        "held_fixed": held_fixed,
        "decision_rule": decision_rule,
    }
    comparison["available_for_test_usd"] = _round(unallocated)
    per_arm_patterns = (
        re.compile(
            r"\$\s*(\d+(?:\.\d+)?)\s*(?:of\s+[^.;,$]{1,40}?\s+)?per[- ]arm\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\$\s*(\d+(?:\.\d+)?)[^.;,$]{0,24}\beach arm\b",
            re.IGNORECASE,
        ),
    )
    per_arm_matches = {
        (match.start(), match.end()): float(match.group(1))
        for pattern in per_arm_patterns
        for match in pattern.finditer(question)
    }
    if len(per_arm_matches) == 1:
        per_arm_cost = next(iter(per_arm_matches.values()))
        one_time_fee_patterns = (
            re.compile(
                r"\bone[- ]time\b[^.;$]{0,40}\$\s*(\d+(?:\.\d+)?)[^.;$]{0,30}\b[\w-]*fee\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\$\s*(\d+(?:\.\d+)?)[^.;$]{0,30}\bone[- ]time\b[^.;$]{0,30}\b[\w-]*fee\b",
                re.IGNORECASE,
            ),
        )
        fee_matches = {
            (match.start(), match.end()): float(match.group(1))
            for pattern in one_time_fee_patterns
            for match in pattern.finditer(question)
        }
        estimated = len(comparison["arms"]) * per_arm_cost + sum(fee_matches.values())
        comparison.update({
            "estimated_cost_usd": _round(estimated),
            "fits_budget": estimated <= unallocated,
            "sample_size": "Not specified in the request.",
        })
    if context["request"].get("decision_deadline") and any(term in lowered for term in (
        "review date", "result by", "results by", "deadline", "settle in time",
    )):
        comparison["fits_deadline"] = None
    return [comparison]


def _rationale(request: dict[str, str], candidates: list[dict[str, Any]],
               allocations: list[dict[str, Any]], unallocated: float) -> str:
    objective = request["objective"].replace("_", " ")
    if allocations:
        booked = ", ".join(
            f"{item['ad_variant_id']} in "
            f"{next((c['scope']['region'] for c in candidates if c['scope']['scope_id'] == item['scope']['scope_id']), item['scope']['scope_id'])} "
            f"(${item['allocation_usd']:.2f})"
            for item in allocations
        )
        message = f"Allocate to {booked}, ranking settled qualifying {objective} evidence and requiring the secondary limit to pass."
    else:
        message = "No placement has both settled primary evidence and a confirmed passing secondary metric; do not infer performance from clicks."
    if unallocated > 0:
        message += f" Leave ${unallocated:.2f} unallocated because eligible, verified capacity is insufficient."
    return message


def build_plan(
    context: dict[str, Any],
    dataset: Any,
    candidate_order: list[tuple[str, str]] | None = None,
    rationale: str | None = None,
) -> dict[str, Any]:
    context["dataset"] = dataset
    candidates = _candidate_metrics(context)
    allocations, unallocated = _allocate(context, candidates, candidate_order)
    metrics = [
        {
            "ad_variant_id": candidate["ad"]["ad_id"],
            "scope": {"scope_id": candidate["scope"]["scope_id"]},
            "spend_usd": _round(candidate["spend_usd"]),
            "qualifying_outcomes": candidate["qualifying_outcomes"],
            "primary": candidate["primary"],
            "secondary": candidate["secondary"],
            "eligible": candidate["eligible"],
        }
        for candidate in candidates
    ]
    return {
        "case_id": context["request"]["case_id"],
        "allocations_json": allocations,
        "unallocated_budget_usd": unallocated,
        "decision_metrics_json": metrics,
        "creative_recommendations_json": _creative_recommendations(context, candidates, allocations),
        "comparisons_json": _comparisons(context) + _proposed_comparisons(
            context, candidates, allocations, unallocated
        ),
        "evidence_refs_json": _evidence_refs(context, candidates),
        "rationale": rationale or _rationale(context["request"], candidates, allocations, unallocated),
        "_candidate_data": candidates,
    }