"""Four-stage orchestration: retrieval, analysis, decision, and validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from planner import _candidate_metrics, _eligible_for_funding, build_plan


class CampaignAgent:
    def __init__(self, dataset: Any, llm: Any = None, inspect_creatives: bool = False) -> None:
        self.dataset = dataset
        self.llm = llm
        self.inspect_creatives = inspect_creatives
        self.image_cache: dict[str, str] = {}

    def run_case(self, request: dict[str, str]) -> tuple[dict[str, Any], dict[str, Any]]:
        context = self.retrieve(request)
        candidates = self.analyze(context)
        priority: list[tuple[str, str]] | None = None
        contextual_note = ""
        if self.llm:
            priority, contextual_note = self.decide(request, context, candidates)
        plan = build_plan(context, self.dataset, candidate_order=priority)
        if contextual_note:
            plan["rationale"] = f"{plan['rationale']} Request-specific assessment: {contextual_note}"
        if self.inspect_creatives and self.llm:
            self.inspect_selected_creatives(plan)
        self.validate(request, plan, candidates)
        trace = {
            "case_id": request["case_id"],
            "stages": ["retrieval", "analysis", "decision", "validation"],
            "as_of": request["as_of"],
            "scope_ids_retrieved": [scope["scope_id"] for scope in context["scopes"]],
            "delivery_ids_retrieved": [
                item["delivery"]["delivery_id"] for item in context["evidence"]
            ],
            "report_ids_retrieved": sorted({
                row["report_id"]
                for item in context["evidence"]
                for row in item["outcomes"] + item["secondary"]
            }),
            "candidate_count": len(candidates),
            "fundable_candidate_count": sum(
                _eligible_for_funding(candidate, request["objective"])
                for candidate in candidates
            ),
            "model_backed_decision": self.llm is not None,
            "allocations": plan["allocations_json"],
        }
        return plan, trace

    def retrieve(self, request: dict[str, str]) -> dict[str, Any]:
        if request["campaign_id"] not in self.dataset.briefs:
            raise ValueError(f"No campaign brief for {request['campaign_id']} ({request['case_id']}).")
        context = self.dataset.request_context(request)
        if context["request"]["case_id"] != request["case_id"]:
            raise RuntimeError("Evidence retrieval returned a mismatched case.")
        return context

    @staticmethod
    def analyze(context: dict[str, Any]) -> list[dict[str, Any]]:
        return _candidate_metrics(context)

    def decide(self, request: dict[str, str], context: dict[str, Any],
               candidates: list[dict[str, Any]]) -> tuple[list[tuple[str, str]], str]:
        return self.llm.rank_candidates(request, context["brief"], candidates)

    def inspect_selected_creatives(self, plan: dict[str, Any]) -> None:
        selected = {item["ad_variant_id"] for item in plan["allocations_json"]}
        recommendations: dict[str, dict[str, Any]] = {}
        for item in plan["creative_recommendations_json"]:
            if item.get("ad_variant_id"):
                recommendations[item["ad_variant_id"]] = item
        for ad_id in selected:
            ad = self.dataset.ads[ad_id]
            asset = next(
                (path for path in ad.get("media_paths", []) if Path(path).suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}),
                None,
            )
            if asset is None:
                continue
            if asset not in self.image_cache:
                self.image_cache[asset] = self.llm.inspect_image(self.dataset.root / "dataset" / asset)
            observation = self.image_cache[asset]
            target = recommendations.get(ad_id)
            if target is None:
                target = {"ad_variant_id": ad_id, "element": "image"}
                plan["creative_recommendations_json"].append(target)
                recommendations[ad_id] = target
            target["visual_observation"] = observation
            target["asset_path"] = asset

    @staticmethod
    def validate(request: dict[str, str], plan: dict[str, Any],
                 candidates: list[dict[str, Any]]) -> None:
        if plan["case_id"] != request["case_id"]:
            raise ValueError("Plan case_id does not match the request.")
        budget = float(request["budget_usd"])
        allocated = sum(float(item["allocation_usd"]) for item in plan["allocations_json"])
        if allocated < -0.01 or allocated > budget + 0.01:
            raise ValueError(f"Allocation exceeds budget for {request['case_id']}.")
        if abs(allocated + float(plan["unallocated_budget_usd"]) - budget) > 0.02:
            raise ValueError(f"Allocation does not reconcile to budget for {request['case_id']}.")
        candidate_keys = {
            (item["scope"]["scope_id"], item["ad"]["ad_id"])
            for item in candidates
            if _eligible_for_funding(item, request["objective"])
        }
        for item in plan["allocations_json"]:
            key = (item["scope"]["scope_id"], item["ad_variant_id"])
            if key not in candidate_keys:
                raise ValueError(f"Allocation lacks eligible, settled evidence: {key!r}.")
        for field in (
            "allocations_json", "decision_metrics_json", "creative_recommendations_json",
            "comparisons_json", "evidence_refs_json",
        ):
            if not isinstance(plan[field], list):
                raise TypeError(f"{field} must be an array.")
