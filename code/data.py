"""Read-only loaders and evidence retrieval for the campaign decision dataset."""

from __future__ import annotations

import csv
import json
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterable


OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]
JSON_COLUMNS = OUTPUT_COLUMNS[1:2] + OUTPUT_COLUMNS[3:7]
SQLITE_TABLES = {
    "ads": ("ads.sqlite", "ads"),
    "scopes": ("case_scopes.sqlite", "case_scopes"),
    "deliveries": ("delivery_report.sqlite", "delivery_report"),
    "outcomes": ("outcome_reports.sqlite", "outcome_reports"),
    "secondary": ("secondary_reports.sqlite", "secondary_reports"),
    "limits": ("ad_limits.sqlite", "ad_limits"),
    "tests": ("ab_tests.sqlite", "ab_tests"),
    "segments": ("video_segment_metrics.sqlite", "video_segment_metrics"),
}


def _read_sqlite(path: Path, table: str) -> list[dict[str, Any]]:
    uri = path.resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        connection.row_factory = sqlite3.Row
        return [dict(row) for row in connection.execute(f'SELECT * FROM "{table}"')]


def load_requests(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_briefs(directory: Path) -> dict[str, str]:
    briefs: dict[str, str] = {}
    for path in sorted(directory.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for line in text.splitlines():
            if line.startswith("- **Campaign ID**"):
                campaign_id = line.split("`")[1]
                briefs[campaign_id] = text
                break
    return briefs


def _media_paths(raw: str | None) -> list[str]:
    return [line.strip().replace("\\", "/") for line in (raw or "").splitlines() if line.strip()]


@dataclass
class Dataset:
    root: Path
    requests: list[dict[str, str]]
    briefs: dict[str, str]
    ads: dict[str, dict[str, Any]]
    scopes: dict[str, dict[str, Any]]
    scopes_by_case: dict[str, list[dict[str, Any]]]
    deliveries: list[dict[str, Any]]
    deliveries_by_scope: dict[str, list[dict[str, Any]]]
    outcomes_by_delivery: dict[str, list[dict[str, Any]]]
    secondary_by_delivery: dict[str, list[dict[str, Any]]]
    limits_by_scope_ad: dict[tuple[str, str], list[dict[str, Any]]]
    tests_by_delivery: dict[str, list[dict[str, Any]]]
    segments_by_delivery: dict[str, list[dict[str, Any]]]
    assets: set[str]

    @classmethod
    def load(cls, root: Path) -> "Dataset":
        dataset_dir = root / "dataset"
        request_path = dataset_dir / "marketing_requests.csv"
        if not request_path.is_file():
            raise FileNotFoundError(f"Required scored requests are missing: {request_path}")
        raw_tables = {
            key: _read_sqlite(dataset_dir / filename, table)
            for key, (filename, table) in SQLITE_TABLES.items()
        }

        ads = {row["ad_id"]: {**row, "media_paths": _media_paths(row.get("media_path"))}
               for row in raw_tables["ads"]}
        scopes = {row["scope_id"]: row for row in raw_tables["scopes"]}
        scopes_by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in raw_tables["scopes"]:
            if row["case_id"]:
                scopes_by_case[row["case_id"]].append(row)

        deliveries_by_scope: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in raw_tables["deliveries"]:
            deliveries_by_scope[row["scope_id"]].append(row)

        outcomes_by_delivery = _index(raw_tables["outcomes"], "delivery_id")
        secondary_by_delivery = _index(raw_tables["secondary"], "delivery_id")
        tests_by_delivery = _index(raw_tables["tests"], "delivery_id")
        segments_by_delivery = _index(raw_tables["segments"], "delivery_id")
        limits_by_scope_ad: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in raw_tables["limits"]:
            limits_by_scope_ad[(row["scope_id"], row["ad_id"])].append(row)

        asset_root = dataset_dir / "media"
        assets = {
            path.relative_to(dataset_dir).as_posix()
            for path in asset_root.rglob("*")
            if path.is_file()
        }
        missing_assets = sorted(
            asset
            for ad in ads.values()
            for asset in ad["media_paths"]
            if asset not in assets
        )
        if missing_assets:
            raise FileNotFoundError(f"Ad catalog references missing creative assets: {missing_assets[:5]}")

        return cls(
            root=root,
            requests=load_requests(request_path),
            briefs=load_briefs(dataset_dir / "campaign_briefs"),
            ads=ads,
            scopes=scopes,
            scopes_by_case=dict(scopes_by_case),
            deliveries=raw_tables["deliveries"],
            deliveries_by_scope=dict(deliveries_by_scope),
            outcomes_by_delivery=outcomes_by_delivery,
            secondary_by_delivery=secondary_by_delivery,
            limits_by_scope_ad=dict(limits_by_scope_ad),
            tests_by_delivery=tests_by_delivery,
            segments_by_delivery=segments_by_delivery,
            assets=assets,
        )

    def request_context(self, request: dict[str, str]) -> dict[str, Any]:
        """Return only request-linked campaign evidence, preserving raw report states."""
        cutoff = _parse_date(request["as_of"])
        campaign_id = request["campaign_id"]
        case_scopes = self.scopes_by_case.get(request["case_id"], [])
        scoped_evidence: list[dict[str, Any]] = []
        for scope in case_scopes:
            for delivery in self.deliveries_by_scope.get(scope["scope_id"], []):
                ad = self.ads.get(delivery["ad_id"])
                if not ad or ad["campaign_id"] != campaign_id:
                    continue
                if _parse_date(delivery["delivery_date"]) > cutoff:
                    continue
                outcomes = [
                    row for row in self.outcomes_by_delivery.get(delivery["delivery_id"], [])
                    if row["event"] == request["success_event"]
                    and _parse_date(row["reported_on"]) <= cutoff
                ]
                secondary = [
                    row for row in self.secondary_by_delivery.get(delivery["delivery_id"], [])
                    if row["metric"] == request["secondary_metric"]
                    and _parse_date(row["reported_on"]) <= cutoff
                ]
                visible_tests = [
                    row for row in self.tests_by_delivery.get(delivery["delivery_id"], [])
                    if _parse_date(row["reported_on"]) <= cutoff
                ]
                segments = [
                    row for row in self.segments_by_delivery.get(delivery["delivery_id"], [])
                    if _parse_date(row["reported_on"]) <= cutoff
                ]
                scoped_evidence.append({
                    "scope": scope,
                    "delivery": delivery,
                    "ad": ad,
                    "outcomes": outcomes,
                    "secondary": secondary,
                    "tests": visible_tests,
                    "segments": segments,
                })

        visible_limits = {
            key: [
                row for row in rows
                if _parse_date(row["effective_on"]) <= cutoff
                and _parse_date(row["reported_on"]) <= cutoff
            ]
            for key, rows in self.limits_by_scope_ad.items()
        }
        visible_limits = {key: values for key, values in visible_limits.items() if values}
        return {
            "request": request,
            "brief": self.briefs.get(campaign_id),
            "scopes": case_scopes,
            "evidence": scoped_evidence,
            "limits": visible_limits,
            "cutoff": cutoff,
        }

    def latest_outcome(self, evidence: dict[str, Any]) -> dict[str, Any] | None:
        rows = evidence["outcomes"]
        return max(rows, key=lambda row: (row["reported_on"], row["report_id"])) if rows else None

    def latest_secondary(self, evidence: dict[str, Any]) -> dict[str, Any] | None:
        rows = evidence["secondary"]
        return max(rows, key=lambda row: (row["reported_on"], row["report_id"])) if rows else None

    def latest_limit(self, scope_id: str, ad_id: str, cutoff: date) -> dict[str, Any] | None:
        rows = [
            row for row in self.limits_by_scope_ad.get((scope_id, ad_id), [])
            if _parse_date(row["effective_on"]) <= cutoff
            and _parse_date(row["reported_on"]) <= cutoff
        ]
        return max(rows, key=lambda row: (row["effective_on"], row["reported_on"], row["limit_id"])) if rows else None


def _index(rows: Iterable[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    index: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        index[row[key]].append(row)
    return dict(index)


def _parse_date(value: str) -> date:
    return date.fromisoformat(value)


def to_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
