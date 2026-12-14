"""Generate the challenge output from read-only kickoff evidence."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Any

from agent import CampaignAgent
from data import Dataset, JSON_COLUMNS, OUTPUT_COLUMNS, to_json
from llm import GeminiCompatibleClient, LLMConfigurationError


ROOT = Path(__file__).resolve().parents[1]
EVALUATION_DIR = ROOT / "code" / "evaluation"


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Challenge checkout root.")
    parser.add_argument("--output", type=Path, default=ROOT / "output.csv", help="Output CSV path.")
    parser.add_argument(
        "--no-llm", action="store_true",
        help="Use the deterministic local baseline; this is not an LLM-backed submission run.",
    )
    parser.add_argument(
        "--vision", action="store_true",
        help="Inspect selected local images; requires GEMINI_VISION_MODEL and GEMINI_API_KEY.",
    )
    parser.add_argument("--resume", action="store_true",
                        help="Continue from valid rows already present in --output.")
    parser.add_argument("--log-level", default="INFO",
                        choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    return parser.parse_args()


def _load_existing(path: Path, expected_ids: set[str]) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != OUTPUT_COLUMNS:
            raise ValueError(f"Cannot resume: {path} has an unexpected CSV header.")
        rows: dict[str, dict[str, str]] = {}
        for row in reader:
            case_id = row["case_id"]
            if case_id not in expected_ids or case_id in rows:
                raise ValueError(f"Cannot resume: unexpected or duplicate case_id {case_id!r}.")
            for column in JSON_COLUMNS:
                value = json.loads(row[column])
                if not isinstance(value, list):
                    raise ValueError(f"Cannot resume: {column} for {case_id} is not a JSON array.")
            rows[case_id] = row
        return rows


def _row(plan: dict[str, Any]) -> dict[str, str]:
    return {
        "case_id": plan["case_id"],
        "allocations_json": to_json(plan["allocations_json"]),
        "unallocated_budget_usd": f"{float(plan['unallocated_budget_usd']):.2f}",
        "decision_metrics_json": to_json(plan["decision_metrics_json"]),
        "creative_recommendations_json": to_json(plan["creative_recommendations_json"]),
        "comparisons_json": to_json(plan["comparisons_json"]),
        "evidence_refs_json": to_json(plan["evidence_refs_json"]),
        "rationale": plan["rationale"],
    }


def _save_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _write_usage(path: Path, usage: dict[str, Any], run_mode: str, request_count: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "run_mode": run_mode,
        "request_count": request_count,
        "models": usage,
    }, indent=2), encoding="utf-8")


def run() -> int:
    args = _arguments()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    root = args.root.resolve()
    dataset = Dataset.load(root)
    llm = None
    if not args.no_llm:
        try:
            llm = GeminiCompatibleClient()
        except LLMConfigurationError as error:
            logging.error("%s", error)
            return 2
    if args.vision and llm is None:
        logging.error("--vision requires an LLM-backed run and configured credentials.")
        return 2
    if args.vision and not llm.vision_model:
        logging.error("--vision requires GEMINI_VISION_MODEL.")
        return 2

    expected_ids = {request["case_id"] for request in dataset.requests}
    existing = _load_existing(args.output, expected_ids) if args.resume else {}
    output_rows = {case_id: row for case_id, row in existing.items()}
    agent = CampaignAgent(dataset, llm=llm, inspect_creatives=args.vision)
    trace_path = EVALUATION_DIR / "scored_agent_traces.jsonl"
    if not args.resume:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_path.write_text("", encoding="utf-8")

    for index, request in enumerate(dataset.requests, start=1):
        if request["case_id"] in output_rows:
            continue
        try:
            plan, trace = agent.run_case(request)
        except Exception:
            logging.exception("Failed while processing %s; completed rows remain resumable.", request["case_id"])
            _save_csv(args.output, [
                output_rows[item["case_id"]]
                for item in dataset.requests if item["case_id"] in output_rows
            ])
            if llm:
                _write_usage(EVALUATION_DIR / "usage.json", llm.usage, "gemini-openai-compatible", len(output_rows))
            return 1
        output_rows[request["case_id"]] = _row(plan)
        with trace_path.open("a", encoding="utf-8", newline="\n") as trace_stream:
            trace_stream.write(json.dumps(trace, ensure_ascii=False, separators=(",", ":")) + "\n")
        _save_csv(args.output, [
            output_rows[item["case_id"]]
            for item in dataset.requests if item["case_id"] in output_rows
        ])
        logging.info("Processed %s (%d/%d)", request["case_id"], index, len(dataset.requests))

    ordered_rows = [output_rows[request["case_id"]] for request in dataset.requests]
    _save_csv(args.output, ordered_rows)
    usage = llm.usage if llm else {}
    _write_usage(
        EVALUATION_DIR / "usage.json",
        usage,
        "gemini-openai-compatible" if llm else "deterministic-local-baseline",
        len(dataset.requests),
    )
    logging.info("Wrote %d plans to %s", len(ordered_rows), args.output)
    if llm is None:
        logging.warning(
            "This is a deterministic baseline run, not the LLM-backed submission run. "
            "Configure GEMINI_API_KEY and GEMINI_MODEL, then rerun without --no-llm."
        )
    return 0


if __name__ == "__main__":
    sys.exit(run())