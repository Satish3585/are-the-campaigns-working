"""Optional Gemini OpenAI-compatible reasoning and image inspection client."""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"


class LLMConfigurationError(RuntimeError):
    pass


class GeminiCompatibleClient:
    def __init__(self) -> None:
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not self.api_key:
            raise LLMConfigurationError(
                "GEMINI_API_KEY is not configured. Set it before a model-backed run, "
                "or pass --no-llm to explicitly run the deterministic local baseline."
            )
        self.base_url = GEMINI_BASE_URL
        self.model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
        if not self.model:
            raise LLMConfigurationError("GEMINI_MODEL must not be empty.")
        self.vision_model = os.getenv("GEMINI_VISION_MODEL", "").strip()
        self.input_rate = _rate("GEMINI_INPUT_USD_PER_1M")
        self.output_rate = _rate("GEMINI_OUTPUT_USD_PER_1M")
        self.usage: dict[str, dict[str, float | int]] = {}

    def _record_usage(self, model: str, usage: dict[str, Any] | None) -> None:
        if not usage or "prompt_tokens" not in usage or "completion_tokens" not in usage:
            raise RuntimeError("LLM response omitted token usage; refusing to publish an incomplete usage report.")
        entry = self.usage.setdefault(model, {"calls": 0, "input_tokens": 0, "output_tokens": 0})
        entry["calls"] += 1
        entry["input_tokens"] += int(usage["prompt_tokens"])
        entry["output_tokens"] += int(usage["completion_tokens"])

    def _post(self, payload: dict[str, Any], model: str) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:1000]
            raise RuntimeError(f"LLM request failed with HTTP {error.code}: {detail}") from error
        except urllib.error.URLError as error:
            raise RuntimeError(f"LLM request failed: {error.reason}") from error
        self._record_usage(model, body.get("usage"))
        return body

    def rank_candidates(self, request: dict[str, str], brief: str,
                        candidates: list[dict[str, Any]]) -> tuple[list[tuple[str, str]], str]:
        candidate_data = [{
            "ad_id": candidate["ad"]["ad_id"],
            "scope_id": candidate["scope"]["scope_id"],
            "region": candidate["scope"]["region"],
            "eligible": candidate["eligible"],
            "primary": candidate["primary"],
            "secondary": candidate["secondary"],
            "historical_spend_usd": round(candidate["spend_usd"], 2),
            "qualifying_outcomes": candidate["qualifying_outcomes"],
            "copy": candidate["ad"].get("ad_copy"),
            "cta": candidate["ad"].get("cta"),
            "media_paths": candidate["ad"].get("media_paths", []),
        } for candidate in candidates]
        system = (
            "You are the contextual reasoning stage of a marketing allocation agent. "
            "Use only the supplied request, brief, and candidate evidence. Do not invent data. "
            "Only rank candidates with eligible=true, primary.status=confirmed, "
            "secondary.status=confirmed, and secondary.meets_limit=true. "
            "Return JSON with keys priority (ordered objects with ad_id and scope_id) and context_note "
            "(one short sentence explaining the user-specific constraint; do not include numbers, dates, "
            "IDs, or claims not explicit in the supplied evidence). If no candidates qualify, use an empty priority."
        )
        payload = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps({
                    "request": request,
                    "campaign_brief": brief,
                    "candidate_evidence": candidate_data,
                }, ensure_ascii=False)},
            ],
        }
        response = self._post(payload, self.model)
        try:
            result = json.loads(response["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
            raise RuntimeError("LLM returned an invalid decision JSON response.") from error
        raw_priority = result.get("priority")
        if not isinstance(raw_priority, list):
            raise RuntimeError("LLM response must include a priority list.")
        valid = {
            (candidate["scope"]["scope_id"], candidate["ad"]["ad_id"])
            for candidate in candidates
            if candidate["eligible"]
            and candidate["primary"]["status"] == "confirmed"
            and candidate["secondary"]["status"] == "confirmed"
            and candidate["secondary"]["meets_limit"] is True
        }
        priority: list[tuple[str, str]] = []
        for item in raw_priority:
            if not isinstance(item, dict):
                raise RuntimeError("LLM candidate priorities must be objects.")
            key = (item.get("scope_id"), item.get("ad_id"))
            if key not in valid:
                raise RuntimeError(f"LLM selected a candidate outside validated evidence: {key!r}")
            if key in priority:
                raise RuntimeError(f"LLM returned a duplicate candidate priority: {key!r}")
            priority.append(key)
        note = result.get("context_note", "")
        if not isinstance(note, str) or any(char.isdigit() for char in note) or "$" in note:
            raise RuntimeError("LLM context_note must be plain text without unsupported numeric claims.")
        return priority, note.strip()

    def inspect_image(self, image_path: Path) -> str:
        if not self.vision_model:
            raise LLMConfigurationError("GEMINI_VISION_MODEL is not configured; image inspection is unavailable.")
        mime, _ = mimetypes.guess_type(image_path.name)
        if not mime or not mime.startswith("image/"):
            raise ValueError(f"Vision inspection supports local image files only: {image_path}")
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        response = self._post({
            "model": self.vision_model,
            "temperature": 0,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": (
                        "Describe only directly visible creative details relevant to a marketing ad. "
                        "Do not infer performance or audience response."
                    )},
                    {"type": "image_url", "image_url": {
                        "url": f"data:{mime};base64,{encoded}",
                        "detail": "high",
                    }},
                ],
            }],
        }, self.vision_model)
        try:
            return response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise RuntimeError("Vision model returned an invalid response.") from error


def _rate(name: str) -> float:
    raw = os.getenv(name, "")
    try:
        value = float(raw) if raw else 0.0
    except ValueError as error:
        raise LLMConfigurationError(f"{name} must be a non-negative number.") from error
    if value < 0:
        raise LLMConfigurationError(f"{name} must be a non-negative number.")
    return value
