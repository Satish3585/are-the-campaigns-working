import json
import os
import unittest
from unittest.mock import patch

from llm import GEMINI_BASE_URL, GeminiCompatibleClient, LLMConfigurationError


class GeminiClientTests(unittest.TestCase):
    def test_requires_gemini_api_key_without_exposing_it(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(LLMConfigurationError, "GEMINI_API_KEY"):
                GeminiCompatibleClient()

    def test_defaults_to_gemini_25_flash_and_compatible_endpoint(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True):
            client = GeminiCompatibleClient()

        self.assertEqual(client.base_url, GEMINI_BASE_URL)
        self.assertEqual(client.model, "gemini-2.5-flash")

    def test_post_uses_gemini_endpoint_bearer_auth_and_openai_payload(self):
        response_body = {
            "choices": [{
                "message": {
                    "content": (
                        '{"priority": [{"ad_id": "ad-1", "scope_id": "scope-1"}], '
                        '"context_note": "Prioritize the supported regional audience."}'
                    )
                }
            }],
            "usage": {"prompt_tokens": 12, "completion_tokens": 4},
        }
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "test-key", "GEMINI_MODEL": "gemini-2.5-flash"},
            clear=True,
        ):
            client = GeminiCompatibleClient()
        candidate = {
            "ad": {"ad_id": "ad-1", "ad_copy": "Example copy", "cta": "Learn more"},
            "scope": {"scope_id": "scope-1", "region": "California"},
            "eligible": True,
            "primary": {"status": "confirmed", "value": 4.0},
            "secondary": {"status": "confirmed", "meets_limit": True},
            "spend_usd": 40.0,
            "qualifying_outcomes": 10,
        }

        class MockResponse:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return json.dumps(response_body).encode()

        with patch("llm.urllib.request.urlopen", return_value=MockResponse()) as urlopen:
            result = client.rank_candidates(
                {"question": "Favor the verified region."},
                "Use the supplied evidence only.",
                [candidate],
            )

        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, f"{GEMINI_BASE_URL}/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
        payload = json.loads(request.data)
        self.assertEqual(payload["model"], "gemini-2.5-flash")
        self.assertEqual(payload["temperature"], 0)
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        self.assertEqual([message["role"] for message in payload["messages"]], ["system", "user"])
        self.assertEqual(result, ([("scope-1", "ad-1")], "Prioritize the supported regional audience."))
        self.assertEqual(
            client.usage[client.model],
            {"calls": 1, "input_tokens": 12, "output_tokens": 4},
        )

    def test_empty_model_is_rejected(self):
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "test-key", "GEMINI_MODEL": "  "},
            clear=True,
        ):
            with self.assertRaisesRegex(LLMConfigurationError, "GEMINI_MODEL"):
                GeminiCompatibleClient()


if __name__ == "__main__":
    unittest.main()
