"""Optional real-SDK wire checks using an in-memory HTTP transport, never the network."""

import importlib.util
import json
import os
import unittest
from unittest.mock import patch

import app
from ai_answer import AIAnswerError, generate_answer_with_metadata


@unittest.skipUnless(importlib.util.find_spec("openai"), "Optional OpenAI SDK is not installed")
class SDKProtocolTests(unittest.TestCase):
    def setUp(self):
        import httpx
        import openai

        self.httpx, self.openai = httpx, openai
        self.real_client = openai.OpenAI
        self.requests = []
        self.incidents = app.load_json("incidents.json")[:1]
        self.answer = {"observed_facts": [{"text": "503 responses increased.", "source_ids": ["INC-1042"]}],
                       "possible_explanations": [], "next_checks": [], "limitations": "Root cause is unconfirmed."}
        self.body = {"id": "resp_mock", "object": "response", "created_at": 1,
                     "status": "completed", "model": "muse-spark-1.3",
                     "output": [{"id": "msg_mock", "type": "message", "status": "completed", "role": "assistant",
                                 "content": [{"type": "output_text", "text": json.dumps(self.answer), "annotations": []}]}],
                     "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120,
                               "input_tokens_details": {"cached_tokens": 0},
                               "output_tokens_details": {"reasoning_tokens": 5}}}

    def invoke(self, handler, provider="meta"):
        def factory(**kwargs):
            return self.real_client(**kwargs, http_client=self.httpx.Client(transport=self.httpx.MockTransport(handler)))

        with patch.dict(os.environ, {"META_API_KEY": "fake-meta", "OPENAI_API_KEY": "fake-openai",
                                     "OPENAI_MODEL": "fake-model"}, clear=True), patch.object(self.openai, "OpenAI", factory):
            return generate_answer_with_metadata("Why did 5xx errors increase?", self.incidents, [], provider=provider)

    def test_actual_sdk_serialization_and_response_parsing_for_both_providers(self):
        def handler(request):
            self.requests.append(request)
            return self.httpx.Response(200, json=self.body)

        for provider, host in (("meta", "api.meta.ai"), ("openai", "api.openai.com")):
            with self.subTest(provider=provider):
                result = self.invoke(handler, provider)
                request = self.requests[-1]
                self.assertEqual(request.url.host, host)
                self.assertEqual(request.url.path, "/v1/responses")
                self.assertEqual(request.headers["authorization"], f"Bearer fake-{provider}")
                payload = json.loads(request.content)
                self.assertTrue(payload["text"]["format"]["strict"])
                self.assertFalse(payload["store"])
                self.assertEqual(result["usage"]["input_tokens"], 100)
                self.assertIn("[INC-1042]", result["answer"])

    def test_actual_sdk_rate_limit_and_timeout_have_no_retry_or_body_leak(self):
        def limited(request):
            self.requests.append(request)
            return self.httpx.Response(429, json={"error": {"message": "private-body", "type": "rate_limit_error"}})

        def timeout(request):
            self.requests.append(request)
            raise self.httpx.ReadTimeout("private-body", request=request)

        for handler, code in ((limited, "rate_limited"), (timeout, "timeout")):
            with self.subTest(code=code):
                self.requests.clear()
                with self.assertRaises(AIAnswerError) as caught:
                    self.invoke(handler)
                self.assertEqual(caught.exception.error_code, code)
                self.assertNotIn("private-body", str(caught.exception))
                self.assertEqual(len(self.requests), 1)

    def test_actual_sdk_empty_or_malformed_response_is_rejected(self):
        cases = [([], "incomplete_response"),
                 ([{"type": "message", "content": 42}], "invalid_response")]
        for output, expected in cases:
            with self.subTest(expected=expected):
                def handler(request):
                    return self.httpx.Response(200, json={**self.body, "output": output})

                with self.assertRaises(AIAnswerError) as caught:
                    self.invoke(handler)
                self.assertEqual(caught.exception.error_code, expected)


if __name__ == "__main__":
    unittest.main()
