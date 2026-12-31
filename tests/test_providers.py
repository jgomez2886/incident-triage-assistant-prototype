"""Provider isolation and failure regression tests; no SDK installation or network."""

import contextlib
import io
import json
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import app
from ai_answer import (AIAnswerError, AIAnswerValidationError, INSTRUCTIONS, answer_schema,
                       generate_answer, generate_answer_with_metadata, response_usage)


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.incidents = app.load_json("incidents.json")[:1]
        self.runbooks = app.load_json("runbooks.json")[:1]
        self.answer = {
            "observed_facts": [{"text": "503 responses increased.", "source_ids": ["INC-1042"]}],
            "possible_explanations": [],
            "next_checks": [{"text": "Check target health.", "source_ids": ["RB-LOAD-BALANCER-HEALTH"]}],
            "limitations": "The evidence is insufficient to establish a root cause.",
        }
        self.usage = SimpleNamespace(input_tokens=100, output_tokens=60, total_tokens=160,
                                    input_tokens_details=SimpleNamespace(cached_tokens=20),
                                    output_tokens_details=SimpleNamespace(reasoning_tokens=30))
        self.create = MagicMock(return_value=SimpleNamespace(
            status="completed", output_text=json.dumps(self.answer), usage=self.usage))
        self.client = MagicMock()
        self.client.responses.create = self.create
        self.factory = MagicMock()
        self.factory.return_value.__enter__.return_value = self.client
        self.sdk = SimpleNamespace(OpenAI=self.factory, OpenAIError=RuntimeError)
        self.env = {"META_API_KEY": "fake-meta-credential", "OPENAI_API_KEY": "fake-openai-credential",
                    "OPENAI_MODEL": "fake-openai-model"}

    def call(self, provider="meta", *, metadata=False):
        method = generate_answer_with_metadata if metadata else generate_answer
        with patch.dict(os.environ, self.env, clear=True), patch.dict(sys.modules, {"openai": self.sdk}):
            return method("Why did 5xx errors increase?", self.incidents, self.runbooks, provider=provider)

    def test_meta_default_model_endpoint_and_credential_isolation(self):
        self.env["OPENAI_BASE_URL"] = "https://wrong.invalid"
        self.call()
        self.factory.assert_called_once_with(api_key="fake-meta-credential", base_url="https://api.meta.ai/v1",
                                             timeout=30.0, max_retries=0)
        self.assertEqual(self.create.call_args.kwargs["model"], "muse-spark-1.3")

    def test_model_override_and_explicit_openai_endpoint(self):
        self.env["META_MODEL"] = "fake-meta-model"
        self.call()
        self.assertEqual(self.create.call_args.kwargs["model"], "fake-meta-model")
        self.call("openai")
        self.assertEqual(self.create.call_args.kwargs["model"], "fake-openai-model")
        self.assertEqual(self.factory.call_args.kwargs["api_key"], "fake-openai-credential")
        self.assertEqual(self.factory.call_args.kwargs["base_url"], "https://api.openai.com/v1")

    def test_both_providers_use_identical_evidence_contract_and_no_tools(self):
        requests = []
        for provider in ("openai", "meta"):
            self.call(provider)
            request = self.create.call_args.kwargs.copy()
            request.pop("model")
            requests.append(request)
        self.assertEqual(requests[0], requests[1])
        request = requests[0]
        self.assertEqual(request["instructions"], INSTRUCTIONS)
        self.assertEqual(json.loads(request["input"]), {"question": "Why did 5xx errors increase?",
                                                      "incidents": self.incidents, "runbooks": self.runbooks})
        self.assertEqual(request["text"]["format"], {
            "type": "json_schema", "name": "incident_triage_answer", "strict": True,
            "schema": answer_schema(["INC-1042", "RB-LOAD-BALANCER-HEALTH"]),
        })
        self.assertFalse(request["store"])
        self.assertEqual(request["max_output_tokens"], 4096)
        self.assertNotIn("tools", request)
        self.assertNotIn("previous_response_id", request)
        self.assertNotIn("response_format", request)

    def test_missing_selected_credentials_never_reuse_other_key(self):
        for provider, absent in (("meta", "META_API_KEY"), ("openai", "OPENAI_API_KEY")):
            with self.subTest(provider=provider):
                saved = self.env.pop(absent)
                with self.assertRaises(AIAnswerError) as caught:
                    self.call(provider)
                self.assertEqual(caught.exception.error_code, "missing_configuration")
                self.env[absent] = saved
        self.factory.assert_not_called()

    def test_empty_retrieval_skips_sdk_for_both_providers_without_keys(self):
        with patch.dict(os.environ, {}, clear=True), patch.dict(sys.modules, {"openai": None}):
            for provider in ("openai", "meta"):
                result = generate_answer_with_metadata("database?", [], [], provider=provider)
                self.assertFalse(result["api_called"])
                self.assertIsNone(result["usage"])
                self.assertIn("no API request", result["answer"])

    def test_meta_validation_rejects_each_existing_failure_category(self):
        cases = [
            ("not JSON", "malformed_structure"),
            (json.dumps({**self.answer, "observed_facts": [{"text": "A claim", "source_ids": ["INC-9999"]}]}), "invalid_citation"),
            (json.dumps({**self.answer, "observed_facts": [{"text": "A claim", "source_ids": ["RB-LOAD-BALANCER-HEALTH"]}]}), "wrong_source_type"),
            (json.dumps({**self.answer, "limitations": "See INC-1042"}), "source_id_in_prose"),
        ]
        for raw, category in cases:
            with self.subTest(category=category):
                self.create.return_value.output_text = raw
                with self.assertRaises(AIAnswerValidationError) as caught:
                    self.call()
                self.assertEqual(caught.exception.validation_category, category)
                self.assertEqual(caught.exception.error_code, "validation_failed")
                self.assertEqual(caught.exception.usage["output_tokens"], 60)
                self.assertIsNotNone(caught.exception.latency_seconds)

    def test_missing_malformed_or_incomplete_responses_are_safe(self):
        for response in (None, {}, SimpleNamespace(status="incomplete", output_text="private-body"),
                         SimpleNamespace(status="completed", output_text=None),
                         SimpleNamespace(status="completed", output_text=[])):
            with self.subTest(response=response):
                self.create.return_value = response
                with self.assertRaises(AIAnswerError) as caught:
                    self.call()
                self.assertEqual(caught.exception.error_code, "incomplete_response")
                self.assertNotIn("private-body", str(caught.exception))

    def test_auth_rate_limit_timeout_and_api_failure_do_not_leak(self):
        timeout_type = type("APITimeoutError", (RuntimeError,), {})
        for status, cls, expected in ((401, RuntimeError, "authentication_failed"),
                                      (403, RuntimeError, "authentication_failed"),
                                      (429, RuntimeError, "rate_limited"),
                                      (None, timeout_type, "timeout"),
                                      (500, RuntimeError, "api_error")):
            with self.subTest(status=status, expected=expected):
                error = cls("fake-meta-credential private response body")
                error.status_code = status
                self.create.side_effect = error
                self.create.reset_mock()
                with self.assertRaises(AIAnswerError) as caught:
                    self.call()
                self.assertEqual(caught.exception.error_code, expected)
                self.assertNotIn("private", str(caught.exception))
                self.assertNotIn("credential", str(caught.exception))
                self.create.assert_called_once()

    def test_metadata_preserves_usage_without_response_internals(self):
        with patch("ai_answer.time.perf_counter", side_effect=[10.0, 12.5]):
            result = self.call(metadata=True)
        self.assertEqual(result["latency_seconds"], 2.5)
        self.assertEqual(result["usage"], {"input_tokens": 100, "output_tokens": 60,
                                         "total_tokens": 160, "cached_input_tokens": 20, "reasoning_tokens": 30})
        self.assertNotIn("fake-meta-credential", json.dumps(result))
        self.assertNotIn("output", result)

    def test_absent_or_invalid_usage_stays_unknown(self):
        unknown = response_usage(SimpleNamespace())
        self.assertTrue(all(v is None for v in unknown.values()))
        response = SimpleNamespace(usage=SimpleNamespace(input_tokens=True, output_tokens=-1,
            input_tokens_details=SimpleNamespace(cached_tokens=50)))
        self.assertIsNone(response_usage(response)["input_tokens"])
        self.assertIsNone(response_usage(response)["cached_input_tokens"])

    def test_cli_selected_provider_and_fallback(self):
        with patch("ai_answer.generate_answer", side_effect=AIAnswerError("Meta unavailable")) as generate:
            with contextlib.redirect_stdout(io.StringIO()) as out:
                app.investigate("5xx deployment", provider="meta")
        self.assertEqual(generate.call_args.kwargs["provider"], "meta")
        self.assertIn("[INC-1042]", out.getvalue())
        self.assertIn("Showing offline evidence", out.getvalue())

    def test_cli_provider_flag_and_old_ai_shortcut(self):
        for flags, expected in (([], "offline"), (["--ai"], "openai"), (["--provider", "meta"], "meta")):
            with self.subTest(flags=flags), patch.object(sys, "argv", ["app.py", *flags]), patch(
                "builtins.input", side_effect=["5xx deployment", "quit"]
            ), patch("ai_answer.generate_answer", return_value="Mock answer") as generate, contextlib.redirect_stdout(io.StringIO()):
                app.main()
                if expected == "offline":
                    generate.assert_not_called()
                else:
                    self.assertEqual(generate.call_args.kwargs["provider"], expected)

    def test_invalid_provider_flags_fail_before_generation(self):
        with patch.object(sys, "argv", ["app.py", "--ai", "--provider", "meta"]), patch(
            "ai_answer.generate_answer"
        ) as generate, contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            app.main()
        self.assertEqual(caught.exception.code, 2)
        generate.assert_not_called()

    def test_invalid_output_limit_or_provider_never_calls_sdk(self):
        for kwargs in ({"provider": "unknown"}, {"max_output_tokens": 0}, {"max_output_tokens": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(AIAnswerError):
                generate_answer_with_metadata("5xx", self.incidents, self.runbooks, **kwargs)
        self.factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
