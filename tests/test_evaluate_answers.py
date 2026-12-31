"""Comparison guardrails and cost accounting, without live model requests."""

import contextlib
import copy
import io
import json
import os
import unittest
from unittest.mock import patch

import evaluate_answers as evaluation
from ai_answer import AIAnswerValidationError


class AnswerEvaluationTests(unittest.TestCase):
    def test_default_is_dry_run_and_does_not_call_models(self):
        with patch("evaluate_answers.generate_answer_with_metadata") as generate, contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(evaluation.main([]), 0)
        generate.assert_not_called()
        self.assertEqual(json.loads(out.getvalue())["planned_model_requests"], 2)

    def test_comparison_reuses_identical_evidence_and_retains_manual_review(self):
        cases = evaluation.prepare_cases(["5xx"])
        original = copy.deepcopy(cases)
        result = {"answer": "Mock validated answer", "api_called": True,
                  "latency_seconds": 1.0, "usage": None}
        with patch("evaluate_answers.generate_answer_with_metadata", return_value=result) as generate:
            rows = evaluation.run_comparison(cases, ["openai", "meta"])
        calls = generate.call_args_list
        self.assertEqual(calls[0].args, calls[1].args)
        self.assertEqual(rows[0]["evidence_sha256"], rows[1]["evidence_sha256"])
        self.assertEqual(rows[0]["contract_sha256"], rows[1]["contract_sha256"])
        self.assertEqual(cases, original)
        self.assertEqual(rows[0]["grounding_review"], "not_reviewed")
        self.assertEqual(rows[0]["citation_support_review"], "not_reviewed")

    def test_cost_counts_output_once_and_handles_cached_input(self):
        usage = {"input_tokens": 1000, "output_tokens": 500,
                 "cached_input_tokens": 200, "reasoning_tokens": 300}
        cost = evaluation.estimate_cost(usage, evaluation.META_PRICING)
        self.assertAlmostEqual(cost["usd"], (800 * 1.25 + 200 * 0.15 + 500 * 4.25) / 1_000_000)
        self.assertEqual(cost["basis"], "reported usage including cache")

    def test_missing_usage_or_pricing_is_unknown(self):
        self.assertIsNone(evaluation.estimate_cost(None, evaluation.META_PRICING))
        self.assertIsNone(evaluation.estimate_cost({"input_tokens": None, "output_tokens": 10}, evaluation.META_PRICING))
        self.assertIsNone(evaluation.estimate_cost({"input_tokens": 1, "output_tokens": 10}, None))
        cost = evaluation.estimate_cost({"input_tokens": 100, "output_tokens": 10}, evaluation.META_PRICING)
        self.assertEqual(cost["basis"], "uncached-input upper estimate")

    def test_no_evidence_is_a_local_guard_not_model_success(self):
        with patch.dict(os.environ, {}, clear=True), contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(evaluation.main(["--live", "--cases", "unsupported"]), 0)
        rows = json.loads(out.getvalue())["results"]
        self.assertTrue(all(r["status"] == "skipped_no_evidence" and not r["api_called"] for r in rows))
        self.assertTrue(all(r["structure_and_citation_validation"] == "not_applicable" for r in rows))

    def test_live_preflight_checks_all_credentials_before_any_request(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "fake-openai", "OPENAI_MODEL": "fake-model"}, clear=True), patch(
            "evaluate_answers.generate_answer_with_metadata"
        ) as generate, contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            evaluation.main(["--live"])
        generate.assert_not_called()

    def test_validation_failure_is_counted_without_rejected_text(self):
        error = AIAnswerValidationError("unknown_source_id")
        error.usage = {"input_tokens": 100, "output_tokens": 10, "cached_input_tokens": 0}
        with patch.dict(os.environ, {"META_API_KEY": "fake-meta"}, clear=True), patch(
            "evaluate_answers.generate_answer_with_metadata", side_effect=error
        ), contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(evaluation.main(["--live", "--providers", "meta"]), 1)
        row = json.loads(out.getvalue())["results"][0]
        self.assertEqual(row["status"], "failed")
        self.assertEqual(row["structure_and_citation_validation"], "failed")
        self.assertIsNotNone(row["estimated_cost"])
        self.assertNotIn("answer", row)
        self.assertNotIn("fake-meta", out.getvalue())

    def test_duplicate_cases_cannot_multiply_paid_requests(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            evaluation.main(["--cases", "5xx", "429", "mixed", "unsupported", "5xx",
                             "--providers", "meta", "openai", "meta"])
        self.assertEqual(json.loads(out.getvalue())["planned_model_requests"], 6)


if __name__ == "__main__":
    unittest.main()
