import unittest
from pathlib import Path
from unittest.mock import patch

from compare.eval.run_full_rag import _assess_question


class FullRagEvaluationTests(unittest.TestCase):
    def test_runner_refuses_to_send_credentials_to_non_nvidia_provider(self):
        from compare.eval.run_full_rag import run

        with patch("app.llm.BASE_URL", "https://provider.example/v1"):
            with self.assertRaisesRegex(ValueError, "restricted to NVIDIA"):
                run(Path("questions.json"), Path("report.json"))

    def test_distinguishes_retrieval_failure_from_citation_failure(self):
        question = {
            "answerable": True,
            "expected_documents": ["delivery.md"],
            "must_not_return_documents": [],
        }
        result = {
            "context_chunks": [{"source": "other.md"}],
            "sources": [],
            "found_in_base": False,
        }

        self.assertEqual(
            _assess_question(question, result)["suggested_failure_class"],
            "retrieval",
        )

        result["context_chunks"] = [{"source": "delivery.md"}]
        self.assertEqual(
            _assess_question(question, result)["suggested_failure_class"],
            "generation_or_citation",
        )

    def test_flags_forbidden_document_and_unanswerable_generated_answer(self):
        question = {
            "answerable": False,
            "expected_documents": [],
            "must_not_return_documents": ["internal.md"],
        }
        result = {
            "context_chunks": [{"source": "internal.md"}],
            "sources": [{"source": "internal.md"}],
            "found_in_base": True,
        }

        assessment = _assess_question(question, result)

        self.assertTrue(assessment["forbidden_document_leak"])
        self.assertEqual(
            assessment["suggested_failure_class"], "retrieval_security"
        )

        result["context_chunks"] = []
        self.assertEqual(
            _assess_question(question, result)["suggested_failure_class"],
            "generation_unsupported_answer",
        )

    def test_marks_fact_check_as_manual_instead_of_claiming_proof(self):
        question = {
            "answerable": True,
            "expected_documents": ["delivery.md"],
            "must_not_return_documents": [],
        }
        result = {
            "context_chunks": [{"source": "delivery.md"}],
            "sources": [{"source": "delivery.md"}],
            "found_in_base": True,
        }

        assessment = _assess_question(question, result)

        self.assertEqual(
            assessment["suggested_failure_class"], "manual_content_review"
        )
        self.assertIsNone(
            assessment["manual_review"]["answer_supported_by_exact_source_text"]
        )

    def test_alternate_cited_source_with_exact_facts_is_manual_not_generation_error(self):
        question = {
            "answerable": True,
            "expected_documents": ["rules.md"],
            "expected_facts": ["16:00", "наступного робочого дня"],
            "must_not_return_documents": [],
        }
        result = {
            "context_chunks": [{"source": "rules.md"}],
            "sources": [
                {
                    "source": "faq.md",
                    "text": "Після 16:00 передають наступного робочого дня.",
                }
            ],
            "found_in_base": True,
        }

        assessment = _assess_question(question, result)

        self.assertTrue(
            assessment["cited_source_supports_expected_facts"]
        )
        self.assertEqual(
            assessment["suggested_failure_class"], "manual_content_review"
        )


if __name__ == "__main__":
    unittest.main()
