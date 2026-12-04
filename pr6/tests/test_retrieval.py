import unittest
from unittest.mock import patch

from app.retrieval import _fit_context_block, retrieve_and_filter_chunks


class FitContextBlockTests(unittest.TestCase):
    def test_truncates_long_passage_to_context_budget(self):
        chunk = {
            "metadata": {"title": "Доставка", "updated": "2026-01-01"},
            "section": "Відправлення",
            "raw_text": "Інформація про відправлення замовлення. " * 80,
        }

        fitted = _fit_context_block(chunk, source_id=1, max_tokens=60)

        self.assertIsNotNone(fitted)
        block, passage, token_count = fitted
        self.assertLessEqual(token_count, 60)
        self.assertTrue(passage)
        self.assertIn("[1] Документ: Доставка", block)

    @patch("app.retrieval.search_vector")
    def test_internal_archived_and_unclassified_chunks_are_excluded(self, search_vector):
        search_vector.return_value = [
            {
                "source": "public.md",
                "metadata": {
                    "title": "Public rules",
                    "audience": "customers",
                    "status": "active",
                },
                "raw_text": "Customer-facing delivery rules.",
                "score": 0.99,
            },
            {
                "source": "internal.md",
                "metadata": {
                    "title": "Internal guide",
                    "audience": "internal",
                    "status": "active",
                },
                "raw_text": "Internal operator instructions.",
                "score": 0.98,
            },
            {
                "source": "archived.md",
                "metadata": {
                    "title": "Archived rules",
                    "audience": "customers",
                    "status": "архівна",
                },
                "raw_text": "Old customer-facing rules.",
                "score": 0.97,
            },
            {
                "source": "unclassified.md",
                "metadata": None,
                "raw_text": "Unclassified rules.",
                "score": 0.96,
            },
        ]

        chunks = retrieve_and_filter_chunks("delivery rules")

        self.assertEqual([chunk["source"] for chunk in chunks], ["public.md"])


if __name__ == "__main__":
    unittest.main()
