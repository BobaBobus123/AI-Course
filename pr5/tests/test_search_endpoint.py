import asyncio
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ["EMBEDDING_BACKEND"] = "mock"

import numpy as np
from fastapi import HTTPException
from starlette.requests import Request

from app import main
from app import index
from app import keyword
from app.embeddings import EMBEDDING_BACKEND, MOCK_MODEL_NAME


load_index = index.load_index

def make_request(query_string: bytes = b"") -> Request:
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/search",
            "headers": [],
            "query_string": query_string,
            "server": ("test", 80),
            "client": ("test", 1234),
            "scheme": "http",
        }
    )


class SearchEndpointTests(unittest.TestCase):
    def test_similarity_threshold_is_parsed_and_validated_from_configuration(self):
        self.assertEqual(main._configured_similarity_threshold("0.75"), 0.75)
        with self.assertRaises(ValueError):
            main._configured_similarity_threshold("not-a-number")
        with self.assertRaises(ValueError):
            main._configured_similarity_threshold("1.1")

    def test_similarity_threshold_reads_environment_configuration(self):
        with patch.dict(os.environ, {"SIMILARITY_THRESHOLD": "0.68"}):
            self.assertEqual(main._configured_similarity_threshold(), 0.68)

    def test_top_k_is_parsed_and_validated_from_configuration(self):
        self.assertEqual(main._configured_top_k("12"), 12)
        with self.assertRaises(ValueError):
            main._configured_top_k("many")
        with self.assertRaises(ValueError):
            main._configured_top_k("0")

    def test_keyword_index_is_reused_for_same_filtered_corpus(self):
        chunks = [
            {
                "source": "delivery.md",
                "text": "delivery shipping parcel",
                "metadata": {"category": "rules"},
            },
            {
                "source": "returns.md",
                "text": "return refund parcel",
                "metadata": {"category": "rules"},
            },
            {
                "source": "account.md",
                "text": "account password login",
                "metadata": {"category": "faq"},
            },
            {
                "source": "warranty.md",
                "text": "warranty repair device",
                "metadata": {"category": "warranty"},
            },
        ]
        keyword._build_bm25.cache_clear()
        try:
            with patch.object(keyword, "load_index", return_value=(None, chunks)):
                delivery = keyword.search_bm25("delivery shipping")
                returns = keyword.search_bm25("return refund")
            self.assertEqual(delivery[0]["source"], "delivery.md")
            self.assertEqual(returns[0]["source"], "returns.md")
            self.assertEqual(keyword._build_bm25.cache_info().misses, 1)
            self.assertEqual(keyword._build_bm25.cache_info().hits, 1)
        finally:
            keyword._build_bm25.cache_clear()

    def test_keyword_search_applies_category_filter_before_ranking(self):
        chunks = [
            {
                "source": "delivery.md",
                "text": "delivery shipping parcel",
                "metadata": {"category": "rules"},
            },
            {
                "source": "returns.md",
                "text": "return refund parcel",
                "metadata": {"category": "rules"},
            },
            {
                "source": "warranty.md",
                "text": "warranty repair",
                "metadata": {"category": "rules"},
            },
            {
                "source": "payment.md",
                "text": "payment card",
                "metadata": {"category": "rules"},
            },
            {
                "source": "faq-delivery.md",
                "text": "delivery shipping frequently asked questions",
                "metadata": {"category": "faq"},
            },
        ]
        keyword._build_bm25.cache_clear()
        try:
            with patch.object(keyword, "load_index", return_value=(None, chunks)):
                results = keyword.search_bm25(
                    "delivery shipping", filters={"category": "rules"}
                )
        finally:
            keyword._build_bm25.cache_clear()

        self.assertEqual([result["source"] for result in results], ["delivery.md"])

    def test_whitespace_query_is_rejected(self):
        with self.assertRaises(HTTPException) as raised:
            asyncio.run(main.search_endpoint(make_request(b"q=+++"), q="   "))

        self.assertEqual(raised.exception.status_code, 422)

    def test_unknown_mode_parameter_is_rejected(self):
        with self.assertRaises(HTTPException) as raised:
            asyncio.run(
                main.search_endpoint(
                    make_request(b"q=delivery&mode=unknown"),
                    q="delivery",
                )
            )

        self.assertEqual(raised.exception.status_code, 422)
        self.assertIn("mode", raised.exception.detail)

    def test_unknown_filter_field_is_rejected(self):
        with self.assertRaises(HTTPException) as raised:
            asyncio.run(
                main.search_endpoint(
                    make_request(b"q=order&unknown=value"),
                    q="order",
                )
            )

        self.assertEqual(raised.exception.status_code, 422)
        self.assertIn("unknown", raised.exception.detail)

    def test_missing_index_returns_actionable_service_error(self):
        with (
            patch.object(
                main,
                "search_vector",
                side_effect=FileNotFoundError(
                    "Векторний індекс не знайдено. Запустіть python ingest.py."
                ),
            ),
            patch.object(
                main,
                "search_bm25",
                side_effect=FileNotFoundError(
                    "Векторний індекс не знайдено. Запустіть python ingest.py."
                ),
            ),
        ):
            with self.assertRaises(HTTPException) as raised:
                asyncio.run(
                    main.search_endpoint(
                        make_request(b"q=delivery"),
                        q="delivery",
                    )
                )

        self.assertEqual(raised.exception.status_code, 503)
        self.assertIn("ingest.py", raised.exception.detail)

    def test_startup_continues_and_logs_action_when_index_is_missing(self):
        async def start_application():
            async with main.lifespan(main.app):
                return

        with patch.object(
            main,
            "load_index",
            side_effect=FileNotFoundError(
                "Векторний індекс не знайдено. Запустіть python ingest.py."
            ),
        ):
            with self.assertLogs(main.logger, level="WARNING") as captured:
                asyncio.run(start_application())

        self.assertIn("ingest.py", captured.output[0])

    def test_product_filter_is_applied_to_both_search_modes(self):
        with (
            patch.object(main, "search_vector", return_value=[]) as vector_search,
            patch.object(main, "search_bm25", return_value=[]) as keyword_search,
        ):
            asyncio.run(
                main.search_endpoint(
                    make_request(b"q=headphones&product=Orion"),
                    q="headphones",
                    product=" Orion ",
                )
            )

        self.assertEqual(
            vector_search.call_args.kwargs["filters"],
            {"product": "Orion"},
        )
        self.assertEqual(
            keyword_search.call_args.kwargs["filters"],
            {"product": "Orion"},
        )

    def test_index_is_cached_until_explicitly_cleared(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            index_file = Path(temporary_directory) / "index.npy"
            metadata_file = Path(temporary_directory) / "metadata.json"
            np.save(index_file, np.asarray([[1.0]], dtype=np.float32))
            metadata_file.write_text(
                json.dumps(
                    {
                        "embedding_backend": EMBEDDING_BACKEND,
                        "model_name": MOCK_MODEL_NAME,
                        "chunks": [{"source": "test.md", "metadata": {}}],
                    }
                ),
                encoding="utf-8",
            )
            with (
                patch.object(index, "INDEX_FILE", index_file),
                patch.object(index, "METADATA_FILE", metadata_file),
            ):
                load_index.cache_clear()
                try:
                    first = load_index()
                    second = load_index()
                finally:
                    load_index.cache_clear()

        self.assertIs(first, second)

    def test_vector_filter_is_applied_before_top_k_selection(self):
        chunks = [
            {"source": "other.md", "text": "Other item", "metadata": {"product": "A"}},
            {"source": "match.md", "text": "Matching item", "metadata": {"product": "B"}},
        ]
        embeddings = np.asarray([[1.0, 0.0], [0.8, 0.6]], dtype=np.float32)
        with (
            patch.object(index, "load_index", return_value=(embeddings, chunks)),
            patch.object(index, "embed_texts", return_value=[[1.0, 0.0]]),
        ):
            results = index.search_vector(
                "item",
                top_k=1,
                threshold=-1.0,
                filters={"product": "B"},
            )

        self.assertEqual([result["source"] for result in results], ["match.md"])


if __name__ == "__main__":
    unittest.main()
