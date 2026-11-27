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
    def test_whitespace_query_is_rejected(self):
        with self.assertRaises(HTTPException) as raised:
            asyncio.run(main.search_endpoint(make_request(b"q=+++"), q="   "))

        self.assertEqual(raised.exception.status_code, 422)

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
