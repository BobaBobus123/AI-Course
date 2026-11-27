import asyncio
import os
import unittest
from unittest.mock import patch

os.environ["EMBEDDING_BACKEND"] = "mock"
os.environ["LLM_API_KEY"] = "test-key"

from fastapi import HTTPException
from starlette.requests import Request

from app import main


def make_request(query_string: bytes = b"") -> Request:
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/ask",
            "headers": [],
            "query_string": query_string,
            "server": ("test", 80),
            "client": ("test", 1234),
            "scheme": "http",
        }
    )


class RagSearchEndpointTests(unittest.TestCase):
    def test_whitespace_question_is_rejected(self):
        with self.assertRaises(HTTPException) as raised:
            asyncio.run(main.ask_endpoint(make_request(b"q=+++"), q="   "))

        self.assertEqual(raised.exception.status_code, 422)

    def test_unknown_filter_field_is_rejected(self):
        with self.assertRaises(HTTPException) as raised:
            asyncio.run(
                main.ask_endpoint(
                    make_request(b"q=delivery&unknown=value"),
                    q="delivery",
                )
            )

        self.assertEqual(raised.exception.status_code, 422)
        self.assertIn("unknown", raised.exception.detail)

    def test_product_filter_is_passed_to_retrieval(self):
        expected = {"response_text": "Answer"}
        with patch.object(main, "run_rag", return_value=expected) as run_rag:
            result = asyncio.run(
                main.ask_endpoint(
                    make_request(b"q=headphones&product=Orion"),
                    q="headphones",
                    product=" Orion ",
                )
            )

        self.assertEqual(result, expected)
        run_rag.assert_called_once_with("headphones", {"product": "Orion"})


if __name__ == "__main__":
    unittest.main()
