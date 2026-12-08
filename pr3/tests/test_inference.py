import os
import unittest
from unittest.mock import Mock, patch

os.environ["LLM_API_KEY"] = "test-key"

from fastapi import HTTPException

from app import inference


class InferenceRequestTests(unittest.TestCase):
    def test_instruction_context_and_customer_text_are_separate_messages(self):
        completion = Mock()
        completion.choices = [Mock(message=Mock(content="Відповідь."))]
        with (
            patch.object(inference, "load_context", return_value="Правила магазину"),
            patch.object(
                inference.client.chat.completions,
                "create",
                return_value=completion,
            ) as create,
        ):
            result = inference.generate_support_response("Текст клієнта")

        messages = create.call_args.kwargs["messages"]
        self.assertEqual([message["role"] for message in messages], [
            "system",
            "system",
            "user",
        ])
        self.assertIn("Правила магазину", messages[1]["content"])
        self.assertEqual(messages[2]["content"], "Текст клієнта")
        self.assertEqual(result["response"], "Відповідь.")

    def test_empty_model_response_becomes_a_clear_gateway_error(self):
        completion = Mock(choices=[])
        with (
            patch.object(inference, "load_context", return_value="Правила"),
            patch.object(
                inference.client.chat.completions,
                "create",
                return_value=completion,
            ),
        ):
            with self.assertRaises(HTTPException) as raised:
                inference.generate_support_response("Запит")

        self.assertEqual(raised.exception.status_code, 502)
        self.assertNotIn("test-key", raised.exception.detail)

    def test_missing_context_is_reported_without_using_a_fallback(self):
        with patch.object(inference.Path, "read_text", side_effect=FileNotFoundError):
            with self.assertRaises(HTTPException) as raised:
                inference.load_context()

        self.assertEqual(raised.exception.status_code, 503)

    def test_response_without_choices_is_a_gateway_error(self):
        with (
            patch.object(inference, "load_context", return_value="Правила"),
            patch.object(
                inference.client.chat.completions,
                "create",
                return_value=Mock(),
            ),
        ):
            with self.assertRaises(HTTPException) as raised:
                inference.generate_support_response("Запит")

        self.assertEqual(raised.exception.status_code, 502)

    def test_whitespace_only_query_is_rejected_by_request_schema(self):
        from pydantic import ValidationError
        from app.main import SupportRequest

        with self.assertRaises(ValidationError):
            SupportRequest(query="   ")

    def test_missing_api_key_returns_503_instead_of_crashing(self):
        with patch.object(inference, "client", None):
            with self.assertRaises(HTTPException) as raised:
                inference.generate_support_response("Яка вартість доставки?")

        self.assertEqual(raised.exception.status_code, 503)


if __name__ == "__main__":
    unittest.main()
