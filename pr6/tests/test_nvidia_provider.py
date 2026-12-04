import os
import unittest
from unittest.mock import patch

from app import llm


class NvidiaProviderTests(unittest.TestCase):
    def test_nvidia_api_key_is_accepted(self):
        llm._create_client.cache_clear()
        try:
            with (
                patch.dict(os.environ, {"NVIDIA_API_KEY": "test-key"}, clear=True),
                patch.object(llm, "OpenAI", return_value=object()) as factory,
            ):
                llm._create_client()
            self.assertEqual(factory.call_args.kwargs["api_key"], "test-key")
        finally:
            llm._create_client.cache_clear()

    def test_nemotron_disables_thinking_and_uses_local_schema_validation(self):
        with (
            patch.object(llm, "BASE_URL", "https://integrate.api.nvidia.com/v1"),
            patch.object(
                llm, "MODEL_NAME", "nvidia/nemotron-3.5-lightning-30b-a3b"
            ),
        ):
            options = llm._provider_request_options()

        self.assertEqual(
            options,
            {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
        )

    def test_other_provider_uses_json_object_response_format(self):
        with (
            patch.object(llm, "BASE_URL", "https://api.example.test/v1"),
            patch.object(llm, "MODEL_NAME", "example-model"),
        ):
            options = llm._provider_request_options()

        self.assertEqual(options, {"response_format": {"type": "json_object"}})


if __name__ == "__main__":
    unittest.main()
