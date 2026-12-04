import asyncio
import os
from http.cookies import SimpleCookie
import unittest
from unittest.mock import patch

os.environ["LLM_API_KEY"] = "test-key"

from starlette.requests import Request
from starlette.responses import Response

from app import main


def make_request(conversation_id: str | None = None) -> Request:
    headers = []
    if conversation_id:
        headers.append(
            (b"cookie", f"{main.CONVERSATION_COOKIE}={conversation_id}".encode())
        )
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/chat",
            "headers": headers,
            "query_string": b"",
            "server": ("test", 80),
            "client": ("test", 1234),
            "scheme": "http",
        }
    )


def response_cookie(response: Response) -> str:
    cookie = SimpleCookie()
    cookie.load(response.headers["set-cookie"])
    return cookie[main.CONVERSATION_COOKIE].value


class ConversationIsolationTests(unittest.TestCase):
    def setUp(self):
        main.conversation_histories.clear()

    def test_new_sessions_get_distinct_histories(self):
        observed_histories = []

        def fake_generate_dialog_response(history, user_query, **kwargs):
            observed_histories.append(list(history))
            return {"response_text": f"Відповідь: {user_query}"}

        with patch.object(
            main, "generate_dialog_response", side_effect=fake_generate_dialog_response
        ):
            first_response = Response()
            asyncio.run(
                main.chat_endpoint(
                    main.ChatRequest(query="Перше"),
                    make_request(),
                    first_response,
                )
            )
            first_id = response_cookie(first_response)

            second_response = Response()
            asyncio.run(
                main.chat_endpoint(
                    main.ChatRequest(query="Друге"),
                    make_request(),
                    second_response,
                )
            )
            second_id = response_cookie(second_response)

        self.assertNotEqual(first_id, second_id)
        self.assertEqual(observed_histories, [[], []])
        first_history = asyncio.run(
            main.get_history_endpoint(make_request(first_id), Response())
        )
        second_history = asyncio.run(
            main.get_history_endpoint(make_request(second_id), Response())
        )
        self.assertEqual(first_history["history"][0]["content"], "Перше")
        self.assertEqual(second_history["history"][0]["content"], "Друге")

    def test_reset_only_clears_the_current_session(self):
        with patch.object(
            main,
            "generate_dialog_response",
            side_effect=lambda history, user_query, **kwargs: {
                "response_text": f"Відповідь: {user_query}"
            },
        ):
            first = Response()
            asyncio.run(
                main.chat_endpoint(
                    main.ChatRequest(query="Залишити"),
                    make_request(),
                    first,
                )
            )
            first_id = response_cookie(first)
            second = Response()
            asyncio.run(
                main.chat_endpoint(
                    main.ChatRequest(query="Очистити"),
                    make_request(),
                    second,
                )
            )
            second_id = response_cookie(second)

        asyncio.run(main.reset_history(make_request(first_id), Response()))

        first_history = asyncio.run(
            main.get_history_endpoint(make_request(first_id), Response())
        )
        second_history = asyncio.run(
            main.get_history_endpoint(make_request(second_id), Response())
        )
        self.assertEqual(first_history["history"], [])
        self.assertEqual(second_history["history"][0]["content"], "Очистити")

    def test_chat_response_includes_model_name(self):
        with patch.object(
            main,
            "generate_dialog_response",
            return_value={
                "model": "test-model",
                "response_text": "Вітаю!",
            },
        ):
            result = asyncio.run(
                main.chat_endpoint(
                    main.ChatRequest(query="Вітаю!"),
                    make_request(),
                    Response(),
                )
            )

        self.assertEqual(result["model"], "test-model")


if __name__ == "__main__":
    unittest.main()
