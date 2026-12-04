import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("LLM_API_KEY", "test-key")

from app import inference


VALID_MODEL_OUTPUT = {
    "response_text": "Доставка для такого замовлення безкоштовна.",
    "topic": "доставка",
    "is_based_on_rules": True,
    "needs_clarification": False,
    "customer_requests_human": False,
    "order_number": None,
}


def make_completion(content):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=20,
            completion_tokens=12,
            total_tokens=32,
        ),
    )


class NvidiaProviderTests(unittest.TestCase):
    def test_nemotron_thinking_is_disabled_for_json_generation(self):
        with (
            patch.object(
                inference,
                "BASE_URL",
                "https://integrate.api.nvidia.com/v1",
            ),
            patch.object(
                inference,
                "MODEL_NAME",
                "nvidia/nemotron-3.5-lightning-30b-a3b",
            ),
        ):
            options = inference._model_request_options()

        self.assertEqual(
            options,
            {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
        )

    def test_context_uses_nvidia_supported_message_roles(self):
        messages, _ = inference.assemble_messages(
            history=[],
            user_query="Чи безкоштовна доставка?",
            mode="context_engineering",
        )

        self.assertEqual(
            [message["role"] for message in messages],
            ["system", "system", "user"],
        )

    def test_context_includes_known_order_and_does_not_repeat_the_request(self):
        history = [
            {"role": "user", "content": "Моє замовлення ORD-48291 має пошкодження."},
            {"role": "assistant", "content": "Опишіть, будь ласка, що сталося."},
        ]
        messages, _ = inference.assemble_messages(
            history=history,
            user_query="Що мені потрібно надати?",
            mode="context_engineering",
        )
        self.assertIn("ORD-48291", messages[1]["content"])
        self.assertIn("Не запитуй його повторно", messages[1]["content"])

    def test_known_order_reask_is_detected_before_response_is_returned(self):
        self.assertTrue(
            inference._requests_known_order_number(
                "Будь ласка, надішліть номер замовлення у форматі ORD-XXXXX.",
                "ORD-48291",
            )
        )
        self.assertFalse(
            inference._requests_known_order_number(
                "Для замовлення ORD-48291 надішліть фото пошкодження.",
                "ORD-48291",
            )
        )

    def test_context_retries_if_model_asks_for_an_order_already_in_history(self):
        repeat_request = {
            **VALID_MODEL_OUTPUT,
            "response_text": "Будь ласка, надішліть номер замовлення ORD-XXXXX.",
            "topic": "гарантія",
        }
        corrected_response = {
            **VALID_MODEL_OUTPUT,
            "response_text": (
                "Правила не визначають перелік даних для такого звернення. "
                "Уточніть його в оператора служби підтримки."
            ),
            "topic": "гарантія",
        }
        history = [
            {"role": "user", "content": "Моє замовлення ORD-48291 має пошкодження."},
            {"role": "assistant", "content": "Опишіть, будь ласка, що сталося."},
        ]
        with patch.object(
            inference.client.chat.completions,
            "create",
            side_effect=[
                make_completion(json.dumps(repeat_request)),
                make_completion(json.dumps(corrected_response)),
            ],
        ) as create:
            result = inference.generate_dialog_response(
                history=history,
                user_query="Що мені потрібно надати?",
                mode="context_engineering",
            )

        self.assertEqual(create.call_count, 2)
        self.assertEqual(result["response_text"], corrected_response["response_text"])
        self.assertEqual(result["parsed_data"]["order_number"], "ORD-48291")
        self.assertEqual(result["validation"]["failures"], 1)

    def test_calendar_guard_retries_when_model_invents_a_date(self):
        invented_date = {
            **VALID_MODEL_OUTPUT,
            "response_text": "Замовлення буде відправлено 28 листопада.",
        }
        relative_timing = {
            **VALID_MODEL_OUTPUT,
            "response_text": (
                "Після 16:00 у робочий день замовлення відправляється "
                "наступного робочого дня."
            ),
        }
        with patch.object(
            inference.client.chat.completions,
            "create",
            side_effect=[
                make_completion(json.dumps(invented_date)),
                make_completion(json.dumps(relative_timing)),
            ],
        ) as create:
            result = inference.generate_dialog_response(
                history=[],
                user_query="Оформив замовлення сьогодні о 17:30. Коли воно приїде?",
                mode="context_engineering",
            )

        self.assertEqual(create.call_count, 2)
        self.assertEqual(result["response_text"], relative_timing["response_text"])
        self.assertEqual(result["validation"]["failures"], 1)

    def test_calendar_guard_allows_only_dates_the_user_provided(self):
        self.assertTrue(
            inference._makes_unsupported_calendar_claim(
                "Відправлення буде 28 листопада.",
                ["Оформив замовлення 27 листопада."],
            )
        )
        self.assertFalse(
            inference._makes_unsupported_calendar_claim(
                "Відправлення буде 27 листопада.",
                ["Оформив замовлення 27 листопада."],
            )
        )

    def test_damage_guard_retries_when_model_assumes_mechanical_cause(self):
        unsupported_claim = {
            **VALID_MODEL_OUTPUT,
            "response_text": (
                "Тріщина на дужці класифікується як механічне пошкодження."
            ),
            "topic": "гарантія",
        }
        grounded_response = {
            **VALID_MODEL_OUTPUT,
            "response_text": (
                "Правила не визначають причину тріщини. "
                "Передаю питання оператору."
            ),
            "topic": "гарантія",
        }
        history = [
            {"role": "user", "content": "Моє замовлення ORD-48291, навушники прийшли з тріщиною."},
            {"role": "assistant", "content": "Опишіть обставини пошкодження."},
        ]
        with patch.object(
            inference.client.chat.completions,
            "create",
            side_effect=[
                make_completion(json.dumps(unsupported_claim)),
                make_completion(json.dumps(grounded_response)),
            ],
        ) as create:
            result = inference.generate_dialog_response(
                history=history,
                user_query="Отримав позавчора, коробка ціла, пломба на місці.",
                mode="context_engineering",
            )

        self.assertEqual(create.call_count, 2)
        self.assertEqual(result["response_text"], grounded_response["response_text"])
        self.assertEqual(result["validation"]["failures"], 1)

    def test_retry_prompts_remain_within_the_token_budget(self):
        history = [
            {"role": "user", "content": "Моє замовлення ORD-48291. " + "деталі " * 120},
            {"role": "assistant", "content": "Зрозумів. " + "контекст " * 120},
            {"role": "user", "content": "Отримав його позавчора. " + "інформація " * 120},
            {"role": "assistant", "content": "Дякую. " + "відповідь " * 120},
        ]
        with patch.object(
            inference.client.chat.completions,
            "create",
            side_effect=[
                make_completion("{invalid json"),
                make_completion(json.dumps(VALID_MODEL_OUTPUT)),
            ],
        ) as create:
            result = inference.generate_dialog_response(
                history=history,
                user_query="Що мені потрібно надати?",
                mode="context_engineering",
                token_budget=4000,
            )

        prompt_sizes = [
            inference.estimate_messages_tokens(call.kwargs["messages"])
            for call in create.call_args_list
        ]
        self.assertEqual(len(prompt_sizes), 2)
        self.assertTrue(all(size <= 4000 for size in prompt_sizes))
        self.assertLessEqual(result["tokens"]["estimated_prompt_tokens_max"], 4000)

    def test_retry_returns_safe_fallback_if_correction_cannot_fit_budget(self):
        oversized_invalid_response = "{invalid " + "x" * 1000
        initial_messages, _ = inference.assemble_messages(
            history=[],
            user_query="Поясніть умови доставки.",
            mode="context_engineering",
            token_budget=4000,
        )
        retry_budget = inference.estimate_messages_tokens(initial_messages) + 200
        with patch.object(
            inference.client.chat.completions,
            "create",
            return_value=make_completion(oversized_invalid_response),
        ) as create:
            result = inference.generate_dialog_response(
                history=[],
                user_query="Поясніть умови доставки.",
                mode="context_engineering",
                token_budget=retry_budget,
            )

        self.assertEqual(create.call_count, 1)
        self.assertTrue(result["validation"]["fallback_used"])
        self.assertLessEqual(
            result["tokens"]["estimated_prompt_tokens_max"],
            retry_budget,
        )

    def test_structured_mode_uses_compatible_chat_completions_and_local_schema(self):
        with patch.object(
            inference.client.chat.completions,
            "create",
            return_value=make_completion(json.dumps(VALID_MODEL_OUTPUT)),
        ) as create:
            result = inference.generate_dialog_response(
                history=[],
                user_query="Чи безкоштовна доставка?",
                mode="structured_prompt",
            )

        self.assertEqual(create.call_count, 1)
        self.assertEqual(create.call_args.kwargs["model"], inference.MODEL_NAME)
        self.assertNotIn("response_format", create.call_args.kwargs)
        if inference.MODEL_NAME.startswith("nvidia/nemotron-3.5-"):
            self.assertEqual(
                create.call_args.kwargs["extra_body"],
                {"chat_template_kwargs": {"enable_thinking": False}},
            )
        self.assertTrue(result["schema_valid"])
        self.assertEqual(result["parsed_data"]["topic"], "доставка")

    def test_invalid_json_retries_and_returns_only_validated_result(self):
        with patch.object(
            inference.client.chat.completions,
            "create",
            side_effect=[
                make_completion("{invalid json"),
                make_completion(json.dumps(VALID_MODEL_OUTPUT)),
            ],
        ) as create:
            result = inference.generate_dialog_response(
                history=[],
                user_query="Чи безкоштовна доставка?",
                mode="structured_prompt",
            )

        self.assertEqual(create.call_count, 2)
        self.assertTrue(result["schema_valid"])
        self.assertEqual(result["validation"]["failures"], 1)
        self.assertEqual(result["parsed_data"]["topic"], "доставка")
        retry_messages = create.call_args_list[1].kwargs["messages"]
        self.assertTrue(
            any(message["content"] == "{invalid json" for message in retry_messages)
        )


if __name__ == "__main__":
    unittest.main()
