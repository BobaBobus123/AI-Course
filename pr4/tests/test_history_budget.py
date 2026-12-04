import os
import unittest

os.environ["LLM_API_KEY"] = "test-key"

from fastapi import HTTPException

from app.inference import (
    assemble_messages,
    estimate_messages_tokens,
    trim_history_to_budget,
)


class HistoryBudgetTests(unittest.TestCase):
    def test_history_never_exceeds_budget_when_anchor_cannot_fit(self):
        history = [
            {"role": "user", "content": "ORD-12345 " + "деталі " * 80},
            {"role": "assistant", "content": "Проміжна відповідь."},
            {"role": "user", "content": "Останнє питання."},
            {"role": "assistant", "content": "Остання відповідь."},
        ]
        budget = estimate_messages_tokens([history[-1]])

        kept, dropped = trim_history_to_budget(history, budget)

        self.assertLessEqual(estimate_messages_tokens(kept), budget)
        self.assertNotIn(history[0], kept)
        self.assertEqual(dropped, len(history) - len(kept))

    def test_order_number_anchor_is_preserved_when_it_fits(self):
        history = [
            {"role": "user", "content": "Моє замовлення ORD-12345"},
            {"role": "assistant", "content": "Зрозумів."},
            {"role": "user", "content": "Де воно зараз?"},
        ]
        budget = estimate_messages_tokens(history)

        kept, dropped = trim_history_to_budget(history, budget - 1)

        self.assertLessEqual(estimate_messages_tokens(kept), budget - 1)
        self.assertIn(history[0], kept)
        self.assertGreaterEqual(dropped, 0)

    def test_assembled_context_includes_history_within_configured_budget(self):
        history = [
            {"role": "user", "content": "Моє замовлення ORD-12345."},
            {"role": "assistant", "content": "Зрозумів номер замовлення."},
            {"role": "user", "content": "Отримав його позавчора."},
            {"role": "assistant", "content": "Дякую за уточнення."},
        ]

        messages, metadata = assemble_messages(
            history=history,
            user_query="Що мені потрібно надати?",
            mode="context_engineering",
            token_budget=4000,
        )

        self.assertLessEqual(estimate_messages_tokens(messages), 4000)
        self.assertEqual(metadata["history_messages_kept"], len(history))
        self.assertEqual(metadata["token_budget"], 4000)

    def test_required_prompt_larger_than_budget_is_rejected(self):
        with self.assertRaises(HTTPException) as raised:
            assemble_messages(
                history=[],
                user_query="Питання",
                mode="context_engineering",
                token_budget=300,
            )

        self.assertEqual(raised.exception.status_code, 422)


if __name__ == "__main__":
    unittest.main()
