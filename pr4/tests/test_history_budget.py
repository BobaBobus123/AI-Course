import os
import unittest

os.environ["LLM_API_KEY"] = "test-key"

from app.inference import estimate_messages_tokens, trim_history_to_budget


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


if __name__ == "__main__":
    unittest.main()
