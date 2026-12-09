import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.llm import (
    NO_INFORMATION_TEXT,
    _parse_rag_response,
    generate_rag_response,
)


class ParseRagResponseTests(unittest.TestCase):
    def test_parses_plain_json(self):
        response = _parse_rag_response(
            SimpleNamespace(
                content=(
                    '{"response_text":"Перевірте статус замовлення [1].",'
                    '"found_in_base":true,"cited_source_ids":[1]}'
                )
            )
        )

        self.assertEqual(response.cited_source_ids, [1])
        self.assertTrue(response.found_in_base)

    def test_parses_json_surrounded_by_explanation_and_markdown(self):
        response = _parse_rag_response(
            SimpleNamespace(
                content=(
                    "Ось відповідь у потрібному форматі:\n```json\n"
                    '{"response_text":"Інформації немає.",'
                    '"found_in_base":false,"cited_source_ids":[]}\n```'
                )
            )
        )

        self.assertFalse(response.found_in_base)
        self.assertEqual(response.cited_source_ids, [])

    def test_extracts_typed_text_content_blocks(self):
        response = _parse_rag_response(
            SimpleNamespace(
                content=[
                    SimpleNamespace(type="text", text='{"response_text":"Немає даних.",'),
                    SimpleNamespace(
                        type="text",
                        text='"found_in_base":false,"cited_source_ids":[]}',
                    ),
                ]
            )
        )

        self.assertFalse(response.found_in_base)

    def test_rejects_json_missing_required_fields(self):
        with self.assertRaises(ValueError):
            _parse_rag_response(SimpleNamespace(content='{"answer":"Не знаю"}'))

    def test_invalid_source_id_is_replaced_with_safe_no_information_response(self):
        result = self._generate_response(
            '{"response_text":"Доставка безкоштовна [99].",'
            '"found_in_base":true,"cited_source_ids":[99]}'
        )

        self.assertFalse(result["found_in_base"])
        self.assertEqual(result["response_text"], NO_INFORMATION_TEXT)
        self.assertEqual(result["sources"], [])

    def test_found_without_any_citation_is_replaced_with_safe_response(self):
        result = self._generate_response(
            '{"response_text":"Доставка безкоштовна.",'
            '"found_in_base":true,"cited_source_ids":[]}'
        )

        self.assertFalse(result["found_in_base"])
        self.assertEqual(result["response_text"], NO_INFORMATION_TEXT)
        self.assertEqual(result["sources"], [])

    def test_valid_citation_is_returned_with_its_source(self):
        result = self._generate_response(
            '{"response_text":"Доставка займає 1–3 дні.",'
            '"found_in_base":true,"cited_source_ids":[1]}'
        )

        self.assertTrue(result["found_in_base"])
        self.assertEqual(result["sources"][0]["source_id"], 1)
        self.assertIn("[1]", result["response_text"])

    def test_wrong_model_citation_is_replaced_by_supported_source(self):
        result = self._generate_response(
            '{"response_text":"Помилка E2 означає забруднений датчик перепаду висоти або темну підлогу. Потрібно протерти датчики й вимкнути захист від падіння на темній підлозі. [2]",'
            '"found_in_base":true,"cited_source_ids":[2]}',
            chunks=[
                {
                    "context_id": 1,
                    "source": "e2.md",
                    "metadata": {"title": "Коди помилок", "updated": "2026-03-15"},
                    "section": "Коди помилок",
                    "context_text": (
                        "E2 — датчик перепаду висоти забруднений або робот стоїть "
                        "на темній підлозі. Протріть датчики."
                    ),
                },
                {
                    "context_id": 2,
                    "source": "e2.md",
                    "metadata": {"title": "Коди помилок", "updated": "2026-03-15"},
                    "section": "Коди помилок",
                    "context_text": "E3 контейнер для пилу, E4 низький заряд.",
                },
            ],
        )

        self.assertTrue(result["found_in_base"])
        self.assertEqual(result["sources"][0]["source_id"], 1)
        self.assertIn("[1]", result["response_text"])
        self.assertNotIn("[2]", result["response_text"])

    def test_citation_selector_uses_digits_and_passage_body_to_fix_table_chunk(self):
        result = self._generate_response(
            '{"response_text":"У Львові авторизований сервісний центр розташований за адресою вул. Городоцька, 120. Його робочі години: пн–пт 10:00–18:00. [1]",'
            '"found_in_base":true,"cited_source_ids":[1]}',
            chunks=[
                {
                    "context_id": 1,
                    "source": "сервісні-центри.md",
                    "metadata": {"title": "Сервісні центри та склад", "updated": "2026-08-15"},
                    "section": "Авторизовані сервісні центри",
                    "context_text": (
                        "## Авторизовані сервісні центри\n"
                        "| Місто | Адреса | Години |\n"
                        "| Кременчук | вул. Соборна, 14/1 | пн–пт 10:00–19:00 |"
                    ),
                },
                {
                    "context_id": 2,
                    "source": "сервісні-центри.md",
                    "metadata": {"title": "Сервісні центри та склад", "updated": "2026-08-15"},
                    "section": "Авторизовані сервісні центри",
                    "context_text": (
                        "| Дніпро | вул. Січеславська Набережна, 15 | пн–пт 9:00–18:00 |\n"
                        "| Львів | вул. Городоцька, 120 | пн–пт 10:00–18:00 |"
                    ),
                },
            ],
        )

        self.assertTrue(result["found_in_base"])
        self.assertEqual([s["source_id"] for s in result["sources"]], [2])
        self.assertIn("[2]", result["response_text"])
        self.assertNotIn("[1]", result["response_text"])

    def test_multiple_supported_citations_are_preserved(self):
        result = self._generate_response(
            '{"response_text":"Утримуйте кнопку на кейсі 3 секунди та оберіть Orion X2 у Bluetooth [1]. Навушники запамʼятовують до 5 пристроїв [2].",'
            '"found_in_base":true,"cited_source_ids":[1, 2]}',
            chunks=[
                {
                    "context_id": 1,
                    "source": "orion.md",
                    "metadata": {"title": "Навушники Оріон X2", "updated": "2026-05-12"},
                    "section": "Увімкнення та зʼєднання",
                    "context_text": "Утримуйте кнопку на кейсі 3 секунди та оберіть Orion X2 у списку Bluetooth-пристроїв.",
                },
                {
                    "context_id": 2,
                    "source": "orion.md",
                    "metadata": {"title": "Навушники Оріон X2", "updated": "2026-05-12"},
                    "section": "Увімкнення та зʼєднання",
                    "context_text": "Навушники запамʼятовують до 5 пристроїв і зʼєднуються з останнім використаним автоматично.",
                },
            ],
        )

        self.assertTrue(result["found_in_base"])
        self.assertEqual([s["source_id"] for s in result["sources"]], [1, 2])
        self.assertIn("[1]", result["response_text"])
        self.assertIn("[2]", result["response_text"])

    def _generate_response(self, content, chunks=None):
        message = SimpleNamespace(content=content, refusal=None)
        completion = SimpleNamespace(
            choices=[SimpleNamespace(message=message)],
            usage=SimpleNamespace(
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
            ),
        )
        client = MagicMock()
        client.chat.completions.create.return_value = completion
        if chunks is None:
            chunks = [
                {
                    "context_id": 1,
                    "source": "delivery.md",
                    "metadata": {"title": "Delivery", "updated": "2026-01-01"},
                    "section": "Shipping",
                    "context_text": "Delivery takes one to three days.",
                }
            ]

        with patch("app.llm._create_client", return_value=client):
            return generate_rag_response("How long is delivery?", chunks)


if __name__ == "__main__":
    unittest.main()
