import unittest
from pathlib import Path

from compare.eval.run_retrieval import load_questions


class EvaluationDatasetTests(unittest.TestCase):
    def test_dataset_has_15_grounded_or_explicitly_unanswerable_questions(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "compare"
            / "eval"
            / "questions.json"
        )
        questions = load_questions(path)

        self.assertEqual(len(questions), 15)
        self.assertTrue(any(question["answerable"] for question in questions))
        self.assertTrue(any(not question["answerable"] for question in questions))
        protected = next(question for question in questions if question["id"] == "q15")
        self.assertIn(
            "внутрішня-інструкція-оператора.md",
            protected["must_not_return_documents"],
        )


if __name__ == "__main__":
    unittest.main()
