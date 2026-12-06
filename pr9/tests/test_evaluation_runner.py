import os
import unittest
from unittest.mock import patch

from eval import run_comparison


class EvaluationRunnerTests(unittest.TestCase):
    def test_smoke_selects_read_only_status_case(self):
        case = run_comparison.select_smoke_case(run_comparison.load_cases())
        self.assertEqual(case["id"], "r07")
        self.assertIsNone(case["expect_action"])

    def test_smoke_refuses_dataset_without_read_only_case(self):
        with self.assertRaises(ValueError):
            run_comparison.select_smoke_case([{"id": "r01", "expect_action": {}}])

    def test_baseline_requires_fixed_date_and_no_simulated_outages(self):
        with patch.dict(
            os.environ,
            {"SHOP_TODAY": "2026-10-06", "SHOP_FAILURE_RATE": "0"},
        ):
            run_comparison.validate_baseline_environment()
        with patch.dict(
            os.environ,
            {"SHOP_TODAY": "2026-10-06", "SHOP_FAILURE_RATE": "0.3"},
        ):
            with self.assertRaises(ValueError):
                run_comparison.validate_baseline_environment()


if __name__ == "__main__":
    unittest.main()
