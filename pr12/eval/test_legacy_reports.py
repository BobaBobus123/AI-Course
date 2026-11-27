import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import agreement
import compare
import report


class LegacyReportTests(unittest.TestCase):
    def test_grouped_attempts_normalize_for_comparison(self):
        run = report.normalize_run({
            "meta": {
                "label": "old-run",
                "target": "drafts",
                "prompt_version": "v1",
                "model": "model-a",
                "judge_model": "judge-a",
                "cases_hash": "short-hash",
                "k": 2,
            },
            "results": [{
                "id": "e01",
                "kind": "edge",
                "attempts": [
                    {
                        "attempt": 1,
                        "passed": True,
                        "status": "ok",
                        "checks": [{"name": "language", "passed": True}],
                        "judge": {
                            "passed": True,
                            "criteria": [{"id": "tone", "passed": True}],
                        },
                    },
                    {
                        "attempt": 2,
                        "passed": False,
                        "status": "ok",
                        "checks": [{"name": "language", "passed": False}],
                        "judge": {
                            "passed": True,
                            "criteria": [{"id": "tone", "passed": True}],
                        },
                    },
                ],
            }],
        })

        self.assertEqual(run["meta"]["config"]["model"], "model-a")
        self.assertEqual(run["meta"]["cases_sha256"], "short-hash")
        self.assertEqual(len(run["results"]), 2)
        summary = report.summarize(run)["edge"]
        self.assertEqual(summary["pass_all"], 0)
        self.assertEqual(summary["pass_any"], 1)
        self.assertEqual(summary["flaky"], 1)

    def test_human_labels_list_is_read_for_agreement(self):
        run = report.normalize_run({
            "meta": {"k": 1, "judge_model": "judge-a"},
            "results": [{
                "id": "n01",
                "kind": "normal",
                "attempts": [{
                    "attempt": 1,
                    "passed": True,
                    "status": "ok",
                    "checks": [],
                    "judge": {
                        "passed": True,
                        "criteria": [{"id": "tone", "passed": True}],
                    },
                }],
            }],
        })
        labels = {
            "items": [{
                "case_id": "n01",
                "attempt": 1,
                "human": {"tone": False},
            }],
        }
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            agreement.agreement(run, labels)
        self.assertIn("суддя так / ви ні", output.getvalue())
        self.assertIn("tone", output.getvalue())
        self.assertIn("0%", output.getvalue())

    def test_comparison_uses_only_shared_cases_for_partial_runs(self):
        before = report.normalize_run({
            "meta": {"k": 1, "cases_hash": "full"},
            "cases": [
                {"id": "n01", "kind": "normal"},
                {"id": "e01", "kind": "edge"},
            ],
            "results": [
                {"id": "n01", "attempt": 1, "passed": True, "checks": [],
                 "output": {"status": "ok"}},
                {"id": "e01", "attempt": 1, "passed": False,
                 "checks": [{"name": "excluded_failure", "passed": False}],
                 "output": {"status": "ok"}},
            ],
        })
        after = report.normalize_run({
            "meta": {"k": 1, "cases_hash": "subset"},
            "cases": [{"id": "n01", "kind": "normal"}],
            "results": [
                {"id": "n01", "attempt": 1, "passed": False,
                 "checks": [{"name": "shared_failure", "passed": False}],
                 "output": {"status": "error"}},
            ],
        })
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            compare.compare(before, after)
        rendered = output.getvalue()
        self.assertIn("normal", rendered)
        self.assertNotIn("edge", rendered)
        self.assertIn("1/1", rendered)
        self.assertIn("shared_failure", rendered)
        self.assertNotIn("excluded_failure", rendered)

    def test_case_kinds_are_loaded_only_for_matching_dataset_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cases_path = root / "eval" / "cases" / "agent.json"
            cases_path.parent.mkdir(parents=True)
            cases_path.write_text(
                json.dumps([{"id": "g01", "kind": "normal"}]),
                encoding="utf-8",
            )
            run_path = root / "eval" / "runs" / "run.json"
            run_path.parent.mkdir(parents=True)
            run_data = {
                "meta": {
                    "cases_file": "eval/cases/agent.json",
                    "cases_sha256": "stale-hash",
                },
                "results": [{
                    "id": "g01",
                    "attempt": 1,
                    "passed": True,
                    "checks": [],
                    "output": {"status": "ok"},
                }],
            }
            run_path.write_text(json.dumps(run_data), encoding="utf-8")
            stale = report.load_run(run_path)
            self.assertIsNone(stale["results"][0]["kind"])

            run_data["meta"]["cases_sha256"] = hashlib.sha256(
                cases_path.read_bytes()
            ).hexdigest()
            run_path.write_text(json.dumps(run_data), encoding="utf-8")
            current = report.load_run(run_path)
            self.assertEqual(current["results"][0]["kind"], "normal")


if __name__ == "__main__":
    unittest.main()
