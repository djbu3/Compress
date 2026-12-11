"""End-to-end CLI contract tests using temporary files and offline judgments.

No test contacts a model provider or reads an original research dataset.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
CONTEXT = "cli-test: permitted-evidence-v1; rubric-v1; offline-fixture"


def jsonl(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")) + "\n"


def problem(*, combined_known=False):
    facts = [
        {"id": "city", "text": "철수 lives in Seoul.", "sessions": ["s1"]},
        {"id": "dog", "text": "Maria has a dog.", "sessions": ["s1"]},
    ]
    records = {
        "city_record": {"text": facts[0]["text"], "sessions": ["s1"],
                        "fact_ids": ["city"], "source_ids": ["turn_1"],
                        "entities": ["철수"], "hashtags": ["#home"]},
        "dog_record": {"text": facts[1]["text"], "sessions": ["s1"],
                       "fact_ids": ["dog"], "source_ids": ["turn_2"],
                       "entities": ["Maria"], "hashtags": ["#pet"]},
        "combined": {"text": "철수 lives in Seoul; Maria has a dog.",
                     "sessions": ["s1"], "fact_ids": ["city", "dog"],
                     "source_ids": ["turn_1", "turn_2"],
                     "entities": ["철수", "Maria"], "hashtags": ["#home", "#pet"]},
    }
    labels = [
        {"candidate_id": "city_record", "fact_id": "city", "label": "ENTAILED"},
        {"candidate_id": "city_record", "fact_id": "dog", "label": "ABSENT"},
        {"candidate_id": "dog_record", "fact_id": "city", "label": "ABSENT"},
        {"candidate_id": "dog_record", "fact_id": "dog", "label": "ENTAILED"},
    ]
    if combined_known:
        labels.extend(oracle_fixture())
    return {
        "context": CONTEXT,
        "header": {"group_id": "cli-fixture", "sessions": {"s1": "2026-12-11"}},
        "facts": facts,
        "candidates": [{"id": cid, "record": record, "grounded_context": CONTEXT}
                       for cid, record in records.items()],
        "labels": labels,
        "baseline_ids": ["city_record", "dog_record"],
    }


def oracle_fixture():
    return [{"candidate_id": "combined", "fact_id": fid, "label": "ENTAILED"}
            for fid in ("city", "dog")]


class CliIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="compress-cli-test-")
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)
        self.input = self.work / "problem.json"

    def write_json(self, path, value):
        path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")

    def run_cli(self, *args, import_prefix=None):
        env = dict(os.environ)
        paths = ([str(import_prefix)] if import_prefix else []) + [str(SRC)]
        if env.get("PYTHONPATH"):
            paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(paths)
        return subprocess.run([sys.executable, "-m", "compress_memory", *map(str, args)],
                              cwd=self.work, env=env, text=True, capture_output=True,
                              timeout=30)

    def assert_input_error(self, result):
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertTrue(result.stderr.strip(), "Input errors should explain the problem")
        self.assertNotIn("Traceback", result.stdout + result.stderr)

    def parse_stdout(self, result):
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return json.loads(result.stdout)

    def test_solve_writes_complete_json_and_recomputable_utf8_cost(self):
        source = problem(combined_known=True)
        self.write_json(self.input, source)
        output = self.work / "result.json"
        result = self.run_cli("solve", self.input, "--output", output,
                              "--measure", "utf8-bytes")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        saved = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(saved["schema_version"], 1)
        self.assertEqual(saved["selected_ids"], ["combined"])
        self.assertEqual(saved["records"], [source["candidates"][2]["record"]])
        self.assertEqual(saved["header"], source["header"])
        expected_stream = jsonl(saved["header"]) + "".join(jsonl(r) for r in saved["records"])
        self.assertEqual(saved["memory_jsonl"], expected_stream)
        self.assertEqual(saved["serialized_cost"], len(expected_stream.encode("utf-8")))
        expected_records = sum(len(jsonl(r).encode("utf-8")) for r in saved["records"])
        self.assertEqual(saved["record_cost"], expected_records)
        self.assertGreater(saved["serialized_cost"], saved["record_cost"])
        self.assertGreater(saved["serialized_cost"], len(expected_stream))
        self.assertEqual(saved["cost_unit"], "UTF-8 bytes")
        self.assertEqual(saved["verification_mode"], "known-labels")
        self.assertEqual(saved["deployment_audit"], "not_run")
        self.assertEqual(saved["attempted_pair_checks"], 0)
        self.assertEqual(saved["gap"], 0)
        self.assertEqual(saved["status"], "closed")
        self.assertEqual(json.loads(self.input.read_text(encoding="utf-8")), source)

    def test_unknown_labels_keep_feasible_baseline_and_open_bound(self):
        self.write_json(self.input, problem())
        saved = self.parse_stdout(self.run_cli("solve", self.input))
        self.assertEqual(set(saved["selected_ids"]), {"city_record", "dog_record"})
        self.assertEqual(saved["verification_mode"], "known-labels")
        self.assertEqual(saved["status"], "partial")
        self.assertGreater(saved["gap"], 0)
        self.assertLess(saved["optimistic_record_cost"], saved["record_cost"])
        self.assertEqual(saved["attempted_pair_checks"], 0)

    def test_static_oracle_replay_improves_only_with_sufficient_pair_budget(self):
        self.write_json(self.input, problem())
        fixture = self.work / "oracle.json"
        self.write_json(fixture, oracle_fixture())
        common = ("solve", self.input, "--oracle-labels", fixture, "--batch-size", "8")
        limited = self.parse_stdout(self.run_cli(*common, "--pair-budget", "1"))
        complete = self.parse_stdout(self.run_cli(*common, "--pair-budget", "2"))
        self.assertEqual(set(limited["selected_ids"]), {"city_record", "dog_record"})
        self.assertEqual(limited["attempted_pair_checks"], 1)
        self.assertEqual(limited["status"], "partial")
        self.assertEqual(complete["selected_ids"], ["combined"])
        self.assertEqual(complete["attempted_pair_checks"], 2)
        self.assertEqual(complete["status"], "closed")
        self.assertLess(complete["serialized_cost"], limited["serialized_cost"])
        self.assertEqual(complete["verification_mode"], "offline-label-replay")
        self.assertEqual(complete["deployment_audit"], "not_run")

    def test_missing_oracle_pair_remains_unknown_instead_of_being_assumed_true(self):
        self.write_json(self.input, problem())
        fixture = self.work / "oracle.json"
        self.write_json(fixture, oracle_fixture()[:1])
        saved = self.parse_stdout(self.run_cli("solve", self.input, "--oracle-labels", fixture,
                                               "--pair-budget", "10"))
        self.assertEqual(set(saved["selected_ids"]), {"city_record", "dog_record"})
        self.assertEqual(saved["status"], "partial")
        self.assertEqual(saved["attempted_pair_checks"], 2)

    def test_bad_json_and_missing_files_fail_without_traceback(self):
        missing = self.run_cli("solve", self.work / "missing.json")
        self.assert_input_error(missing)
        self.input.write_text('{"broken":', encoding="utf-8")
        self.assert_input_error(self.run_cli("solve", self.input))
        # Duplicate object keys must not silently overwrite an evidence field.
        valid_json = json.dumps(problem(), ensure_ascii=False)
        self.input.write_text('{"context":"shadowed",' + valid_json[1:], encoding="utf-8")
        self.assert_input_error(self.run_cli("solve", self.input))

    def test_invalid_schema_and_labels_are_rejected(self):
        cases = {}
        missing_header = problem()
        del missing_header["header"]
        cases["missing header"] = missing_header
        unknown_id = problem()
        unknown_id["labels"][0]["candidate_id"] = "does-not-exist"
        cases["unknown label id"] = unknown_id
        duplicate_pair = problem()
        duplicate_pair["labels"].append(copy.deepcopy(duplicate_pair["labels"][0]))
        cases["duplicate pair"] = duplicate_pair
        invalid_label = problem()
        invalid_label["labels"][0]["label"] = "SUPPORTED"
        cases["invalid label"] = invalid_label
        bad_context = problem()
        bad_context["candidates"][0]["grounded_context"] = "another-evidence-context"
        cases["grounding context mismatch"] = bad_context
        unknown_scope = problem()
        unknown_scope["facts"][0]["sessions"] = ["missing_session"]
        cases["missing session date"] = unknown_scope
        wrong_cost = problem()
        wrong_cost["candidates"][0]["cost"] = 1
        cases["declared cost mismatch"] = wrong_cost
        for description, source in cases.items():
            with self.subTest(case=description):
                self.write_json(self.input, source)
                self.assert_input_error(self.run_cli("solve", self.input))

    def test_invalid_budgets_and_no_oracle_are_explicit_input_errors(self):
        self.write_json(self.input, problem())
        for args in [("--pair-budget", "-1"), ("--batch-size", "0"),
                     ("--pair-budget", "1")]:
            with self.subTest(args=args):
                self.assert_input_error(self.run_cli("solve", self.input, *args))

    def test_output_cannot_overwrite_problem_or_oracle(self):
        self.write_json(self.input, problem())
        original = self.input.read_bytes()
        self.assert_input_error(self.run_cli("solve", self.input, "--output", self.input))
        self.assertEqual(self.input.read_bytes(), original)
        fixture = self.work / "oracle.json"
        self.write_json(fixture, oracle_fixture())
        original_oracle = fixture.read_bytes()
        self.assert_input_error(self.run_cli("solve", self.input, "--oracle-labels", fixture,
                                             "--pair-budget", "2", "--output", fixture))
        self.assertEqual(fixture.read_bytes(), original_oracle)
        self.assertEqual(self.input.read_bytes(), original)

    def test_missing_tokenizer_dependency_reports_actionable_error(self):
        self.write_json(self.input, problem())
        shim = self.work / "missing-tokenizer"
        shim.mkdir()
        (shim / "tiktoken.py").write_text(
            "raise ModuleNotFoundError(\"No module named 'tiktoken'\", name='tiktoken')\n",
            encoding="utf-8")
        result = self.run_cli("solve", self.input, "--measure", "cl100k_base",
                              import_prefix=shim)
        self.assert_input_error(result)
        self.assertIn("tiktoken", result.stderr.lower())
        self.assertRegex(result.stderr.lower(), r"install|tokens")


if __name__ == "__main__":
    unittest.main()
