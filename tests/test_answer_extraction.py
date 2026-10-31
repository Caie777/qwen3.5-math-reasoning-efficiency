"""Offline stdlib-only tests; never import model dependencies or run a model.

Run from the repository root:
    python3 -B -m unittest discover -s tests -p test_answer_extraction.py -v
"""

from contextlib import redirect_stdout
from decimal import localcontext
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

# Also support `python3 -B tests/test_answer_extraction.py` without packaging.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_vllm import main as benchmark_main  # noqa: E402
from eval_gsm8k import (  # noqa: E402
    build_parser,
    extract_ground_truth,
    extract_prediction,
    main,
    normalize_number,
)


class NormalizeNumberTests(unittest.TestCase):
    def test_signed_comma_and_decimal_normalization(self):
        cases = {
            "1,234": "1234",
            "  -1,234.5000  ": "-1234.5",
            "\N{MINUS SIGN}42.00": "-42",
            "+0007.00": "7",
            ".5000": "0.5",
            "-.25": "-0.25",
            "-0.000": "0",
            "1,000,000.00": "1000000",
            "1234567890123456789012345678901234567890":
                "1234567890123456789012345678901234567890",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(normalize_number(value), expected)

    def test_simple_and_latex_fractions(self):
        cases = {
            "1/2": "0.5",
            "  -3 / 4 ": "-0.75",
            "1 / -8": "-0.125",
            "-3/-4": "0.75",
            "1,000/4": "250",
            "1.5/0.5": "3",
            r"\frac{1}{2}": "0.5",
            r"-\frac{3}{4}": "-0.75",
            r"\frac{-3}{-4}": "0.75",
            "\N{MINUS SIGN}1/2": "-0.5",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(normalize_number(value), expected)

    def test_fraction_precision_is_fixed_not_ambient(self):
        expected = "0." + "3" * 50
        with localcontext() as context:
            context.prec = 6
            self.assertEqual(normalize_number("1/3"), expected)
            self.assertEqual(normalize_number("2/6"), expected)

    def test_invalid_values_do_not_become_answers(self):
        for value in (
            "", "NaN", "Infinity", "1/0", "1/-0", "1/2/3", "1,23",
            "12,34,567", "42 dollars", "50%", "1e3", "2 + 3", "1 1/2",
            r"\frac{1}{0}", r"\frac{1}{}",
        ):
            with self.subTest(value=value):
                self.assertIsNone(normalize_number(value))


class AnswerExtractionTests(unittest.TestCase):
    def test_ground_truth_requires_last_marker(self):
        self.assertEqual(extract_ground_truth("We used 3 + 4. #### 7"), "7")
        self.assertEqual(extract_ground_truth("#### 1\nCorrection #### -2,000.50"), "-2000.5")
        self.assertIsNone(extract_ground_truth("Reasoning gives 42"))
        self.assertIsNone(extract_ground_truth("#### 42\n#### unknown"))
        self.assertIsNone(extract_ground_truth("#### 1/0"))

    def test_last_marker_beats_earlier_markers_boxes_and_trailing_numbers(self):
        text = r"#### 7 then \boxed{8}; correction #### -1,234.50 (check 99)"
        self.assertEqual(extract_prediction(text), "-1234.5")

    def test_box_beats_unmarked_final_number(self):
        self.assertEqual(extract_prediction(r"\boxed{42} checked using 999"), "42")
        self.assertEqual(extract_prediction(r"\boxed{1} then \boxed{-2.50} check 9"), "-2.5")

    def test_nested_latex_fraction_box(self):
        self.assertEqual(extract_prediction(r"Answer \boxed{\frac{3}{4}} checked 12"), "0.75")
        self.assertEqual(extract_prediction(r"Answer \boxed{-\frac{3}{4}}"), "-0.75")

    def test_missing_marker_number_falls_back_to_box(self):
        self.assertEqual(extract_prediction(r"\boxed{13} #### no answer"), "13")

    def test_invalid_box_falls_back_to_last_valid_numeric_box(self):
        self.assertEqual(extract_prediction(r"\boxed{7} then \boxed{unknown}"), "7")

    def test_last_numeric_fallback(self):
        cases = {
            "First 3, then 8, final answer is 42.": "42",
            "Cost is $1,234.50.": "1234.5",
            "Final answer: -3/4.": "-0.75",
            "Final answer: \N{MINUS SIGN}0.25.": "-0.25",
            "Half = .5": "0.5",
            "No number here": None,
            "": None,
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(extract_prediction(text), expected)

    def test_zero_denominator_is_not_numerator_or_denominator(self):
        self.assertIsNone(extract_prediction("#### 1/0"))
        self.assertIsNone(extract_prediction(r"\boxed{\frac{1}{0}}"))

    def test_canonical_values_compare_without_float_tolerance(self):
        self.assertEqual(extract_ground_truth("#### 1,000.000"), extract_prediction("#### 4000/4"))
        self.assertNotEqual(extract_ground_truth("#### 0.3"), extract_prediction("#### 0.30000000000000004"))


class EvaluationContractTests(unittest.TestCase):
    def test_cli_defaults(self):
        args = build_parser().parse_args([])
        self.assertEqual(args.model_name_or_path, "Qwen/Qwen3.5-0.8B")
        self.assertIsNone(args.adapter_path)
        self.assertEqual(args.output_prefix, "outputs/evaluation/base_eval")
        self.assertEqual((args.samples, args.seed, args.threads, args.max_new_tokens), (32, 3407, 4, 256))

    def test_cli_rejects_nonpositive_limits(self):
        for name in ("--samples", "--threads", "--max_new_tokens"):
            with self.subTest(name=name), redirect_stdout(io.StringIO()):
                with patch("sys.stderr", new=io.StringIO()), self.assertRaises(SystemExit):
                    build_parser().parse_args([name, "0"])

    def test_mocked_evaluation_writes_metrics_and_refuses_resume(self):
        # A fake module checks interface wiring without importing real common.
        fake = types.ModuleType("common")
        calls = []
        fake.configure_runtime = lambda **kwargs: calls.append(("runtime", kwargs))
        fake.gsm8k_subset = lambda split, n, seed: [
            {"sample_id": 91, "question": "one?", "answer": "reason #### 1"},
            {"sample_id": 3, "question": "two?", "answer": "reason #### 2"},
        ]
        fake.load_model = lambda model, adapter_path: (
            calls.append(("load", model, adapter_path)) or "model", "tokenizer"
        )
        fake.math_prompt = lambda question: question + '\nPlease solve step by step and end with "#### <number>".'
        outputs = iter([
            {"text": "#### 1.00", "prompt_tokens": 10, "generated_tokens": 4,
             "latency_seconds": 0.5, "tokens_per_second": 8.0},
            {"text": "no answer", "prompt_tokens": 11, "generated_tokens": 8,
             "latency_seconds": 1.5, "tokens_per_second": 8 / 1.5},
        ])

        def generate(model, tokenizer, prompt, max_new_tokens):
            self.assertEqual((model, tokenizer, max_new_tokens), ("model", "tokenizer", 8))
            self.assertTrue(prompt.endswith('end with "#### <number>".'))
            return next(outputs)

        def write_json(path, obj):
            Path(path).write_text(json.dumps(obj), encoding="utf-8")

        fake.generate = generate
        fake.write_json = write_json
        with tempfile.TemporaryDirectory() as directory:
            prefix = str(Path(directory) / "eval")
            argv = ["--output_prefix", prefix, "--samples", "2",
                    "--max_new_tokens", "8", "--adapter_path", "adapter"]
            with patch.dict(sys.modules, {"common": fake}), redirect_stdout(io.StringIO()):
                self.assertEqual(main(argv), 0)
                rows = [json.loads(line) for line in Path(prefix + "_2.jsonl").read_text().splitlines()]
                summary = json.loads(Path(prefix + "_summary.json").read_text())
                self.assertEqual([row["sample_id"] for row in rows], [91, 3])
                self.assertEqual([row["correct"] for row in rows], [True, False])
                self.assertEqual([row["limit_hit"] for row in rows], [False, True])
                self.assertEqual([row["possible_truncation"] for row in rows], [False, True])
                self.assertTrue(all("truncated" not in row for row in rows))
                self.assertEqual(summary["config"]["sample_ids"], [91, 3])
                self.assertEqual(summary["config"]["adapter_path"], "adapter")
                self.assertEqual((summary["correct"], summary["total"], summary["accuracy"]), (1, 2, 0.5))
                self.assertEqual(summary["total_generation_seconds"], 2.0)
                self.assertEqual(summary["output_tokens"], 12)
                self.assertEqual((summary["limit_hit"], summary["possible_truncation"]), (1, 1))
                self.assertNotIn("truncated", summary)
                self.assertIn("possible_truncation", summary["truncation_rule"])
                self.assertIn("conservative proxy", summary["truncation_rule"])
                self.assertIn("not proof that the answer was cut off", summary["truncation_rule"])
                with patch("sys.stderr", new=io.StringIO()), self.assertRaises(SystemExit):
                    main(argv)
            self.assertEqual(calls[0], ("runtime", {"threads": 4, "seed": 3407}))
            self.assertEqual(calls[1], ("load", "Qwen/Qwen3.5-0.8B", "adapter"))


class BenchmarkContractTests(unittest.TestCase):
    def test_method_records_actual_requests_with_mocked_http(self):
        def fake_open(request, timeout):
            body = ({"data": [{"id": "mvp"}]} if isinstance(request, str) else
                    {"choices": [{"message": {"content": "84"}}],
                     "usage": {"prompt_tokens": 10, "completion_tokens": 2}})
            response = io.BytesIO(json.dumps(body).encode())
            response.status = 200
            return response

        opener = types.SimpleNamespace(open=fake_open)
        for requests in (4, 6):
            with self.subTest(requests=requests), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "benchmark.json"
                argv = ["benchmark_vllm.py", "--model_source", "mock-model",
                        "--dtype", "float32", "--output", str(output), "--skip_long_prompt"]
                if requests != 4:
                    argv.extend(["--requests", str(requests)])
                with patch("sys.argv", argv), patch(
                    "benchmark_vllm.urllib.request.build_opener", return_value=opener
                ), redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as exit_status:
                    benchmark_main()
                self.assertEqual(exit_status.exception.code, 0)
                result = json.loads(output.read_text())
                self.assertEqual(result["method"],
                                 f"non-streaming; one warmup; {requests} requests/case; "
                                 "token counts from HTTP usage only")
                self.assertTrue(all(len(case["requests"]) == requests for case in result["cases"]))


if __name__ == "__main__":
    unittest.main()
