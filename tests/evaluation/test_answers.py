"""Per-task answer checking: numeric, symbolic equivalence, deterministic MC.

Every test asserts the RECORDED method/fidelity, because a silently degraded
checker is exactly the failure mode this module exists to prevent.
"""
import unittest

from tests.evaluation.support import ROOT  # noqa: F401  (sys.path side effect)

from efficient_llm.evaluation import answers


class NumericTests(unittest.TestCase):
    def test_verified_legacy_extraction_is_reused(self):
        self.assertTrue(answers.legacy_available())
        self.assertEqual(answers.extract_gsm8k_ground_truth("steps #### 0.50"), "0.5")
        self.assertEqual(answers.extract_gsm8k_prediction("answer: \\boxed{\\frac{1}{2}}"), "0.5")
        self.assertIn("legacy_gsm8k", answers.grading_method_for_numeric())

    def test_exact_decimal_equality_not_float(self):
        self.assertTrue(answers.numeric_equal("0.1", "0.1"))
        self.assertFalse(answers.numeric_equal("0.1", "0.10000000000000001"))
        # Callers compare canonical strings, which the extractor already normalises.
        self.assertEqual(answers.extract_gsm8k_prediction("#### 2.000"), "2")

    def test_none_never_matches(self):
        self.assertFalse(answers.numeric_equal("2", None))
        self.assertFalse(answers.numeric_equal(None, "2"))

    def test_division_and_zero_denominator(self):
        self.assertEqual(answers.extract_gsm8k_prediction("#### 3/4"), "0.75")
        self.assertIsNone(answers.extract_gsm8k_prediction("#### 1/0"))


class MathEquivalenceTests(unittest.TestCase):
    def test_method_is_recorded_and_matches_environment(self):
        """A MATH verdict always states which checker decided it."""
        verdict = answers.math_equal(r"\frac{1}{2}", r"0.5")
        self.assertTrue(verdict.correct)
        self.assertEqual(verdict.sympy_available, answers.sympy_available())
        self.assertEqual(verdict.math_verify_available, answers.math_verify_available())
        # Any of the layered checkers is acceptable, but never a silent guess.
        self.assertIn(verdict.method, (answers.METHOD_MATH_VERIFY, answers.METHOD_SYMPY,
                                       answers.METHOD_RATIONAL, answers.METHOD_EXACT_STRING))
        self.assertNotEqual(verdict.fidelity, answers.FIDELITY_LOW)

    def test_exact_string_short_circuit_is_safe(self):
        """Identical text is equal for any answer shape, and never a false positive."""
        for value in (r"(6,31,-1)", r"(3,4]", r"90^\circ", r"\begin{pmatrix} 1 & 2 \end{pmatrix}"):
            with self.subTest(value=value):
                verdict = answers.math_equal(value, value)
                self.assertTrue(verdict.correct)
                self.assertEqual(verdict.fidelity, answers.FIDELITY_EXACT)

    def test_spacing_false_negatives_from_math_dev(self):
        for sample_id, reference, prediction in (
            (306, r"10x \sqrt{21x}", r"10x\sqrt{21x}"),
            (4577, "1,i,-i", "1, i, -i"),
        ):
            with self.subTest(sample_id=sample_id):
                verdict = answers.check_math(reference, rf"\boxed{{{prediction}}}")
                self.assertTrue(verdict["correct"])
                self.assertEqual(verdict["method"], answers.METHOD_EXACT_STRING)
                self.assertIn("spacing normalization", verdict["detail"])

    def test_narrow_spacing_does_not_create_false_positives(self):
        for reference, prediction in (
            (r"10x \sqrt{21x}", r"10x\sqrt{22x}"),
            (r"10x \sqrt{21x}", r"10x\sqrt{21x}+1"),
            ("1,i,-i", "1, i, i"),
            ("1,i,-i", "1, i"),
            ("1,12,-i", "1, 1 2, -i"),
        ):
            with self.subTest(reference=reference, prediction=prediction):
                self.assertFalse(answers.math_equal(reference, prediction).correct)

    def test_exact_rational_equivalence_without_sympy(self):
        for reference, prediction in ((r"\frac{1}{2}", r"0.5"), (r"2^{3}", "8"), (r"\frac12", r"\frac{2}{4}"),
                                      (r"1+2*3", "7"), (r"(1+2)*3", "9")):
            with self.subTest(reference=reference, prediction=prediction):
                self.assertTrue(answers.math_equal(reference, prediction).correct)

    def test_different_values_are_not_equal(self):
        self.assertFalse(answers.math_equal(r"\frac{1}{2}", "0.6").correct)
        self.assertFalse(answers.math_equal("8", "9").correct)

    def test_irrational_answer_is_unparsable_not_string_matched(self):
        verdict = answers.math_equal(r"\sqrt{2}", "1.41421356")
        if answers.sympy_available():
            self.assertEqual(verdict.method, answers.METHOD_SYMPY)
        else:
            self.assertEqual(verdict.method, "unparsable")
            self.assertEqual(verdict.fidelity, answers.FIDELITY_LOW)
            self.assertFalse(verdict.correct)

    def test_degraded_policy_must_be_explicit_to_string_match(self):
        strict = answers.math_equal(r"\sqrt{2}", "3", degraded_policy="rational_only")
        self.assertFalse(strict.correct)
        loose = answers.math_equal(r"\sqrt{2}", r"\sqrt{2}", degraded_policy="normalized_string")
        self.assertTrue(loose.correct)

    def test_truncating_parser_never_creates_a_false_positive(self):
        """Regression: math_verify alone called `X` equal to `X+1` for several shapes.

        Its parser silently drops a tail (`90^\\circ+1` -> `[90,'90']`), so a
        truncation guard must reject the "equal" verdict.
        """
        for reference, prediction in ((r"90^\circ", r"90^\circ+1"),
                                      (r"3\sqrt{13}", r"3\sqrt{13}+1"),
                                      (r"6 - 5i", r"6 - 5i+1"),
                                      (r".0000672", r".0000672+1"),
                                      (r"10,\!080", r"10,\!080+1")):
            with self.subTest(reference=reference):
                self.assertFalse(answers.math_equal(reference, prediction).correct)

    def test_container_shape_must_match(self):
        self.assertTrue(answers.math_equal(r"(3,4]", r"(3, 4]").correct)
        self.assertFalse(answers.math_equal(r"(3,4]", r"[3,4]").correct)
        self.assertFalse(answers.math_equal(r"(6,31,-1)", r"(6,31,1)").correct)

    def test_substring_is_never_equal(self):
        self.assertFalse(answers.math_equal("2", "12").correct)
        self.assertFalse(answers.math_equal("5", "15").correct)

    def test_invalid_policy_is_refused(self):
        with self.assertRaisesRegex(ValueError, "degraded_policy"):
            answers.math_equal("1", "1", degraded_policy="whatever")

    def test_empty_prediction_is_never_correct(self):
        for value in (None, "", "   "):
            with self.subTest(prediction=value):
                self.assertFalse(answers.math_equal("5", value).correct)

    def test_boxed_extraction(self):
        self.assertEqual(answers.extract_math_prediction(r"so $\\boxed{12}$"), "12")
        self.assertEqual(answers.extract_math_prediction(r"\boxed{\frac{1}{2}}"), r"\frac{1}{2}")
        self.assertEqual(answers.extract_math_ground_truth(r"solution \boxed{7}"), "7")

    def test_checker_label_is_honest_about_fidelity(self):
        label = answers.math_checking_label()
        self.assertIn("sympy_available", label)
        self.assertIn("note", label)
        if not label["sympy_available"]:
            self.assertIn("exact rational", label["note"])


class MultipleChoiceTests(unittest.TestCase):
    def test_letter_extraction_priorities(self):
        self.assertEqual(answers.extract_mc_letter("The answer is C.", 4), "C")
        self.assertEqual(answers.extract_mc_letter("(D)", 4), "D")
        self.assertEqual(answers.extract_mc_letter("B", 4), "B")
        self.assertIsNone(answers.extract_mc_letter("I am not sure", 4))

    def test_ambiguous_letters_do_not_guess(self):
        self.assertIsNone(answers.extract_mc_letter("B or C, unclear", 4))

    def test_invalid_reference_letter_is_refused(self):
        with self.assertRaisesRegex(ValueError, "reference letter"):
            answers.mc_correct("E", "E", 4)

    def test_scoring_is_deterministic(self):
        first = answers.mc_correct("C", "The answer is C", 4)
        second = answers.mc_correct("C", "The answer is C", 4)
        self.assertEqual(first, second)
        self.assertTrue(first["correct"])
        self.assertEqual(first["method"], answers.METHOD_MC)

    def test_option_text_is_only_a_secondary_criterion(self):
        row = {"label": ["A", "B"], "text": ["wrong", "right"]}
        self.assertFalse(answers.mc_correct("B", "wrong", 2)["correct"])
        explained = answers.mc_correct("B", "wrong, but right", 2, option_texts={"A": "wrong", "B": "right"})
        self.assertTrue(explained["correct"])
        self.assertTrue(explained["text_match"])


class PolicyTests(unittest.TestCase):
    def test_policy_round_trips_json_safe(self):
        import json

        policy = answers.AnswerPolicy(math_degraded_policy="normalized_string", arc_text_fallback=True)
        json.dumps(policy.as_dict(), allow_nan=False)
        with self.assertRaises(ValueError):
            answers.AnswerPolicy(math_degraded_policy="nonsense")
        with self.assertRaises(ValueError):
            answers.AnswerPolicy(arc_text_fallback="yes")


if __name__ == "__main__":
    unittest.main()
