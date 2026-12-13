"""Regression examples for the separate, post-hoc evaluation audit."""
import unittest
from unittest.mock import patch

from scripts import audit_saved_accuracy as audit


class SavedAccuracyTests(unittest.TestCase):
    def check_math(self, key, answer):
        with patch.dict(audit.GOLD, {"math":[r"\boxed{" + key + "}"]}):
            return audit.math_check((0, answer))

    def test_explicit_equivalent_fraction(self):
        self.assertTrue(self.check_math(r"\frac{1}{2}", r"\boxed{0.5}")[2])
        self.assertIsNone(audit.rational(r"12\frac{3}{5}"))

    def test_unfinished_work_is_not_a_box(self):
        result = self.check_math("8", "We have 8 +")
        self.assertFalse(result[2])
        self.assertNotIn("accepted_box", result[3])

    def test_terminal_equation(self):
        text = r"\begin{align*} x &= 5 + 6\sqrt{2}.\end{align*}"
        self.assertTrue(self.check_math(r"5+6\sqrt{2}", text)[2])
        self.assertFalse(self.check_math("6", text)[2])

    def test_reference_contains_a_number(self):
        self.assertFalse(self.check_math(r"\frac \pi4 + 2 - \sqrt2", r"\boxed{2}")[2])
        self.assertFalse(self.check_math("5",r"\boxed{\frac{7 \pm 5\sqrt{2}}{14}}")[2])

    def test_percent_and_fraction(self):
        self.assertTrue(audit.numeric_check("gsm8k","20%","#### 20")[2])
        self.assertFalse(audit.numeric_check("gsm8k","#### 1/8","#### 8")[2])
        self.assertFalse(audit.numeric_check("gsm8k","3 times 8 +","#### 8")[2])

    def test_review_only(self):
        self.assertIn("reference_in_tail", audit.unboxed_review("The multiple is $-99$.", "-99"))
        self.assertIn("explicit_answer_match", audit.unboxed_review("Answer: 11\nExplanation: ...", "11"))
        self.assertNotIn("explicit_answer_match", audit.unboxed_review("Answer: 11.5", "11"))
        self.assertIsNone(audit.rational("1 2"))

    def test_degrees(self):
        self.assertTrue(audit.numeric_check("aime25", r"\boxed{336}", r"336^\circ")[2])
        self.assertFalse(audit.numeric_check("aime25", r"\boxed{33}", r"336^\circ")[2])

    def test_shard_indices(self):
        cfg = dict(num_shards=3, shard_index=1)
        self.assertEqual(audit.expected_indices(cfg,9,"math"), [1,4,7])


if __name__ == "__main__":
    unittest.main()
