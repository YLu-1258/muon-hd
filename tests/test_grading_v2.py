import unittest
from experiments.llama import grading_v2 as v2


class GradingV2(unittest.TestCase):
    def math(self, prediction, gold):
        return v2.grade("math", prediction, r"solution \boxed{" + gold + "}")[0]

    def test_reference_latex(self):
        self.assertFalse(self.math(r"\boxed{2}",r"\frac \pi4 + 2 - \sqrt2"))
        self.assertTrue(self.math(r"\boxed{2 + \frac{\pi}{4} - \sqrt{2}}",r"\frac \pi4 + 2 - \sqrt2"))
        self.assertTrue(self.math(r"\boxed{12/5525}",r"\frac{12}{5,\!525}"))
        self.assertTrue(self.math(r"\boxed{(7+i)/5}",r"\frac{7}{5} + \frac{1}{5} i."))
        self.assertFalse(self.math(r"\boxed{\frac{7 \pm 5\sqrt{2}}{14}}","5"))

    def test_completed_answer(self):
        self.assertTrue(self.math(r"The greatest multiple is $-99$. We can check that $-99$ is below 0.", "-99"))
        self.assertTrue(self.math(r"\begin{align*} x&=5+6\sqrt{2}.\end{align*}",r"5+6\sqrt{2}"))
        self.assertTrue(self.math(r"Thus, $g(0)=-4$.","-4"))
        self.assertTrue(self.math(r"\boxed{\frac{1}{\sqrt{3}}}",r"\frac{\sqrt{3}}{3}"))

    def test_fragments(self):
        for bad in [r"\boxed{8} and finally \boxed{9",r"\begin{align*} 3x&=8y\\", "3 * 8 +", "We have 8 items and", "answer is 1/8"]:
            self.assertFalse(self.math(bad, "8"),bad)
        self.assertFalse(self.math(r"\boxed{8} then \boxed{9}","8"))

    def test_numeric(self):
        for text, key in [("20%","20"),("#### 1,234","1234"),("#### 1/2","0.5"),
                          ("The profit is $20.00.","20"),("11\nExplanation: from the sum","11")]:
            self.assertTrue(v2.grade("gsm8k",text, "#### "+key)[0],text)
        for bad in ["#### 1/8","1 8","8 +", "1 / 8", "The cost is 8 or 9", "8/0","#### 2.8"]:
            self.assertFalse(v2.grade("gsm8k",bad,"#### 8")[0],bad)
        self.assertTrue(v2.grade("aime25",r"\boxed{336}",r"336^\circ")[0])
        self.assertTrue(v2.grade("aime24",r"\boxed{45}","045")[0])
        self.assertFalse(v2.grade("aime24","1000","1000")[0])

    def test_repetition_and_conflict(self):
        self.assertTrue(self.math(r"\boxed{4+5} = \boxed{4+5} = \boxed{4+", "9"))
        self.assertFalse(self.math(r"\boxed{4} then \boxed{5} then \boxed{4", "5"))
        self.assertFalse(self.math("We have $x=2", "2"))
        self.assertFalse(self.math("We have that there are 25", "25"))
        self.assertFalse(v2.grade("gsm8k","3\nExplanation: 12 - 3 = 9 oranges left.", "#### 3")[0])
        self.assertTrue(self.math("Answer: 1+2=3\nAnswer: 1+2=3\nAnswer: 1+", "3"))
        self.assertFalse(self.math(r"Therefore, $g(x)=10$. We can check that $8=10$, so $g(x)=8$.", "10"))

    def test_no_extraction_from_key(self):
        for gold in ("8","2","5"):
            self.assertFalse(self.math("3x = 8y and 5y = 2z, so", gold))
        with self.assertRaises(ValueError):
            v2.grade("math","2","missing box")


if __name__=="__main__":
    unittest.main()
