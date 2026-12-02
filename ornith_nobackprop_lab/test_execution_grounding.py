"""Synthetic fixtures for the document-to-REPL and rollout boundaries."""
import unittest
from types import SimpleNamespace

from o1_verifiable_rl import _tokenize_rollouts
from universal_sandbox import check_generated_exercise, run_code_in_sandbox
from universal_sft import _clean_derivation, _exercise_sections


class ExecutionGroundingTests(unittest.TestCase):
    module = "arithmetic_fixture"
    source = "def increment(x): return x + 1"
    code = "from arithmetic_fixture import increment\ndef helper(x): return increment(x)"
    tests = "assert helper(2) == 3"

    def test_direct_executed_assertion(self):
        name, error = check_generated_exercise(self.code, self.tests, self.module)
        self.assertEqual((name, error), ("helper", ""))
        for code, test, expected in (
            (self.code, self.tests, "ok"),
            (self.code, "assert helper(2) == 7", "assertion"),
            (self.code.replace("return increment(x)", "return x + 1"), self.tests, "assertion"),
        ):
            with self.subTest(code=code, test=test):
                result = run_code_in_sandbox(code, test, name, self.module, self.source, generated_exercise=True)
                self.assertEqual(result.error_type, expected)

    def test_reject_vacuous_tests(self):
        for tests in ("assert True", "assert helper(2) == helper(2)", "if False:\n    assert helper(2) == 3"):
            with self.subTest(tests=tests):
                self.assertIsNone(check_generated_exercise(self.code, tests, self.module)[0])

    def test_closed_code_fences_and_final_line(self):
        text = f"TASK: Compute an increment.\nSOLUTION:\n```python\n{self.code}\n```\nTEST:\n```python\n{self.tests}\n```"
        self.assertEqual(_exercise_sections(text)[1:], (self.code, self.tests))
        self.assertIsNone(_exercise_sections(text[:-3]))
        power = text.replace("increment(x)", "increment(x)**2")
        self.assertIn("**2", _exercise_sections(power)[1])
        self.assertFalse(_clean_derivation("Final Answer: 3"))
        self.assertTrue(_clean_derivation("The sum is two plus one.\nFinal Answer: 3"))

    def test_preserve_sampled_tokens_at_length_limit(self):
        tokenizer = SimpleNamespace(eos_token_id=0, pad_token_id=1)
        record = dict(prompt_ids=[2, 3], completion_ids=[4, 5], advantage=1.0)
        _, _, positions, targets, counts, _ = _tokenize_rollouts(tokenizer, [record], "cpu")
        self.assertEqual((positions, targets.tolist(), counts), ([[1, 2]], [4, 5], [2]))
        record["prompt_ids"] = [2] * 321
        ids, _, positions, _, _, _ = _tokenize_rollouts(tokenizer, [record], "cpu")
        self.assertEqual((ids.shape[1], positions), (323, [[320, 321]]))


if __name__ == "__main__":
    unittest.main()
