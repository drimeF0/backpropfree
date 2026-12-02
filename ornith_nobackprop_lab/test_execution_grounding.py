"""Synthetic fixtures for the document-to-REPL and rollout boundaries."""
import unittest
from types import SimpleNamespace

from o1_verifiable_rl import _tokenize_rollouts
from universal_sandbox import check_generated_exercise, run_code_in_sandbox, score_code_dense_in_sandbox
from universal_sft import _clean_derivation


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

    def test_fixture_assignments_and_final_answer(self):
        tests = "actual = helper(2)\nassert actual == 3"
        self.assertEqual(check_generated_exercise(self.code, tests, self.module), ("helper", ""))
        tests_imp = "from arithmetic_fixture import increment\nassert helper(2) != increment(0)\nassert isinstance(helper(2), int)"
        self.assertEqual(check_generated_exercise(self.code, tests_imp, self.module), ("helper", ""))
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

    def test_dense_code_reward_tiers(self):
        tests = "res = helper(2)\nassert res == 3\nassert helper(5) == 6"
        r_syn, ok0 = score_code_dense_in_sandbox("def helper(", tests, "helper", self.module, self.source)
        self.assertEqual((r_syn, ok0), (0.0, False))
        r_nocall, ok1 = score_code_dense_in_sandbox("def helper(x): return x + 1", tests, "helper", self.module, self.source)
        self.assertEqual((round(r_nocall, 2), ok1), (0.8, False))
        r_fail, ok2 = score_code_dense_in_sandbox("from arithmetic_fixture import increment\ndef helper(x): return increment(x) + 9", tests, "helper", self.module, self.source)
        self.assertEqual((round(r_fail, 2), ok2), (0.7, False))
        r_pass, ok3 = score_code_dense_in_sandbox(self.code, tests, "helper", self.module, self.source)
        self.assertEqual((round(r_pass, 2), ok3), (1.0, True))


if __name__ == "__main__":
    unittest.main()
