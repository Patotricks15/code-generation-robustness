import unittest

from audit import has_stop_token, make_prompt, static_analysis, summarize
from visualize import paired_matrix


class StaticAuditTests(unittest.TestCase):
    def test_parse_does_not_execute_code(self):
        result = static_analysis("raise Exception('not executed')\ndef solve(x):\n return x", "solve")
        self.assertTrue(result["syntax_valid"])
        self.assertTrue(result["entry_point_present"])
        self.assertFalse(result["direct_self_call"])

    def test_markdown_and_recursion(self):
        result = static_analysis("```python\ndef f(x):\n return f(x - 1)\n```", "f")
        self.assertTrue(result["syntax_valid"])
        self.assertTrue(result["direct_self_call"])
        self.assertFalse(static_analysis("def broken(:", "broken")["syntax_valid"])

    def test_constraint_is_paired_with_same_task(self):
        item = {"prompt": "def f(x):\n    pass"}
        self.assertNotIn("Do not use recursion", make_prompt(item, False))
        self.assertIn("Do not use recursion", make_prompt(item, True))
        self.assertIn(item["prompt"], make_prompt(item, True))

    def test_missing_pair_rejected(self):
        with self.assertRaises(ValueError):
            summarize([{"task_id": "one", "iterative": False}], 1, 20)

    def test_generation_can_stop_on_any_configured_eos_token(self):
        self.assertTrue(has_stop_token([2, 151643], [151645, 151643]))
        self.assertFalse(has_stop_token([2, 3], [151645, 151643]))
        with self.assertRaises(ValueError):
            has_stop_token([2], [])

    def test_matrix_requires_matching_paired_tasks(self):
        short = [{"task_id": "HumanEval/1", "iterative": False, "syntax_valid": True},
                 {"task_id": "HumanEval/1", "iterative": True, "syntax_valid": False}]
        long = [{"task_id": "HumanEval/1", "iterative": False, "syntax_valid": False},
                {"task_id": "HumanEval/1", "iterative": True, "syntax_valid": True}]
        tasks, matrix = paired_matrix(short, long, "syntax_valid")
        self.assertEqual(tasks, ["HumanEval/1"])
        self.assertEqual(matrix.tolist(), [[1, 0, 0, 1]])
        with self.assertRaises(ValueError):
            paired_matrix(short, long[:1], "syntax_valid")


if __name__ == "__main__":
    unittest.main()
