import unittest

from audit import make_prompt, static_analysis, summarize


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


if __name__ == "__main__":
    unittest.main()
