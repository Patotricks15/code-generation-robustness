import unittest

from audit import has_stop_token, make_prompt, static_analysis, summarize
from study import derived, paired_effects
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

    def test_paired_effects_count_directions_and_uncertainty(self):
        rows = []
        for task, original, iterative in (("a", False, True), ("b", True, False),
                                          ("c", True, False)):
            for condition, value in ((False, original), (True, iterative)):
                rows.append({"task_id": task, "iterative": condition, "syntax_valid": value,
                             "entry_point_present": value, "ended_with_eos": value,
                             "direct_self_call": False})
        effect = paired_effects(rows, replicates=1000)["syntax_valid"]
        self.assertAlmostEqual(effect["difference"], -1 / 3)
        self.assertEqual((effect["improved"], effect["worsened"], effect["unchanged"]), (1, 2, 0))
        self.assertLessEqual(effect["bootstrap_95_percentile"][0], effect["difference"])
        self.assertGreaterEqual(effect["bootstrap_95_percentile"][1], effect["difference"])

    def test_derived_excludes_generated_text(self):
        row = {"task_id": "a", "entry_point": "f", "iterative": False,
               "syntax_valid": True, "entry_point_present": True, "direct_self_call": False,
               "ended_with_eos": True, "generated_code": "secret", "syntax_error": "secret"}
        self.assertNotIn("generated_code", derived([row], 192)[0])
        self.assertNotIn("syntax_error", derived([row], 192)[0])

    def test_paired_effects_reject_invalid_signals(self):
        row = {"task_id": "a", "iterative": False, "syntax_valid": "false",
               "entry_point_present": True, "ended_with_eos": True}
        with self.assertRaises(ValueError):
            paired_effects([row])


if __name__ == "__main__":
    unittest.main()
