import unittest
from unittest.mock import Mock

from llm_agent.generation import LLMGenerationManager


class SearchRowsTest(unittest.TestCase):
    def test_search_uses_its_own_question_and_answers(self):
        manager = LLMGenerationManager.__new__(LLMGenerationManager)
        manager.batch_search = Mock(return_value=["first", "second"])
        observations, _, _, searches = manager.execute_predictions(
            ["<answer>A</answer>", "<search>x</search>", "invalid", "<search>y</search>"],
            ["a", "b", "c", "d"], [["A"], ["B"], ["C"], ["D"]],
            "simulate", 0.5, active_mask=[True] * 4,
        )
        manager.batch_search.assert_called_once_with(
            ["x", "y"], ["b", "d"], [["B"], ["D"]], "simulate", 0.5
        )
        self.assertEqual(searches, [0, 1, 0, 1])
        self.assertIn("first", observations[1])
        self.assertIn("second", observations[3])

    def test_inactive_search_does_not_consume_a_result(self):
        manager = LLMGenerationManager.__new__(LLMGenerationManager)
        manager.batch_search = Mock(return_value=["active"])
        observations, _, _, _ = manager.execute_predictions(
            ["<search>x</search>", "<search>y</search>"],
            ["a", "b"], [["A"], ["B"]], "simulate", 0.5, active_mask=[False, True],
        )
        self.assertEqual(observations[0], "")
        self.assertIn("active", observations[1])
