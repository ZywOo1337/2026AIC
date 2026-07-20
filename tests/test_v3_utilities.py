import unittest

import torch

from trisense.average_checkpoints import average_state_dicts
from trisense.tune_threshold import parse_thresholds


class V3UtilityTests(unittest.TestCase):
    def test_float_states_are_averaged_and_integer_buffers_use_first(self):
        first = {"weight": torch.tensor([1.0, 3.0]), "count": torch.tensor(2)}
        second = {"weight": torch.tensor([3.0, 5.0]), "count": torch.tensor(2)}
        averaged = average_state_dicts([first, second])
        self.assertTrue(torch.equal(averaged["weight"], torch.tensor([2.0, 4.0])))
        self.assertEqual(int(averaged["count"]), 2)
        differing_count = average_state_dicts(
            [first, {"weight": second["weight"], "count": torch.tensor(3)}]
        )
        self.assertEqual(int(differing_count["count"]), 2)

    def test_threshold_parser_sorts_and_deduplicates(self):
        self.assertEqual(parse_thresholds("0.05,0.001,0.05"), [0.001, 0.05])
        with self.assertRaises(ValueError):
            parse_thresholds("-0.1")


if __name__ == "__main__":
    unittest.main()
