"""Guard both sides of every spatial interval without requiring Apple Silicon."""
import unittest

import numpy as np

from scripts.vpto_perf_gs_actor import _plain


class ActionMask(unittest.TestCase):
    def test_each_action_and_mixed_masks(self):
        for action in range(286):
            mask = np.zeros(286, dtype=bool)
            mask[action] = True
            expected = 180 <= action <= 186 or action >= 206
            self.assertEqual(_plain(mask), expected, action)
            mask[181] = True
            self.assertEqual(_plain(mask), expected, action)
            mask[108] = True
            self.assertFalse(_plain(mask))

    def test_bad_masks(self):
        for mask in (None, np.zeros(286), np.zeros((1, 286), bool), np.ones(285, bool)):
            with self.assertRaises(ValueError):
                _plain(mask)
