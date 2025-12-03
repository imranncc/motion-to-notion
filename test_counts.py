import unittest
import numpy as np
from stress import compare


class SupportTests(unittest.TestCase):
    def test_equal_row_totals_can_hide_impossible_counts(self):
        good = np.eye(4, dtype=int)
        for first in ([2, -1, 0, 0], [.5, .5, 0, 0]):
            bad = np.array([first, *good[1:]])
            for left, right in ((bad, good), (good, bad)):
                with self.assertRaisesRegex(ValueError, "integer counts"):
                    compare({"1": left}, {"1": right})
        self.assertEqual(compare({"1": good}, {"1": good})["1"]["delta"], 0)
