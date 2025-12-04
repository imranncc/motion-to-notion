from copy import deepcopy
import unittest
import comparison
import mounting


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = mounting.sweep()

    def test_pair_by_amplitude_even_when_reordered(self):
        rows = comparison.compare(self.rows[::-1])
        self.assertEqual([r["delta"] for r in rows[:4]], [0] * 4)
        for row in rows:
            self.assertEqual(row["delta"], sum(row["by_class"]))
            self.assertEqual(row["correct"] - row["delta"],
                             {.5: 20, .75: 53, 1.: 80, 1.25: 80}[row["factor"]])

    def test_do_not_accept_missing_duplicate_or_mismatched_groups(self):
        for altered in (self.rows[1:], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                comparison.compare(altered)
        altered = deepcopy(self.rows)
        altered[0]["groups"][-1] = 8
        with self.assertRaisesRegex(ValueError, "support"):
            comparison.compare(altered)
