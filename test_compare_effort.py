import unittest
import compare_effort as c
import har


class CompareTests(unittest.TestCase):
    def test_fixed_population(self):
        train = har.fixture(range(4))
        with self.assertRaises(ValueError):
            c.named(train, har.fixture([3, 4]))
        results = c.named(train, har.fixture([4, 5]))
        self.assertEqual(len(results), 4)
        for row in results.values():
            self.assertEqual(list(map(sum, row["counts"])), [52, 16])
            self.assertEqual(set(row["correct_by_code"]), set("12345"))
            self.assertLessEqual(sum(row["support"]), 136)

    def test_matched_windows(self):
        rows = c.pi()
        self.assertIsNone(rows["activity"]["auc"])
        for row in rows.values():
            self.assertEqual(list(map(sum, row["counts"])), [40, 40])
            self.assertEqual(set(row["correct_by_code"]), set("SWRH"))
