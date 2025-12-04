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

    def test_shift(self):
        full, half = c.pi(), c.pi(.5)
        for key in ("means", "radius", "dynamic"):
            self.assertEqual(full[key]["support"], half[key]["support"])
        self.assertNotEqual(full["dynamic"]["counts"], half["dynamic"]["counts"])
        self.assertEqual(half["dynamic"]["counts"][1], [20, 20])
        self.assertEqual(half["dynamic"]["disagree"], 0)
        self.assertGreater(half["radius"]["disagree"], 0)

    def test_nested_views(self):
        rows = c.pi()
        self.assertEqual(set(rows), {"activity", "means", "radius", "dynamic", "variation", "jerk"})
        for view in ("variation", "jerk"):
            self.assertLess(rows[view]["counts"][1][0], rows["radius"]["counts"][1][0])
