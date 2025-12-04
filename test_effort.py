import unittest
import numpy as np
import effort as e


class EffortTests(unittest.TestCase):
    def test_radius(self):
        samples = np.array([[3, 4, 0], [-3, -4, 0]])
        self.assertEqual(e.radial(samples.mean(0, keepdims=True))[0, 3], 0)
        self.assertEqual(e.radial(samples)[:, 3].mean(), 5)
        for x in ([[1, 2]], [[1e308]*3], [[np.nan]*3]):
            with self.assertRaises(ValueError):
                e.radial(x)

    def test_partition(self):
        y = [0, 1, 0, 1]
        self.assertEqual(e.partition(y, [1, 1, 2, 2], [2])[1].tolist(), [False]*2+[True]*2)
        for groups, held in [([1]*4, [1]), (y, [0]), (y, [2]), ([1, 2], [2])]:
            with self.assertRaises(ValueError):
                e.partition(y, groups, held)

    def test_scaler_ignores_holdout(self):
        for flag in (True, False):
            m, _ = e.fit([[1], [3], [999], [999]], [0, 1]*2, [1, 1, 2, 2], [2], flag)
            self.assertEqual(m[0].mean_[0], 2)
            self.assertEqual(m[1].class_weight, "balanced" if flag else None)

    def test_ranking_can_hide_every_miss(self):
        r = e.metrics([0, 1], [0, 0], ["W", "H"], [-2, -1])
        self.assertEqual((r["auc"], r["recall"], r["f1"], r["precision"]), (1, 0, 0, None))
        self.assertEqual(r["correct_by_code"]["H"], 0)
        with self.assertRaises(ValueError):
            e.metrics([0, 1], [0, 2], ["W", "H"])
