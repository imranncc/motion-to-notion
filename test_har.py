import unittest
import numpy as np
import har


class TableTests(unittest.TestCase):
    def test_policy(self):
        self.assertEqual([har.target(i) for i in range(1, 7)], [0, 1, 1, 0, 0, None])
        for code in (0, 7, True, 1.0, "2"):
            with self.assertRaises(ValueError):
                har.target(code)

    def test_named_projection(self):
        names = ("other", *har.AXES[::-1], "other")
        self.assertEqual(har.select(names, [[9, 3, 2, 1, 8]]).tolist(), [[1, 2, 3]])
        for schema, x in [(har.AXES[:2], [[1, 2]]), (har.AXES, [[1, 2]]),
                          ((*har.AXES, har.AXES[0]), [[1]*4]), (har.AXES, [[np.nan]*3])]:
            with self.assertRaises(ValueError):
                har.select(schema, x)

    def test_exclusion(self):
        rows = np.arange(9).reshape(3, 3)
        batch = har.table(har.AXES, rows, [2, 6, 5], [7, 8, 9])
        self.assertEqual([a.tolist() for a in batch],
                         [[[0, 1, 2], [6, 7, 8]], [1, 0], [7, 9], [2, 5]])
        for codes in ([1], [6]*3):
            with self.assertRaises(ValueError):
                har.table(har.AXES, rows, codes, [1]*3)

    def test_counts(self):
        a = har.fixture([0, 1])
        self.assertEqual(np.bincount(a.y).tolist(), [52, 16])
        np.testing.assert_array_equal(a.x[:34], har.fixture([0]).x)
        self.assertFalse(np.array_equal(a.x[:34], a.x[34:]))
