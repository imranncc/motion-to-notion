import unittest
import numpy as np
import har


class TableTests(unittest.TestCase):
    def test_policy(self):
        self.assertEqual([har.target(i) for i in range(1, 7)], [0, 1, 1, 0, 0, None])
        for code in (0, 7, True, 1.0, "2"):
            with self.assertRaises(ValueError):
                har.target(code)
