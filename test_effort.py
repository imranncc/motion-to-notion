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
