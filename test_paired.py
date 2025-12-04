import unittest
import numpy as np
import paired as p
import device
import motion


class PairTests(unittest.TestCase):
    def test_policy_and_gravity(self):
        self.assertEqual(p.proxy(list("SWRH")).tolist(), [0, 0, 1, 1])
        with self.assertRaises(ValueError):
            p.proxy(["stairs"])
        x = motion.features(np.tile([0, 0, 1], (128, 1)))
        self.assertEqual(p.project([x], "radius").tolist(), [[0, 0, 1, 1]])
        with self.assertRaises(ValueError):
            p.project([x[:4]], "means")
