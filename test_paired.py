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

    def test_cancellation(self):
        z = np.tile([0., 0., 1.], (128, 1))
        x = motion.features(z)
        z[::2, 2] += .5
        z[1::2, 2] -= .5
        a, b = p.dynamic([x, motion.features(z)])
        np.testing.assert_array_equal(a[:4], b[:4])
        self.assertTrue(np.all(b[4:] > a[4:]))

    def test_gap_and_duplicate(self):
        model = p.trained()
        ticks = []
        for i, row in enumerate(motion.simulate(3, "H").samples):
            if i == 128:
                continue
            r = device.Reading(i, tuple(row))
            event = model.accept(r)
            self.assertIsNone(model.accept(r))
            if event:
                ticks.append(event["end"])
        self.assertEqual(ticks, [127, 256, 320])
