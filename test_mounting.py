import unittest
import numpy as np
import motion
import mounting


class MountTests(unittest.TestCase):
    def test_gravity_turns_and_magnitude_stays_fixed(self):
        trial = motion.Trial(6, "S", np.tile([0., 0., 1.], (128, 1)))
        turned = mounting.rotate(trial, 90)
        np.testing.assert_allclose(turned.samples[0], [1, 0, 0], atol=1e-14)
        np.testing.assert_equal(trial.samples[0], [0, 0, 1])
        sample = motion.simulate(7, "H", 128)
        for angle in mounting.ANGLES:
            rotated = mounting.rotate(sample, angle)
            np.testing.assert_allclose(motion.features(rotated.samples)[-2:],
                                       motion.features(sample.samples)[-2:])
            self.assertEqual((rotated.group, rotated.label), (7, "H"))

    def test_fixed_support_and_original_reference(self):
        grid = mounting.sweep()
        self.assertEqual(len({(c["pitch"], c["factor"]) for c in grid}), 16)
        for row in grid:
            self.assertEqual(row["groups"], [4, 5, 6, 7])
            self.assertEqual([sum(a) for a in row["counts"]], [20] * 4)
        self.assertEqual([int(np.trace(a["counts"])) for a in grid[:4]], [20, 53, 80, 80])
