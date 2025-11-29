import unittest
import motion as m
import numpy as np


class DemoTests(unittest.TestCase):
    def test_define_the_accelerometer_sampling_and_label_contract(self):
        self.assertEqual(m.WIDTH / m.HZ, 2.56)
        self.assertEqual(2*m.STRIDE, m.WIDTH)
        self.assertEqual("".join(m.LABELS), "SWRH")

    def test_generate_repeatable_three_axis_motion_traces(self):
        x = m.simulate(0, "S").samples
        np.testing.assert_array_equal(x, m.simulate(0, "S").samples)
        self.assertFalse(np.array_equal(x, m.simulate(1, "S").samples))
        with self.assertRaises(ValueError):
            m.simulate(1, "X")
