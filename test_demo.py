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

    def test_reject_partial_axes_and_nonfinite_sensor_values(self):
        for x in (np.zeros((127,3)), np.zeros((128,4)), np.full((128,3),np.nan)):
            with self.assertRaises(ValueError):
                m.checked(x)

    def test_build_complete_four_activity_groups_for_replay(self):
        trials = m.dataset()
        self.assertEqual(len({(t.group,t.label) for t in trials}), 16)
        self.assertEqual(len(trials), 16)
