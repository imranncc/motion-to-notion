import unittest
import motion as m
import numpy as np


class DemoTests(unittest.TestCase):
    def test_define_the_accelerometer_sampling_and_label_contract(self):
        self.assertEqual(m.WIDTH / m.HZ, 2.56)
        self.assertEqual(2*m.STRIDE, m.WIDTH)
        self.assertEqual("".join(m.LABELS), "SWRH")
