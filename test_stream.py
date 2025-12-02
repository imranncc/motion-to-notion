import unittest
import motion


class ConversionTests(unittest.TestCase):
    def test_bad_conversion_restarts_window(self):
        stream = motion.Stream()
        for tick in range(127):
            self.assertIsNone(stream.push(tick, [0, 0, 1]))
        with self.assertRaises(ValueError):
            stream.push(127, ["bad", 0, 1])
        for tick in range(127, 254):
            self.assertIsNone(stream.push(tick, [0, 0, 1]))
        self.assertEqual(stream.push(254, [0, 0, 1]).shape, (22,))
