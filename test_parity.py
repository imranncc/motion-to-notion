import unittest
from parity import compare


class ParityTests(unittest.TestCase):
    def test_segment_offsets_and_predictions_survive_a_loss(self):
        for label in "SWRH":
            for tick, starts in [(127, [128, 192, 256]), (191, [0, 192, 256])]:
                actual, expected = compare(label, tick)
                self.assertEqual([i for i, _ in actual], starts)
                self.assertEqual(actual, expected)
