import unittest
from examples.gap import replay


class GapTests(unittest.TestCase):
    def test_missing_last_tick_requires_a_complete_replacement(self):
        self.assertEqual(replay(), (1, [255, 319], "SSWW"))
