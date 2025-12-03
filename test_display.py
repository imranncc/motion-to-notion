import unittest
from device import panel


class DisplayTests(unittest.TestCase):
    def test_clock_and_labels_share_a_live_region(self):
        text = panel()
        region = text.split('<div role="status" aria-atomic="true" aria-live=polite>')[1].split("</div>")[0]
        for key in ("expected", "raw", "filtered", "clock"):
            self.assertIn("id=" + key, region)
        self.assertEqual(text.count("aria-live"), 1)
