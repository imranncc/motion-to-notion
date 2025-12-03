import unittest
import device


class PageTests(unittest.TestCase):
    def test_switch_frame_and_expected_label_for_every_direction(self):
        pairs = device.playback(device.trained())["switches"]
        self.assertEqual(len(pairs), 12)
        for key, frames in pairs.items():
            start, end = key.split(" → ")
            self.assertEqual([i for i, f in enumerate(frames) if f["mixed"]], [5])
            self.assertEqual([f["expected"] for f in frames], [start] * 5 + [end] * 6)
