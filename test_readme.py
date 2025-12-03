from pathlib import Path
import unittest
from examples.gap import replay


class ReadmeTests(unittest.TestCase):
    def test_documented_recovery(self):
        dropped, ends, labels = replay()
        expected = f"Missing ticks: {dropped}\nWindow ends: {ends}\nSeparate vote probe: {labels}"
        self.assertIn(expected, Path("README.md").read_text())
