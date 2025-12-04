import unittest
from effort_report import page


class PageTests(unittest.TestCase):
    def test_local(self):
        html = page()
        self.assertIn("default-src 'none'", html)
        self.assertIn("Pi · half", html)
        for text in ("__ROWS__", "https:", "fetch(", '"samples"', '"groups"'):
            self.assertNotIn(text, html)
