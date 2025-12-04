import unittest
from explain import examples


class ExplainTests(unittest.TestCase):
    def test_override_requires_both_flags(self):
        rows = examples()
        self.assertEqual(set(rows), set("SWRH"))
        for label, rotations in rows.items():
            for item in rotations:
                self.assertIn(item["core"], "SWR")
                self.assertEqual(item["final"] == "H", label == "H")
                self.assertEqual(item["final"] == "H", item["impact"] and item["range"])
                if label != "H":
                    self.assertEqual(item["final"], item["core"])
