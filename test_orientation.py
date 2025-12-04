import unittest
import orientation
import decision


class OrientationTests(unittest.TestCase):
    def test_page_contains_only_local_aggregate_results(self):
        page = orientation.page()
        self.assertIn("default-src 'none'", page)
        for token in ("__DATA__", "fetch(", "https://", '"samples"', '"xyz"'):
            self.assertNotIn(token, page)

    def test_equal_totals_hide_opposite_class_changes(self):
        for cohort in decision.report().values():
            self.assertEqual(cohort["decision"], "retain")
            by_setting = {(r["pitch"], r["factor"]): r for r in cohort["rows"]}
            self.assertEqual(by_setting[30, .5]["change"], [20, -20, 0, 0])
            self.assertEqual(by_setting[30, 1]["change"], [20, 0, 20, 0])
