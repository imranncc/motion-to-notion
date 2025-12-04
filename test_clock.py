import unittest
from audit_clock import run, events


class ClockTests(unittest.TestCase):
    def test_tolerance_and_duplicate_do_not_change_alignment(self):
        source = list(events())
        self.assertEqual(run(source[:128] + source[127:]),
                         dict(ends=[127, 191, 255, 319, 383], dropped=0,
                              repeats=1, rejected_times=0))

    def test_missing_and_out_of_tolerance_are_distinguishable(self):
        source = list(events())
        missing = run(source[:127] + source[128:])
        source[127] = (127 * 20 + 5, source[127][1])
        invalid = run(source)
        self.assertEqual(missing["ends"], [255, 319, 383])
        self.assertEqual(invalid["ends"], missing["ends"])
        self.assertEqual([missing["dropped"], invalid["dropped"]], [1, 0])
        self.assertEqual([missing["rejected_times"], invalid["rejected_times"]], [0, 1])
