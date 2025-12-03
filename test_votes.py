import unittest
from device import Prediction, smooth


class VoteTests(unittest.TestCase):
    def test_gap_restarts_both_votes_and_visible_label(self):
        events = [Prediction(127, "S"), Prediction(191, "R"),
                  Prediction(319, "W"), Prediction(383, "H")]
        output = smooth(iter(events))
        self.assertEqual([p.label for p in output], list("SSWW"))
        self.assertEqual([p.end for p in output], [127, 191, 319, 383])

    def test_old_vote_cannot_survive_a_rewind(self):
        events = [Prediction(255, "H"), Prediction(191, "W")]
        self.assertEqual(smooth(events), events)
