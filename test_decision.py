import unittest
from decision import assess
import mounting
import stress


class PolicyTests(unittest.TestCase):
    def test_large_gain_cannot_hide_one_lost_hop(self):
        before = [[0,20,0,0],[0,20,0,0],[0,20,0,0],[0,0,0,20]]
        rows = [dict(pitch=a, factor=f, counts=before, candidate=before, change=[0]*4)
                for a in mounting.ANGLES for f in stress.FACTORS]
        self.assertEqual(assess(rows), "retain")
        rows[0].update(candidate=[[20,0,0,0], *before[1:]], change=[20,0,0,0])
        self.assertEqual(assess(rows), "investigate")
        rows[-1].update(candidate=[*before[:3], [0,0,1,19]], change=[0,0,0,-1])
        self.assertEqual(assess(rows), "retain")
        with self.assertRaises(ValueError):
            assess(rows[:-1])
        rows[-1]["change"] = [0]*4
        with self.assertRaises(ValueError):
            assess(rows)

    def test_gain_and_loss_in_one_condition(self):
        before = [[0,20,0,0],[0,20,0,0],[0,20,0,0],[0,0,0,20]]
        rows = [dict(pitch=a, factor=f, counts=before, candidate=before, change=[0]*4)
                for a in mounting.ANGLES for f in stress.FACTORS]
        rows[0].update(candidate=[[20,0,0,0], before[1], before[2], [0,0,1,19]],
                       change=[20,0,0,-1])
        self.assertEqual(assess(rows), "retain")
