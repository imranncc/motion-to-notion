import unittest
import numpy as np
import invariant
import motion
import mounting


class MagnitudeTests(unittest.TestCase):
    def test_axis_columns_cannot_influence_predictions(self):
        train, test = motion.split(motion.dataset())
        model = invariant.MagnitudeModel(train)
        x, _, _ = motion.matrix(test)
        before = model.predict(x)
        x[:, [i for i in range(22) if i not in invariant.COLUMNS]] = 1e6
        np.testing.assert_equal(before, model.predict(x))
        self.assertEqual(model.core[0].n_samples_seen_, 45)

    def test_rotation_preserves_candidate_labels(self):
        train, test = motion.split(motion.dataset())
        model = invariant.MagnitudeModel(train)
        expected = model.predict(motion.matrix(test)[0])
        for angle in mounting.ANGLES:
            turned = [mounting.rotate(t, angle) for t in test]
            np.testing.assert_equal(expected, model.predict(motion.matrix(turned)[0]))

    def test_training_groups_cannot_enter_comparison(self):
        with self.assertRaises(ValueError):
            invariant.experiment(range(4))
