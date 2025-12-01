import unittest
import motion as m
import numpy as np


class DemoTests(unittest.TestCase):
    def test_define_the_accelerometer_sampling_and_label_contract(self):
        self.assertEqual(m.WIDTH / m.HZ, 2.56)
        self.assertEqual(2*m.STRIDE, m.WIDTH)
        self.assertEqual("".join(m.LABELS), "SWRH")

    def test_generate_repeatable_three_axis_motion_traces(self):
        x = m.simulate(0, "S").samples
        np.testing.assert_array_equal(x, m.simulate(0, "S").samples)
        self.assertFalse(np.array_equal(x, m.simulate(1, "S").samples))
        with self.assertRaises(ValueError):
            m.simulate(1, "X")

    def test_reject_partial_axes_and_nonfinite_sensor_values(self):
        for x in (np.zeros((127,3)), np.zeros((128,4)), np.full((128,3),np.nan)):
            with self.assertRaises(ValueError):
                m.checked(x)

    def test_build_complete_four_activity_groups_for_replay(self):
        trials = m.dataset()
        self.assertEqual(len({(t.group,t.label) for t in trials}), 16)
        self.assertEqual(len(trials), 16)

    def test_hold_out_entire_groups_before_feature_extraction(self):
        trials = m.dataset()
        train, test = m.split(trials)
        self.assertEqual({t.group for t in train}, {0,1,2})
        self.assertEqual({t.group for t in test}, {3})
        for bad in (trials[:-4], trials[:-1], trials + trials[:1]):
            with self.assertRaises(ValueError):
                m.split(bad)

    def test_advance_overlapping_windows_within_each_trial(self):
        for length, offsets in [(128,[0]),(191,[0]),(192,[0,64])]:
            self.assertEqual([i for i,_ in m.windows(np.zeros((length,3)))],offsets)

    def test_append_orientation_independent_acceleration_magnitude(self):
        x = np.tile([3,4,0],(128,1))
        np.testing.assert_equal(m.axes(x)[:,3],5)
        np.testing.assert_equal(m.axes(-x)[:,3],5)

    def test_compute_axis_moments_and_mean_square_energy(self):
        v = m.moments(m.axes(np.tile([0,0,1],(128,1))))
        self.assertEqual(v.shape,(20,))
        np.testing.assert_equal(v[4:8],0)
        np.testing.assert_equal(v[-4:],[0,0,1,1])

    def test_measure_jerk_energy_and_magnitude_range_for_hopping(self):
        energy, span = m.impact(np.r_[np.zeros(64),np.ones(64)])
        self.assertAlmostEqual(energy,2500/127)
        self.assertEqual(span,1)

    def test_keep_the_feature_vector_finite_and_ordered(self):
        x = m.simulate(0,"H",128).samples
        np.testing.assert_allclose(m.features(x)[-2:], m.impact(m.axes(x)[:,3]))
        with self.assertRaises(FloatingPointError):
            m.features(np.full((128,3),1e300))

    def test_carry_trial_keys_and_offsets_alongside_feature_rows(self):
        x,y,keys = m.matrix(m.split(m.dataset())[1])
        self.assertEqual(x.shape,(20,22))
        self.assertEqual(len(set(keys)), 20)
        self.assertEqual(list(y).count("H"),5)

    def test_fit_a_balanced_radial_svm_on_the_three_core_activities(self):
        x,y,_ = m.matrix(m.split(m.dataset())[0])
        model = m.core(x,y)
        self.assertEqual(set(model.classes_), set("SWR"))
        self.assertEqual(model[0].n_samples_seen_,45)

    def test_reproduce_the_conservative_percentile_gate_on_training_hops(self):
        x = np.array([[0,0],[10,20],[100,500]])
        np.testing.assert_allclose(m.conservative(x,np.array(list("HHR"))),[8.5,17])

    def test_place_impact_cutoffs_inside_a_separated_training_gap(self):
        x = np.array([[3,3],[5,4],[1,1]])
        y = np.array(list("HHR"))
        np.testing.assert_equal(m.calibrated(x,y), [2,2])
        x[2,0] = 4
        np.testing.assert_equal(m.calibrated(x,y), m.conservative(x,y))

    def test_require_both_impact_thresholds_before_overriding_a_prediction(self):
        x = np.array([[2,3],[1,4],[3,2]])
        self.assertEqual(m.override(list("SWR"),x,[2,3]).tolist(),list("HWR"))

    def test_bind_the_scaler_and_both_gates_to_one_training_partition(self):
        trials = m.dataset()
        one = m.fit(m.split(trials)[0])
        trials[-1].samples[:] *= 10
        two = m.fit(m.split(trials)[0])
        np.testing.assert_equal(one.limits,two.limits)
        np.testing.assert_equal(one.svm[0].mean_,two.svm[0].mean_)

    def test_count_actual_and_predicted_activities_in_a_fixed_order(self):
        self.assertEqual(m.confusion("H","R")[3],[0,0,1,0])
        with self.assertRaises(ValueError):
            m.confusion("S","")

    def test_compare_both_gates_on_identical_held_out_windows(self):
        report = m.evaluate(m.dataset())
        self.assertEqual(np.sum(report["conservative"]),20)
        self.assertEqual(report["calibrated"][:3],report["conservative"][:3])
        self.assertGreater(report["calibrated"][3][3],report["conservative"][3][3])

    def test_rotate_the_held_out_group_across_all_synthetic_trials(self):
        reports = m.benchmark()
        self.assertEqual([r["group"] for r in reports], list(range(4)))
        for r in reports:
            np.testing.assert_equal(np.sum(r["calibrated"],axis=1), [5]*4)

    def test_buffer_one_window_and_advance_by_the_training_stride(self):
        s = m.Stream()
        self.assertEqual([i for i in range(192) if s.push(i,[0,0,1]) is not None],[127,191])
        self.assertEqual(len(s.buffer),128)

    def test_check_warmup_after_dropped_and_invalid_samples(self):
        s = m.Stream()
        for i in range(127):
            s.push(i,[0,0,1])
        self.assertIsNone(s.push(128,[0,0,1]))
        self.assertEqual(s.count,1)
        with self.assertRaises(ValueError):
            s.push(129,[0,0,np.nan])
        self.assertEqual(len(s.buffer),0)

    def test_replay_predictions_with_sample_offsets_for_each_activity(self):
        train, test = m.split(m.dataset())
        model = m.fit(train)
        for trial in test:
            x, _, keys = m.matrix([trial])
            self.assertEqual(list(m.replay(model,trial)),
                             [(k[2], v) for k,v in zip(keys,model.predict(x))])

    def test_emit_a_reproducible_synthetic_evaluation_report(self):
        result = m.report()
        self.assertEqual(result["scope"],"synthetic only")
        self.assertEqual([len(v) for v in result["replay"].values()], [5]*4)

    def test_explain_the_activity_report_and_hardware_limits(self):
        from pathlib import Path
        text = Path("README.md").read_text()
        self.assertIn(f"{m.STRIDE} samples",text)
        self.assertIn(" / ".join(m.LABELS),text)

    def test_vary_synthetic_movement_while_preserving_vertical_gravity(self):
        from stress import scaled
        t = m.simulate(1,"R")
        old = t.samples.copy()
        small = scaled(t,.5)
        self.assertEqual((small.group,small.label),(1,"R"))
        np.testing.assert_allclose(small.samples[:,2],.5+.5*old[:,2])
        np.testing.assert_equal(old,t.samples)

    def test_reject_invalid_factors(self):
        from stress import scaled
        for factor in (-1,0,np.nan,np.inf):
            with self.assertRaises(ValueError):
                scaled(m.simulate(0,"S"),factor)

    def test_collect_class_errors_across_a_fixed_amplitude_sweep(self):
        from stress import sweep
        train, test = m.split(m.dataset())
        model = m.fit(train)
        before = model.limits.copy()
        results = sweep(model,test)
        for table in results.values():
            np.testing.assert_equal(np.sum(table,axis=1),[5]*4)
        np.testing.assert_equal(before,model.limits)

    def test_reproduce_amplitude_collapse_across_held_out_groups(self):
        from stress import folds
        result = folds(m.fit)
        self.assertEqual(np.trace(result["1.0"]),80)
        self.assertEqual(np.trace(result["0.5"]),20)
        self.assertEqual(result["0.5"][1],[20,0,0,0])

    def test_augment_only_the_training_partition_with_weaker_motion(self):
        from stress import augmented
        train, test = m.split(m.dataset())
        before = test[1].samples.copy()
        model = augmented(train)
        self.assertEqual(model.svm[0].n_samples_seen_, 135)
        np.testing.assert_equal(test[1].samples, before)

    def test_compare_movement_variants_against_the_frozen_reference(self):
        from stress import compare
        a = np.eye(4,dtype=int)*5
        b = a.copy()
        b[1] = [5,0,0,0]
        for first, second, delta in [(a,b,-5),(b,a,5),(a,a,0)]:
            self.assertEqual(compare({"one":first},{"one":second})["one"]["delta"],delta)

    def test_reject_incomparable_trials(self):
        from stress import compare
        with self.assertRaises(ValueError):
            compare({"x":np.eye(4)},{"x":2*np.eye(4)})

    def test_reserve_fresh_synthetic_groups_for_a_second_comparison(self):
        from stress import holdout
        train,test = holdout()
        self.assertEqual({t.group for t in test},set(range(4,8)))
        self.assertFalse({t.group for t in test} & {t.group for t in train})
        self.assertEqual(m.matrix(test)[0].shape,(80,22))

    def test_report_per_class_regressions_before_selecting_a_replay_model(self):
        from stress import decision
        for changes, expected in [([4,-1,0,0],"retain"),([0]*4,"retain"),([0,1,0,0],"candidate")]:
            self.assertEqual(decision([{"test":{"by_label":changes}}]),expected)

    def test_keep_amplitude_augmentation_out_of_the_default_replay(self):
        from stress import report
        result = report()
        self.assertEqual(result["decision"],"retain")
        self.assertEqual(result["fresh"]["0.5"]["delta"],40)
        self.assertEqual(result["fresh"]["1.0"]["by_label"],[0,0,0,-20])
        self.assertEqual(result["development"]["1.0"]["delta"],-22)

    def test_default_replay_keeps_normal_hops(self):
        self.assertEqual([label for _,label in m.report()["replay"]["H"]],["H"]*5)
