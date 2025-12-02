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

    def test_validate_time_and_acceleration_at_the_sensor_boundary(self):
        import device as app
        sample=[0,0,1]
        r=app.Reading(0,sample)
        sample[0]=5
        self.assertEqual(r.xyz,(0,0,1))

    def test_bad_ticks(self):
        import device as app
        for tick in (-1,True,.5):
            with self.assertRaises(ValueError):app.Reading(tick,(0,0,1))

    def test_bad_axes(self):
        import device as app
        for v in ([1,1],[0,0,float("nan")],[1,"x",0],[True,0,1]):
            with self.assertRaises(ValueError):app.Reading(0,v)

    def test_convert_elapsed_milliseconds_into_nominal_sample_ticks(self):
        import device as app
        for n in range(1,201):
            for jitter in (-4,0,4):self.assertEqual(app.tick_for(20*n+jitter),n)

    def test_ambiguous_timing(self):
        import device as app
        for ms in (-1,5,10,15,25,30.0):
            with self.assertRaises(ValueError):app.tick_for(ms)

    def test_classify_duplicated_missing_and_reversed_readings(self):
        import device as app
        r=app.Reading(3,[0,0,1])
        for tick,label in [(2,"reverse"),(3,"duplicate"),(4,"next"),(6,"gap")]:
            self.assertEqual(app.continuity(r,app.Reading(tick,r.xyz)),label)

    def test_conflicting_duplicates(self):
        import device as app
        self.assertEqual(app.continuity(app.Reading(0,[0,1,1]),app.Reading(0,[1,1,1])),"conflict")

    def test_recover_a_rolling_window_after_a_discontinuity(self):
        import device as app
        q=app.Receiver()
        r=app.Reading(0,[0,0,1])
        q.accept(r)
        q.accept(r)
        self.assertEqual((q.stream.count,q.repeats),(1,1))
        q.accept(app.Reading(5,r.xyz))
        self.assertEqual((q.dropped,q.stream.count),(4,1))

    def test_rewind_flushes_history(self):
        import device as app
        q=app.Receiver()
        q.accept(app.Reading(5,[0,0,1]))
        with self.assertRaises(ValueError):q.accept(app.Reading(1,[0,0,1]))
        self.assertEqual(q.stream.count,0)

    def test_attach_the_covered_interval_to_each_prediction(self):
        import device as app
        p=app.Prediction(127,"S")
        self.assertEqual((p.start,p.ready_ms),(0,2540))
        self.assertEqual(app.Prediction(191,"W").start,64)

    def test_invalid_predictions(self):
        import device as app
        for end,label in [(126,"R"),(130,"unknown")]:
            with self.assertRaises(ValueError):app.Prediction(end,label)

    def test_classify_complete_windows_through_the_existing_model(self):
        import device as app
        model=app.trained()
        trial=m.simulate(3,"W")
        q=app.Receiver()
        got=[p for i,v in enumerate(trial.samples) if (p:=app.classify(q,model,app.Reading(i,v)))]
        self.assertEqual([(p.start,p.label) for p in got],list(m.replay(model,trial)))

    def test_no_inference_while_warming(self):
        import device as app
        q=app.Receiver()
        for i in range(127):
            self.assertIsNone(app.classify(q,None,app.Reading(i,[0,0,1])))

    def test_translate_joystick_holds_into_single_control_events(self):
        import device as app
        for delay,out in [(1999,"toggle"),(2000,"stop"),(2001,"stop")]:
            b=app.Button()
            b.event("pressed",5)
            self.assertEqual(b.event("released",delay+5),out)

    def test_hold_is_single_use(self):
        import device as app
        b=app.Button()
        b.event("pressed",0)
        b.event("pressed",1000)
        self.assertEqual(b.event("held",2000),"stop")
        self.assertIsNone(b.event("released",2001))
        with self.assertRaises(ValueError):b.event("pressed",1)

    def test_map_each_activity_to_a_readable_led_indicator(self):
        import device as app
        self.assertEqual([app.light(k)[0] for k in m.LABELS],["Sitting","Walking","Running","Hopping"])
        self.assertEqual(app.light("H")[1],"#ffff00")

    def test_unknown_lamp(self):
        import device as app
        with self.assertRaises(ValueError):app.light("X")

    def test_clear_the_previous_activity_when_playback_pauses(self):
        import device as app
        c=app.Controller(None)
        for i,state in enumerate(["warm","idle","warm"]):
            c.control("pressed",10*i)
            c.control("released",10*i+1)
            self.assertEqual(c.display,state)

    def test_terminal_stop(self):
        import device as app
        c=app.Controller(None)
        c.control("pressed",0)
        c.control("held",2000)
        c.control("released",2001)
        c.control("pressed",2010)
        c.control("released",2020)
        self.assertEqual(c.mode,"stop")

    def test_suppress_stale_labels_during_sensor_recovery(self):
        import device as app
        c=app.Controller(app.trained())
        c.sample(0,[0,0,1])
        self.assertEqual(c.receiver.stream.count,0)
        c.control("pressed",0)
        c.control("released",1)
        for i,v in enumerate(m.simulate(3,"S",128).samples):c.sample(i,v)
        self.assertEqual(c.display,"S")
        c.sample(130,[0,0,1])
        self.assertEqual((c.display,c.receiver.dropped),("warm",2))

    def test_invalid_input_blanks_lamp(self):
        import device as app
        c=app.Controller(None)
        c.control("pressed",0)
        c.control("released",1)
        c.sample(0,[0,0,1])
        with self.assertRaises(ValueError):c.sample(1,[0,0,np.inf])
        self.assertEqual(c.receiver.stream.count,0)
        self.assertEqual(c.display,"warm")

    def test_record_display_transitions_without_retaining_sensor_arrays(self):
        import device as app
        t=app.Trace()
        for i,v in enumerate(["warm","S","S","W"]):t.observe(i,v)
        self.assertEqual(t.events,[(0,"warm"),(1,"S"),(3,"W")])

    def test_late_display_event(self):
        import device as app
        t=app.Trace()
        t.observe(12,"S")
        t.observe(15,"S")
        with self.assertRaises(ValueError):t.observe(14,"W")

    def test_rehearse_a_complete_start_pause_resume_and_stop_sequence(self):
        import device as app
        events=app.routine(app.trained())
        self.assertEqual([state for _,state in events],["idle","warm","S","idle","warm","W","idle","stop"])
        self.assertEqual(events[5],(6640,"W"))

    def test_reset_acquisition(self):
        import device as app
        c=app.Controller(None)
        for start in [0,5000]:
            c.control("pressed",start)
            c.control("released",start+10)
            for i in range(127):self.assertIsNone(c.sample(i,[0,0,1]))
            c.control("pressed",start+3000)
            c.control("released",start+3010)
            self.assertEqual(c.receiver.stream.count,0)

    def test_generate_every_ordered_switch_between_two_activities(self):
        import device as app
        items=list(app.switches())
        self.assertEqual(len(set((a,b) for a,b,_,_ in items)),12)
        self.assertTrue(all(a!=b for a,b,_,_ in items))

    def test_independent_transition_arrays(self):
        import device as app
        a,b,x,y=next(app.switches())
        self.assertEqual(len(x),384)
        self.assertFalse(np.shares_memory(x,y))

    def test_replay_a_switch_without_resetting_the_rolling_buffer(self):
        import device as app
        _,_,x,y=next(app.switches())
        result=app.transition(app.trained(),x,y)
        self.assertEqual([p.start for p in result],list(range(0,641,64)))
        self.assertEqual((result[5].start,result[5].end),(320,447))

    def test_short_switch(self):
        import device as app
        self.assertEqual(app.transition(None,[[0,0,1]]*50,[[0,0,1]]*50),[])

    def test_compare_a_two_window_confirmation_rule_with_raw_labels(self):
        import device as app
        items=[app.Prediction(127+64*i,k) for i,k in enumerate("SWSWW")]
        out=app.smooth(items)
        self.assertEqual("".join(p.label for p in out),"SSSSW")
        self.assertEqual(out[-1].end,383)

    def test_no_votes(self):
        import device as app
        self.assertEqual(app.smooth([]),[])

    def test_measure_detection_delay_and_extra_display_transitions(self):
        import device as app
        items=[app.Prediction(383,"S"),app.Prediction(447,"R"),app.Prediction(511,"W")]
        self.assertEqual(app.metrics(items,384,"S","W"),{"delay_ms":2540,"extra":1})

    def test_no_detection_distinct_from_immediate(self):
        import device as app
        self.assertIsNone(app.metrics([],384,"S","W")["delay_ms"])
        self.assertEqual(app.metrics([app.Prediction(384,"W")],384,"S","W")["delay_ms"],0)

    def test_reject_smoothing_that_trades_missed_switches_for_steadier_lights(self):
        import device as app
        for delay,expected in [(1280,"filtered"),(1281,"raw"),(None,"raw")]:
            r={"raw":{"delay_ms":0,"extra":1},"filtered":{"delay_ms":delay,"extra":0}}
            self.assertEqual(app.choose([r]),expected)

    def test_equal_scores_keep_reference(self):
        import device as app
        self.assertEqual(app.choose([]),"raw")

    def test_report_raw_and_filtered_delays_for_all_twelve_switches(self):
        import device as app
        r=app.experiment(app.trained())
        self.assertEqual(len(r["rows"]),12)
        self.assertTrue(all(set(v)=={"pair","raw","filtered"} for v in r["rows"]))

    def test_delay_in_sample_units(self):
        import device as app
        p=app.Prediction(447,"H")
        self.assertEqual(app.metrics([p],384,"R","H")["delay_ms"],63*app.PERIOD)

    def test_check_the_display_rule_on_four_unseen_synthetic_groups(self):
        import device as app
        r=app.fresh(app.trained())
        self.assertEqual(r["pairs"],48)
        self.assertEqual(r["raw"]["misses"],0)

    def test_empty_timing_report(self):
        import device as app
        r=app.summarize([])
        self.assertIsNone(r["filtered"]["worst_ms"])
        self.assertEqual(r["choice"],"raw")

    def test_pair_every_displayed_prediction_with_its_expected_activity(self):
        import device as app
        frames=app.timeline(app.trained(),"S","H")
        self.assertEqual(len(frames),11)
        self.assertEqual([f["start"] for f in frames if f["mixed"]],[320])
        self.assertEqual(frames[5]["expected"],"H")

    def test_reject_identical_activities(self):
        import device as app
        with self.assertRaises(ValueError):app.timeline(None,"S","S")

    def test_export_synthetic_playback_data_without_raw_accelerometer_axes(self):
        import device as app
        r=app.playback(app.trained())
        self.assertEqual(sum(map(len,r["switches"].values())),132)
        self.assertNotIn("xyz",str(r))

    def test_serializable_light_legend(self):
        import device as app
        import json
        self.assertEqual(len(json.loads(json.dumps(app.LIGHTS))),7)

    def test_render_a_keyboard_accessible_activity_comparison(self):
        import device as app
        self.assertIn("type=range",app.panel())
        self.assertIn("aria-live=polite",app.panel())

    def test_offline_signal_page(self):
        import device as app
        self.assertIn("default-src 'none'",app.panel())
        self.assertNotIn(" src=",app.panel())

    def test_scrub_mixed_windows_and_compare_raw_and_filtered_labels(self):
        import device as app
        page=app.document(app.trained())
        self.assertIn("step.stepUp()",page)
        self.assertIn("step.stepDown()",page)
        self.assertIn('pair.value="S → H"',page)

    def test_no_remote_playback(self):
        import device as app
        page=app.document(app.trained())
        for token in ("fetch(","XMLHttpRequest","localStorage"):self.assertNotIn(token,page)

    def test_expose_separate_commands_for_timing_evidence_and_visual_replay(self):
        import device as app
        self.assertTrue(callable(app.main))
        self.assertEqual(app.PERIOD,20)

    def test_stable_joystick_log(self):
        import device as app
        self.assertEqual(app.routine(app.trained())[-1],(9500,"stop"))

    def test_clear_pending_display_votes_across_interrupted_predictions(self):
        import device as app
        d=app.Indicator()
        self.assertEqual(d.update(app.Prediction(127,"S")),"S")
        self.assertEqual(d.update(app.Prediction(191,"R")),"S")
        self.assertEqual(d.latest.label,"R")
        self.assertEqual(d.update(app.Prediction(319,"W")),"W")

    def test_display_reset_discards_votes(self):
        import device as app
        d=app.Indicator()
        d.update(app.Prediction(127,"W"))
        d.reset()
        self.assertEqual(d.shown,"warm")
        self.assertIsNone(d.latest)

    def test_match_incremental_display_updates_to_the_offline_comparison(self):
        import device as app
        model=app.trained()
        for a,b,x,y in app.switches():
            raw=app.transition(model,x,y)
            display=app.Indicator()
            self.assertEqual([display.update(p) for p in raw],[p.label for p in app.smooth(raw)])
            self.assertEqual(display.latest,raw[-1])

    def test_reject_large_smoothing_delay(self):
        import device as app
        self.assertEqual(app.choose([{"raw":{"delay_ms":100,"extra":4},"filtered":{"delay_ms":1450,"extra":0}}]),"raw")

    def test_guard_the_display_choice_against_missed_activity_switches(self):
        import device as app
        r=app.fresh(app.trained())
        self.assertEqual(r["choice"],"filtered")
        self.assertEqual((r["raw"]["extra"],r["filtered"]["extra"]),(4,0))
        self.assertEqual((r["raw"]["worst_ms"],r["filtered"]["worst_ms"]),(2540,3820))
        self.assertEqual((r["raw"]["misses"],r["filtered"]["misses"]),(0,0))

    def test_miss_overrides_extra_changes(self):
        import device as app
        good={"raw":{"delay_ms":0,"extra":3},"filtered":{"delay_ms":0,"extra":0}}
        bad={"raw":{"delay_ms":1260,"extra":0},"filtered":{"delay_ms":None,"extra":0}}
        self.assertEqual(app.choose([good,bad]),"raw")
