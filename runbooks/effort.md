# Diagnose the synthetic comparison

Run python3 -m unittest discover, python3 -m examples.paired and python3 compare_effort.py from the root. Use the pinned environment in the README. Generate the page twice and compare its bytes. For Chrome install requirements-browser.txt and run python3 check_effort.py.

1. Check population before performance. Named rows use groups 0–5 versus 6–8. Each group has 26 lower and 8 higher examples after exclusion. Verify 78 lower and 24 higher on every test row. A mismatch invalidates the comparison. Rebuild the fixture and check the code mask and group IDs.
2. Read counts as [[TN, FP], [FN, TP]]. Precision is null without positive calls. AUC uses signed margins and is absent for categorical output. Support counts follow lower then higher. correct_by_code is the fraction correctly grouped within each source activity.
3. Select Pi full, then half. Both have 40 lower and 40 higher windows. Half scales departures from [0,0,1], including noise, before feature extraction. Check running separately. Do not retune the threshold on these groups. A strong ranking can coexist with missed calls.
4. After a gap, require 128 contiguous ticks before comparing votes. Restart with a fresh Pair on a new stream. If the example drifts, check the pinned dependencies and restore the synthetic seeds. Stop if the page requests a network resource or output contains raw samples. Keep recordings and fitted models out of reports.

The groups are generated seeds. Overlapping windows are correlated. No estimate here describes performance on people, power use or real-time board latency.
