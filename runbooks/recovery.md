# Diagnose a replay discrepancy

1. Run the example from the repository root. After skipping tick 127, the first complete replacement window must run from tick 128 through 255. A prediction earlier than that means pre-gap samples leaked through. Stop before comparing classifier output.
2. If the display stays on an old label, compare the prediction endpoints before and after the gap. A difference other than 64 starts a fresh display. Run `python3 -m unittest test_votes test_stream test_gap`. Reset the indicator on a deliberate pause.
3. If a report changes, record the interpreter and package versions. Check the held-out keys, then row totals, then the true hopping row. Do not retune on groups already examined. Reject an incomplete matrix or a missing detection reported as zero delay.
4. If playback looks wrong, regenerate the page in an empty folder. Show switch should select window six, readings 320–447. Use Home and End on the slider. A missing Chrome installation blocks the optional walkthrough. Record the viewport and first differing field.
5. Stop if a run requests real sensor files, credentials or network access during replay. Retain the synthetic seed, expected and actual counters and failing command only. Discard the scratch page and restart with the supplied fixtures.
