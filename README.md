# Motion to Notion

Train a small activity classifier and replay simulated accelerometer readings without a board. All traces are generated. No recorded motion or saved model is required.

## Reproduce

Use a fresh environment with Python 3.14 and run the following commands from this directory.

~~~
python3 -m pip install -r requirements.txt
python3 -m unittest -v test_demo
python3 motion.py
~~~

The JSON report contains four held-out groups and a rolling replay of group 3. Each confusion matrix has actual activities in rows and predictions in columns. The order S / W / R / H means sitting, walking, running and hopping. Row H column R counts hops classified as runs. Compare the two H rows and inspect the other rows for extra false alarms.

## Data path

A seed and activity select a three-axis signal measured in g with small noise. Each of four groups contains one 384-sample trial per activity at 50 Hz. Hold out one whole group before extracting 128-sample windows. Advance 64 samples at a time. Each trial supplies five overlapping windows. Group identifiers and offsets stay outside the classifier.

For each axis and the magnitude, compute mean, population deviation, minimum, maximum and mean square. Append mean squared change in magnitude per second and magnitude range. Fit the scaler and balanced radial SVM on the three core training activities. Compare the original 85th percentile hop rule with midpoint thresholds when both training signals separate. Use the conservative rule if either range overlaps. Both gates require both thresholds.

The rolling buffer reports window starts at 0, 64, 128, 192 and 256. A missing tick restarts warmup. Each trial starts with a new stream.

## Scope

These signals were designed to be distinguishable. Adjacent windows share samples. Counts demonstrate pipeline behavior and cannot establish human performance. A hardware study would need calibrated sensor units, clock and dropped-frame checks, consented independent participants, and a fresh evaluation after selecting thresholds. Board controls and display output are outside this replay.


## Sensitivity check

Run python3 stress.py for the comparison behind DECISIONS.md. The by_label array gives changes in correct predictions in S / W / R / H order, with negative entries indicating losses. The retain result keeps the original replay. Weak motion remains unreliable. Do not infer real-world accuracy from this demonstration.


## Explore the device replay

Run python3 device.py for the switch experiment. Run python3 device.py --html > replay.html and open replay.html locally. Select a pair and step through predictions. The expected label follows the most recent sample. Window six includes both activities. Raw predictions update immediately. The second display waits for two matching votes before switching.

The underlying signal changes after 384 readings at 50 Hz. The first window spans samples 0 to 127. Its last sample arrives at 2.54 seconds. A new prediction arrives every 1.28 seconds. The joystick log uses a tap to start or pause and a two-second hold to stop. Pausing clears the buffer. Identical duplicate samples are ignored. A gap restarts acquisition. An out-of-order sample invalidates the current window.

This report is a synthetic timing experiment. Browser navigation steps through precomputed predictions. It does not measure hardware response time.


The optional Indicator class holds a steady display between votes. Call reset() on pause. Use the original Prediction object for raw timing. The selection rule rejects new misses, any increase beyond one stride and ties in extra display transitions. The measured comparison and its limits are recorded in DECISIONS.md.
