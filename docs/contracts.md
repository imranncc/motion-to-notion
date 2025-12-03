# Local interfaces and units

| Interface | Input | Output or failure |
| --- | --- | --- |
| motion.simulate | Group, S / W / R / H, length | Synthetic trial in g, 384 rows by default |
| motion.split | Unique complete group and label keys | Separate train and held-out trials. Reject missing classes |
| motion.features | 128 rows of three finite values | 22 features. Reject overflow |
| device.tick_for | Nonnegative elapsed integer milliseconds | Nearest 20 ms tick within ±4 ms. Reject larger offsets |
| device.Receiver.accept | Reading with integer tick and three axes | Vector on complete windows. None during warmup |
| device.Prediction | Inclusive final tick and label | Start equals end minus 127. Ready time equals end times 20 ms |
| device.Indicator.update | One prediction | Displayed label. Reset on pause |
| stress.compare | Matching condition keys and 4 by 4 integer matrices | Deltas by true class. Reject negative counts and unequal row totals |

Each block of four features follows x, y, z, magnitude. The blocks are mean, population standard deviation, minimum, maximum and mean square. The last two features are mean squared change rate of magnitude in (g/s)² and range in g. Group IDs and window positions never enter the feature vector.

A duplicate tick with identical values is ignored. A conflicting tick or reversal clears the receiver and raises ValueError. A gap counts missing ticks and keeps the new reading as the first sample. A button release before two seconds toggles acquisition. A hold at two seconds stops it. A stopped controller cannot restart.

The browser payload contains light names and colors, switch frames and simulated control events. A frame carries start, end, ms, raw, filtered, expected and mixed. Expected refers to the final sample. Missing detections have a null delay in reports. A zero delay means detection at the switch.
