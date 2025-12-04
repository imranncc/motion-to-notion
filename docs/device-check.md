# Before moving to a physical sensor

The desktop receiver uses three axes in g at 50 Hz. It rounds elapsed milliseconds to a 20 ms grid with a ±4 ms tolerance. A duplicate of the same tick and vector leaves the window intact. A gap resets acquisition. Conflicting samples and clock reversals raise errors. The clock audit clears the receiver on a rejected timestamp and reports that separately from missing readings.

Run `python3 -m unittest -v test_clock test_parity`. The fixed probes skip the last reading of a window or repeat one at the clock boundary. Compare segmented batch predictions with the receiver, including the first valid offset after loss. A correctly named activity at the wrong time still fails.

## Manual checks still open

Confirm units, axis order, mounting and actual sample timing on a Raspberry Pi with Sense HAT before considering a live adapter. Compare a stationary gravity vector against the proposed orientation. Observe a start, pause, resume and stop with the board controls. Verify the visible state against the raw endpoint and the configured display rule. Stop on unexplained clock drift, persistent stale labels or inconsistent units. Keep participant recordings and identifiers out of the demo.

The simulation has no hardware driver. The offline checks cannot verify physical response time, calibration or recognition on people.
