# Motion to Notion

An independent motion-classification project for exploring what survives a change in sensor amplitude.

A synthetic accelerometer switches from sitting to hopping. The classifier sees 128 readings at once. What should the display show while that window still contains both activities?

Train a small classifier, interrupt the stream and compare immediate labels with a display that waits for two matching votes. Everything runs locally with generated signals. No board, account or recorded movement is required.

## Compare activity and effort proxies

After setup below, run

    python3 -m examples.paired
    python3 compare_effort.py
    python3 effort_report.py > effort.html

Open effort.html locally. Start with **Pi · half**. The dynamic model ranks all higher windows above lower ones, yet misses 20 of 40 higher windows. The existing grouped activity calls miss the same 20. Change to **Pi · full** and compare the radius with the dynamic features. Then select **HAR · generated** to see what weighting buys and costs on a different target.

[Signal path and policies](docs/effort.md) · [Reproduction and diagnosis](runbooks/effort.md)

Effort here means a binary activity grouping. All examples are synthetic. The comparison never changes the display.

## First run

Use Python 3.14 in a fresh environment. From the project root run

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m examples.gap
```

```text
Missing ticks: 1
Window ends: [255, 319]
Separate vote probe: SSWW
```

Dropping tick 127 discards the first 127 readings. The replacement window begins at 128 and ends at 255. The separate vote probe skips a prediction. Its first new label must replace the stale display immediately.

## Explore a switch

Run `python3 device.py --html > replay.html` in a scratch copy and open the file locally. Choose a pair and select **Show switch**. Window six spans readings 320–447. The switch occurs at tick 384, or 7.68 seconds. Move the slider with arrow keys and compare the latest sample’s activity with both displays.

## Verify the decisions

| Command | What to inspect |
| --- | --- |
| `python3 motion.py` | Four held-out groups. Rows are actual classes and columns are predictions in S / W / R / H order |
| `python3 stress.py` | Per-class changes as motion amplitude varies. The candidate loses hopping at normal amplitude |
| `python3 device.py` | Extra transitions, missed switches and worst delay, in milliseconds |
| `python3 -m unittest discover -v` | Split isolation, feature order, recovery, decision rules and output contracts |

S, W, R and H mean sitting, walking, running and hopping. Each 50 Hz trial yields five windows at a stride of 64 samples. Hold out groups before extracting 22 features. A scaled radial SVM separates the first three classes. Two training-derived impact thresholds can override the prediction to hopping.

On 48 generated switches the optional steady display removed four extra transitions. Worst detection delay rose from 2.54 to 3.82 seconds. The raw prediction remains available. Adjacent windows share samples, and these constructed signals cannot establish accuracy on people or physical display latency.

For the optional browser check, install desktop Chrome and run `python3 -m pip install -r requirements-browser.txt` followed by `python3 check_browser.py` with assertions enabled. The optional browser check runs on Python 3.13 or earlier, because greenlet 3.1.1 publishes no wheel for Python 3.14.

[Architecture](docs/architecture.md) · [Data contracts](docs/contracts.md) · [Experiment results](DECISIONS.md) · [Recovery](runbooks/recovery.md)

## Turn the sensor

Run `python3 orientation.py > orientation.html` and open the page locally. Compare the two confusion matrices at 30° and full strength. Select **Show a hidden trade-off**. Both totals become 20 out of 80. Read the sitting and walking rows to see which activity each model loses.

[Experiment and decision rule](docs/mounting.md) · [Device rehearsal](docs/device-check.md)

Run `python3 check_orientation.py` with the optional browser dependencies to compare all 32 settings against the Python report at two viewport widths.
