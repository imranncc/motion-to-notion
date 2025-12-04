# Check the threshold before changing the display

Keep the binary prediction available for inspection. On the same synthetic windows, the existing four-activity output grouped into lower and higher calls matches the dynamic predictor at both tested strengths. The extra fit has yet to demonstrate a display benefit.

Run `python3 compare_effort.py` and inspect the higher row of each confusion matrix. Each Pi condition contains 20 running and 20 hopping windows. Walking and sitting form the lower group.

| Pi view | Higher calls correct at full strength | At half strength |
| --- | ---: | ---: |
| Axis means plus radius | 7 | 0 |
| Radius plus variation | 39 | 19 |
| Radius plus jerk | 39 | 18 |
| Radius plus both | 40 | 20 |
| Grouped activity output | 40 | 20 |

At half strength the dynamic margin ranks every higher window above every lower one. Yet all 20 runs fall below the decision boundary. Zero disagreements with the grouped reference hides that shared error. Check the R and H entries in `correct_by_code` before interpreting agreement.

The [four-way results](../DECISIONS.md) use a stricter scoring rule. Calling walking “sitting” costs a four-way match and still gets the lower group right.

On the separate generated HAR fixture, weighting the radius model recovers 14 of 24 stair examples instead of 2, while false alarms rise from 0 to 6 among 78 lower examples. The positive class changes between experiments. Keep the policies [separate](effort.md). Reconsider the display only after testing a fixed threshold on independent groups and comparing misses and false alarms by activity.
