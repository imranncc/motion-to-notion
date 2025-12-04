# What the second output measures

The question is whether a small feature set can recover a coarse activity grouping. No labels describe physiology, calories or how difficult a task felt.

| Input | Lower | Higher | Excluded |
| --- | --- | --- | --- |
| Generated HAR schema | walking (1), sitting (4), standing (5) | upstairs (2), downstairs (3) | lying (6) |
| Pi replay | sitting (S), walking (W) | running (R), hopping (H) | none |

Unknown codes fail closed. The two policies have different positive classes. Never combine their rows, compare their scores as a competition or share fitted models.

## Signal path

    named synthetic means → eligible rows → group split → HAR margin
    50 Hz samples → Receiver → 128 samples every 64 ticks → 22 features
        ├─ original SVM and impact rule → activity → unchanged display
        └─ means, radius, spread, jerk → binary margin → comparison only

Call har.table(names, rows, codes, groups) with finite numeric data and one integer group ID per row. Three unique tBodyAcc-mean()-X, -Y and -Z fields are selected by name. The fixture generates just those columns and uses arbitrary scales. It does not reproduce UCI HAR data or signal preprocessing. compare_effort.named rejects shared group IDs. The partition requires two classes on both sides. Scaling and the RBF SVM (C=1, gamma=scale) fit on training rows only.

Pi vectors include gravity. The first three entries are axis means. Their Euclidean norm is the fourth projection value. Vector entry 3 instead averages the magnitude of each sample. Opposite accelerations cancel only in the former. The dynamic view adds magnitude standard deviation and mean squared jerk (zero-based entries 7 and 20).

paired.trained() returns a new receiver with two predictors. Pass device.Reading to accept. A complete window yields its inclusive end tick, original code, higher bit and disagreement flag. Otherwise expect None or the existing receiver error. Discard the instance between streams. The offline model uses groups 0–2 for fitting and group 3 for replay. The stress comparison keeps those training groups and uses groups 8–11 instead of 3.

## ADR 3 · Keep separate estimators

A pooled model would save one fit but confuse stair direction with running and treat body acceleration as raw acceleration. Keep the column operation shared and fit in each domain. The extra estimator adds inference cost. Use it only for inspection until there is a common measurement protocol.

## ADR 4 · Keep the current display policy

A single radius is cheap to explain and loses oscillation. Variation and jerk can restore useful separation while both still depend on amplitude. Collapsing the original activity output has no extra fitting cost. Keep that as the reference. Agreement alone cannot establish correctness. A change to the display would need independent evidence across mounting and gain changes.
