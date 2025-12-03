# From samples to a display

```text
seeded trials → group split → windows → 22 features → scaler and SVM
                                  ↓                        ↓
                      training impact thresholds → raw labels
                                                       ↓
timestamp → receiver → full window → prediction → optional steady display
```

## ADR 1 · Split whole groups before extracting features

**Proposed.** With a stride of 64, neighboring windows share half their samples. A random window split could put the same readings on both sides of the evaluation. Reserve one complete group first. This leaves fewer independent evaluation units but keeps overlapping samples together. Mutate only the held-out group and verify that fitted parameters do not move. A participant study would need participant-level separation and a new evaluation protocol.

## ADR 2 · Keep amplitude augmentation experimental

**Proposed.** Compare the training-only variant against the same held-out class counts. Choose it only when at least one class gains and none loses across all conditions. A pooled improvement can conceal a lost activity. At half amplitude the variant recovered 40 correct predictions on groups 4–7. At normal amplitude it lost 20 hopping predictions. Retain the reference. Reconsider only after defining a new comparison on unused groups. See [the measurements](../DECISIONS.md).

## ADR 3 · Share one display rule

**Proposed.** An offline list and a live display can disagree after a missing prediction if they keep separate state machines. Feed both through Indicator. The first label starts the display, and a change needs two adjacent matching votes. A non-stride interval starts over. The raw endpoint remains available for timing. The trade-off is up to one more stride in the current switch experiment. Reject smoothing if it adds a miss, exceeds the delay budget or saves no transitions. Revisit for irregular sampling or different display constraints.
