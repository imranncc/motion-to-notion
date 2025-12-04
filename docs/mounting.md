# What if the sensor tilts?

Keep the original fitted model and its thresholds fixed. Alter only the evaluation inputs. Subtract the upright gravity vector, scale motion and noise together, restore gravity and rotate the whole vector about the y axis. This is a constant pitch change for an entire trial. It does not reproduce a loose strap or changing orientation.

## Decision before examining groups 12–15

Use groups 0–3 for fitting and 4–7 for exploration. Compare a second balanced radial SVM on magnitude mean, standard deviation, minimum, maximum, mean square, change-rate energy and range. Keep the same two hopping thresholds. Run the same four angles and four motion strengths on groups 12–15. Require an improvement somewhere and no loss for any activity at any setting within each cohort before investigating a replacement. Equal totals alone are insufficient. Keep the original default throughout.

This comparison tests sensitivity to a synthetic transformation. The same generator produces every group. Five windows per trial overlap. Do not pool the 16 conditions as independent trials or use them to claim real-world accuracy.
