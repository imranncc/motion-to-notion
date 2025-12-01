"""Sensitivity experiments on generated signals only."""
import numpy as np
import motion as m


def scaled(trial, factor):
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("positive finite factor required")
    gravity = np.array([0.,0.,1.])
    return m.Trial(trial.group, trial.label,
                   (trial.samples-gravity)*factor+gravity)
