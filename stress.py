"""Sensitivity experiments on generated signals only."""
import numpy as np
import motion as m


def scaled(trial, factor):
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("positive finite factor required")
    gravity = np.array([0.,0.,1.])
    return m.Trial(trial.group, trial.label,
                   (trial.samples-gravity)*factor+gravity)


FACTORS = (.5,.75,1.,1.25)


def sweep(model, test):
    results = {}
    for factor in FACTORS:
        x, y, _ = m.matrix([scaled(t,factor) for t in test])
        results[str(factor)] = m.confusion(y, model.predict(x))
    return results
