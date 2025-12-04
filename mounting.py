"""Rotate only the held-out synthetic sensor, leaving training fixed."""
import numpy as np
import motion
import stress

ANGLES = (0, 30, 60, 90)


def rotate(trial, degrees):
    if degrees not in ANGLES:
        raise ValueError("unsupported pitch")
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    transform = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return motion.Trial(trial.group, trial.label, trial.samples @ transform.T)


def condition(model, trials, degrees, factor):
    # Scale movement relative to vertical gravity before rotating the sensor.
    moved = [rotate(stress.scaled(t, factor), degrees) for t in trials]
    x, actual, keys = motion.matrix(moved)
    predicted = model.predict(x)
    return {"pitch": degrees, "factor": factor,
            "counts": motion.confusion(actual, predicted),
            "groups": sorted({key[0] for key in keys})}


def sweep():
    train, test = stress.holdout()
    model = motion.fit(train)
    return [condition(model, test, angle, factor)
            for angle in ANGLES for factor in stress.FACTORS]
