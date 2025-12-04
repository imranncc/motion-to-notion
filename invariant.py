"""Compare magnitude statistics against the unchanged full-feature model."""
import numpy as np
import motion
import mounting
import stress

# Fourth element of each x/y/z/magnitude block, then both impact features.
COLUMNS = (3, 7, 11, 15, 19, 20, 21)


class MagnitudeModel:
    def __init__(self, train):
        x, y, _ = motion.matrix(train)
        self.core = motion.core(x[:, COLUMNS], y)
        self.limits = motion.calibrated(x, y)

    def predict(self, x):
        return motion.override(self.core.predict(x[:, COLUMNS]), x, self.limits)


def experiment(groups):
    groups = tuple(groups)
    if groups not in (tuple(range(4, 8)), tuple(range(12, 16))):
        raise ValueError("choose a complete evaluation cohort")
    train = motion.dataset()
    test = [motion.simulate(g, k) for g in groups for k in motion.LABELS]
    reference = motion.fit(train)
    candidate = MagnitudeModel(train)
    rows = []
    for angle in mounting.ANGLES:
        for factor in stress.FACTORS:
            first, second = [mounting.condition(model, test, angle, factor)
                             for model in (reference, candidate)]
            summary = stress.compare({"pair": first["counts"]},
                                     {"pair": second["counts"]})["pair"]
            rows.append({**first, "candidate": second["counts"],
                         "change": summary["by_label"]})
    return rows
