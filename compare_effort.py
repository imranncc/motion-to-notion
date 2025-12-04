"""Repeatable, synthetic comparisons. Each fit uses a single signal domain."""
import json
import numpy as np
import effort
import har


def score(x, y, groups, held, codes, balanced=False, reference=None):
    model, mask = effort.fit(x, y, groups, held, balanced)
    pred = model.predict(x[mask])
    result = effort.metrics(y[mask], pred, codes[mask], model.decision_function(x[mask]))
    result["support"] = model[1].n_support_.tolist()
    if reference is not None:
        result["disagree"] = int(np.count_nonzero(reference != pred))
    return result


def named(train, test):
    if set(train.groups) & set(test.groups):
        raise ValueError("overlapping groups")
    x, y, groups, codes = [np.concatenate(pair) for pair in zip(train, test)]
    return {name + (" weighted" if flag else " plain"):
            score(features, y, groups, test.groups, codes, flag)
            for name, features in [("means", x), ("radius", effort.radial(x))]
            for flag in (False, True)}


def pi(factor=1.0):
    import paired
    import motion
    train, _ = motion.split(motion.dataset())
    test = []
    for group in range(8, 12):
        for label in motion.LABELS:
            trial = motion.simulate(group, label)
            gravity = np.array([0, 0, 1])
            samples = gravity + factor * (trial.samples - gravity)
            test.append(motion.Trial(group, label, samples))
    x, codes, keys = motion.matrix(train + test)
    groups = np.array([k[0] for k in keys])
    y = paired.proxy(codes)
    held = range(8, 12)
    _, mask = effort.partition(y, groups, held)
    ref = paired.proxy(motion.fit(train).predict(x[mask]))
    rows = {"activity": effort.metrics(y[mask], ref, codes[mask])}
    for name in ("means", "radius", "dynamic"):
        features = paired.dynamic(x) if name == "dynamic" else paired.project(x, name)
        rows[name] = score(features, y, groups, held, codes, reference=ref)
    both = paired.dynamic(x)
    for key, column in (("variation", 4), ("jerk", 5)):
        subset = both[:, [0, 1, 2, 3, column]]
        rows[key] = score(subset, y, groups, held, codes, reference=ref)
    return rows


def report():
    return {"HAR · generated": named(har.fixture(range(6)), har.fixture(range(6, 9))),
            "Pi · full": pi(), "Pi · half": pi(.5)}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
