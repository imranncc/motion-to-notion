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
