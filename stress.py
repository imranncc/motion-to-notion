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


def folds(fitter):
    totals = {str(f):np.zeros((4,4),dtype=int) for f in FACTORS}
    for group in range(4):
        train,test = m.split(m.dataset(),group)
        scores = sweep(fitter(train),test)
        for key, counts in scores.items():
            totals[key] += counts
    return {k:v.tolist() for k,v in totals.items()}


def augmented(train):
    variants = [scaled(t,f) for t in train for f in (.5,1.,1.25)]
    return m.fit(variants)


def compare(reference, candidate):
    if reference.keys() != candidate.keys():
        raise ValueError("different test conditions")
    result = {}
    for factor, values in reference.items():
        a,b = np.asarray(values),np.asarray(candidate[factor])
        if a.shape != (4,4) or b.shape != a.shape or not np.array_equal(a.sum(1), b.sum(1)):
            raise ValueError("different class support")
        for matrix in (a, b):
            if matrix.dtype.kind not in "iu" or (matrix < 0).any():
                raise ValueError("expected nonnegative integer counts")
        result[factor] = dict(reference=int(a.trace()),candidate=int(b.trace()),
                              delta=int(b.trace()-a.trace()),
                              by_label=(b.diagonal()-a.diagonal()).tolist())
    return result


def holdout():
    return m.dataset(), [m.simulate(g,k) for g in range(4,8) for k in m.LABELS]


def decision(comparisons):
    shifts = [v for table in comparisons for item in table.values()
              for v in item["by_label"]]
    return "candidate" if shifts and min(shifts)>=0 and max(shifts)>0 else "retain"


def report():
    train,test = holdout()
    development = compare(folds(m.fit), folds(augmented))
    fresh = compare(sweep(m.fit(train),test),sweep(augmented(train),test))
    return {"development":development, "fresh":fresh,
            "decision":decision([development,fresh])}


if __name__ == "__main__":
    import json
    print(json.dumps(report(),indent=2))
