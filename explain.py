"""Attribute final labels to the core classifier or the two impact tests."""
import motion
import stress
import mounting


def explain(model, window):
    features = motion.features(window)[None, :]
    core = str(model.svm.predict(features)[0])
    passed = (features[0, -2:] >= model.limits).tolist()
    final = str(model.predict(features)[0])
    if final != ("H" if all(passed) else core):
        raise ValueError("gate and prediction disagree")
    return {"core": core, "impact": passed[0], "range": passed[1], "final": final}


def examples():
    train, test = stress.holdout()
    model = motion.fit(train)
    return {trial.label: [explain(model, mounting.rotate(trial, a).samples[:128])
                          for a in mounting.ANGLES] for trial in test if trial.group == 4}
