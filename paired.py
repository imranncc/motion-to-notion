"""Read-only comparison against the existing four-way predictor."""
import numpy as np
import device
import motion
import effort


def proxy(labels):
    if any(c not in motion.LABELS for c in labels):
        raise ValueError("unknown Pi activity")
    return np.isin(labels, ["R", "H"]).astype(int)


def project(vectors, view):
    x = np.asarray(vectors, dtype=float)
    if x.ndim != 2 or x.shape[1] != 22 or not np.isfinite(x).all():
        raise ValueError("expected Pi feature vectors")
    means = x[:, :3]
    if view == "means":
        return means
    if view == "radius":
        return effort.radial(means)
    raise ValueError("unknown view")


def dynamic(vectors):
    radius = project(vectors, "radius")
    return np.column_stack((radius, np.asarray(vectors, dtype=float)[:, [7, 20]]))


class Pair:
    def __init__(self, activity, binary):
        self.receiver = device.Receiver()
        self.activity = activity
        self.binary = binary

    def accept(self, reading):
        vector = self.receiver.accept(reading)
        if vector is None:
            return None
        code = str(self.activity.predict(np.asarray([vector]))[0])
        high = int(self.binary.predict(dynamic([vector]))[0])
        return dict(end=reading.tick, code=code, higher=high,
                    disagree=bool(proxy([code])[0] != high))


def trained():
    train, _ = motion.split(motion.dataset())
    x, labels, keys = motion.matrix(motion.dataset())
    model, _ = effort.fit(dynamic(x), proxy(labels), [k[0] for k in keys], [3])
    return Pair(motion.fit(train), model)


def replay(trial):
    model = trained()
    for i, row in enumerate(trial.samples):
        event = model.accept(device.Reading(i, tuple(row)))
        if event:
            yield event
