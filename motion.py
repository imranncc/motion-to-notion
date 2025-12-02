"""Synthetic activity recognition. Axis samples are expressed in g."""
from collections import deque
from dataclasses import dataclass
import numpy as np

HZ, WIDTH, STRIDE = 50, 128, 64
LABELS = ("S", "W", "R", "H")


@dataclass(frozen=True)
class Trial:
    group: int
    label: str
    samples: np.ndarray


def simulate(group, label, length=384):
    index = LABELS.index(label)
    rng = np.random.default_rng([group, index])
    freq = (0.3, 1.7, 3.1, 1.9)[index] + rng.uniform(-.08, .08)
    amp = (.01, .18, .38, .76)[index] * rng.uniform(.94, 1.06)
    phase = 2*np.pi*freq*np.arange(length)/HZ + rng.uniform(0, 2*np.pi)
    vertical = np.sin(phase) if label != "H" else np.tanh(4*np.sin(phase))
    signal = np.column_stack((.35*amp*np.sin(phase), .22*amp*np.cos(phase),
                              1 + amp*vertical))
    return Trial(group, label, signal + rng.normal(0, .005, signal.shape))


def checked(samples):
    x = np.asarray(samples, dtype=float)
    if x.ndim != 2 or x.shape[1] != 3 or len(x) < WIDTH or not np.isfinite(x).all():
        raise ValueError("expected complete finite triaxial samples")
    return x


def dataset():
    return [simulate(g, label) for g in range(4) for label in LABELS]


def split(trials, holdout=3):
    train, test, keys = [], [], set()
    for trial in trials:
        key = trial.group, trial.label
        if key in keys or trial.label not in LABELS:
            raise ValueError("invalid trial key")
        keys.add(key)
        checked(trial.samples)
        (test if trial.group == holdout else train).append(trial)
    groups = {g for g, _ in keys}
    if not train or not test or len(keys) != len(groups)*len(LABELS):
        raise ValueError("incomplete partition")
    return train, test


def windows(samples):
    data = checked(samples)
    for start in range(0, len(data)-WIDTH+1, STRIDE):
        yield start, data[start:start+WIDTH]


def axes(window):
    x = checked(window)
    if len(x) != WIDTH:
        raise ValueError("expected one window")
    return np.column_stack((x, np.linalg.norm(x, axis=1)))


def moments(x):
    return np.concatenate([x.mean(0), x.std(0), x.min(0), x.max(0),
                           np.mean(x*x, axis=0)])


def impact(magnitude):
    jerk = HZ*np.diff(magnitude)
    return np.mean(jerk**2), np.ptp(magnitude)


def features(window):
    with np.errstate(over="raise", invalid="raise"):
        x = axes(window)
        vector = np.r_[moments(x), impact(x[:,3])]
    if vector.shape != (22,) or not np.isfinite(vector).all():
        raise ValueError("invalid features")
    return vector


def matrix(trials):
    vectors, labels, keys = [], [], []
    for trial in trials:
        for offset, window in windows(trial.samples):
            vectors.append(features(window))
            labels.append(trial.label)
            keys.append((trial.group, trial.label, offset))
    return np.stack(vectors), np.asarray(labels), keys


def core(x, y):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    mask = np.isin(y, LABELS[:3])
    if set(y[mask]) != set(LABELS[:3]):
        raise ValueError("missing core label")
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced")).fit(
        x[mask], y[mask])


def conservative(x, y):
    hops = x[y == "H", -2:]
    if not len(hops):
        raise ValueError("missing hops")
    return np.percentile(hops, 85, axis=0)


def calibrated(x, y):
    baseline = conservative(x, y)
    lower = x[y != "H", -2:].max(axis=0)
    upper = x[y == "H", -2:].min(axis=0)
    return (lower+upper)/2 if np.all(lower < upper) else baseline


def override(predictions, x, limits):
    return np.where(np.all(x[:,-2:] >= limits, axis=1), "H", predictions)


@dataclass
class Model:
    svm: object
    baseline: np.ndarray
    limits: np.ndarray

    def predict(self, x, reference=False):
        return override(self.svm.predict(x), x,
                        self.baseline if reference else self.limits)


def fit(train):
    x, y, _ = matrix(train)
    return Model(core(x,y), conservative(x,y), calibrated(x,y))


def confusion(actual, predicted):
    if len(actual) != len(predicted):
        raise ValueError("length mismatch")
    counts = np.zeros((4,4), dtype=int)
    for truth, guess in zip(actual, predicted):
        counts[LABELS.index(truth), LABELS.index(guess)] += 1
    return counts.tolist()


def evaluate(trials, holdout=3):
    train, test = split(trials, holdout)
    model = fit(train)
    x, y, _ = matrix(test)
    return {"group":holdout, "labels":list(LABELS),
            "conservative":confusion(y,model.predict(x,True)),
            "calibrated":confusion(y,model.predict(x))}


def benchmark():
    trials = dataset()
    return [evaluate(trials, group) for group in sorted({t.group for t in trials})]


class Stream:
    def __init__(self):
        self.buffer = deque(maxlen=WIDTH)
        self.last = None
        self.count = 0

    def reset(self):
        self.buffer.clear()
        self.last = None
        self.count = 0

    def push(self, tick, sample):
        try:
            x = np.asarray(sample, dtype=float)
        except (TypeError, ValueError, OverflowError) as error:
            self.reset()
            raise ValueError("bad sample") from error
        if x.shape != (3,) or not np.isfinite(x).all():
            self.reset()
            raise ValueError("bad sample")
        if self.last is not None and tick != self.last + 1:
            self.reset()
        self.last = tick
        self.buffer.append(x.copy())
        self.count += 1
        if self.count >= WIDTH and (self.count-WIDTH) % STRIDE == 0:
            return features(np.stack(self.buffer))


def replay(model, trial):
    stream = Stream()
    for tick, sample in enumerate(trial.samples):
        vector = stream.push(tick, sample)
        if vector is not None:
            yield tick-WIDTH+1, str(model.predict(vector[None,:])[0])


def report():
    train, test = split(dataset())
    model = fit(train)
    return {"scope":"synthetic only","folds":benchmark(),
            "replay":{t.label:list(replay(model,t)) for t in test}}


if __name__ == "__main__":
    import json
    print(json.dumps(report(), indent=2))
