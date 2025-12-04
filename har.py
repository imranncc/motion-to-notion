"""Activity-derived targets for named, synthetic HAR inputs."""
from typing import NamedTuple
import numpy as np


def target(code):
    if type(code) not in (int, np.int32, np.int64) or code not in range(1, 7):
        raise ValueError("unknown HAR activity")
    return None if code == 6 else int(code in (2, 3))


AXES = tuple("tBodyAcc-mean()-" + axis for axis in "XYZ")


def select(names, rows):
    names = tuple(names)
    x = np.asarray(rows, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(names) or not len(x):
        raise ValueError("table width or row count")
    if any(names.count(key) != 1 for key in AXES):
        raise ValueError("missing or ambiguous mean")
    means = x[:, [names.index(key) for key in AXES]]
    if not np.isfinite(means).all():
        raise ValueError("nonfinite mean")
    return means


class Batch(NamedTuple):
    x: np.ndarray
    y: np.ndarray
    groups: np.ndarray
    codes: np.ndarray


def table(names, rows, codes, groups):
    x = select(names, rows)
    if not len(x) == len(codes) == len(groups):
        raise ValueError("unaligned table")
    y = [target(c) for c in codes]
    keep = np.array([v is not None for v in y])
    if not keep.any():
        raise ValueError("no eligible rows")
    return Batch(x[keep], np.asarray(y)[keep].astype(int),
                 np.asarray(groups)[keep], np.asarray(codes)[keep])


def fixture(groups):
    rows, codes, ids = [], [], []
    for group in groups:
        rng = np.random.default_rng([203, group])
        for code, count in enumerate((10, 4, 4, 8, 8, 3), 1):
            center = (0.4, 1.1, -1.1, 0, -0.2, 2)[code-1]
            for _ in range(count):
                rows.append(rng.normal([center, 0, 0], 0.52))
                codes.append(code)
                ids.append(group)
    return table(AXES, rows, codes, ids)
