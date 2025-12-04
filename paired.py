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
