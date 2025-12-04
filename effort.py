"""Binary activity proxies for two separate signal domains."""
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, roc_auc_score


def radial(means):
    x = np.asarray(means, dtype=float)
    if x.ndim != 2 or x.shape[1] != 3 or not len(x):
        raise ValueError("expected three means")
    with np.errstate(over="ignore"):
        out = np.column_stack((x, np.linalg.norm(x, axis=1)))
    if not np.isfinite(out).all():
        raise ValueError("invalid radius")
    return out
