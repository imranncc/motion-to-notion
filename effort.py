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


def partition(y, groups, held):
    y, groups = np.asarray(y), np.asarray(groups)
    if y.ndim != 1 or groups.shape != y.shape or groups.dtype.kind not in "iu":
        raise ValueError("invalid groups")
    held = set(held)
    if not held or not held < set(groups):
        raise ValueError("unknown or empty split")
    test = np.isin(groups, list(held))
    if any(set(y[mask]) != {0, 1} for mask in (test, ~test)):
        raise ValueError("both classes required")
    return ~test, test


def fit(x, y, groups, held, balanced=False):
    train, test = partition(y, groups, held)
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or len(x) != len(train) or not np.isfinite(x).all():
        raise ValueError("invalid predictors")
    model = make_pipeline(StandardScaler(), SVC(
        kernel="rbf", gamma="scale", C=1, random_state=28,
        class_weight="balanced" if balanced else None))
    return model.fit(x[train], np.asarray(y)[train]), test


def metrics(y, pred, codes, scores=None):
    y, pred, codes = map(np.asarray, (y, pred, codes))
    if (y.ndim != 1 or pred.shape != y.shape or codes.shape != y.shape
            or set(y) != {0, 1} or not set(pred) <= {0, 1}):
        raise ValueError("invalid evaluation")
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = map(int, cm.ravel())
    return dict(counts=cm.tolist(), accuracy=(tn+tp)/len(y),
                precision=tp/(tp+fp) if tp+fp else None, recall=tp/(tp+fn),
                f1=2*tp/(2*tp+fp+fn),
                auc=None if scores is None else float(roc_auc_score(y, scores)),
                correct_by_code={str(c): float(np.mean(pred[codes == c] == y[codes == c]))
                                 for c in np.unique(codes)})
