"""Metrics for an imbalanced 7-class problem. Plain accuracy is reported only next to the majority-class baseline."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def confusion(y, pred, k):
    m = np.zeros((k, k), dtype=int)
    np.add.at(m, (y, pred), 1)
    return m


def per_class_table(y, P, classes):
    pred = P.argmax(1); k = len(classes); cm = confusion(y, pred, k); rows = []
    for c, name in enumerate(classes):
        tp, fn, fp = cm[c, c], cm[c].sum() - cm[c, c], cm[:, c].sum() - cm[c, c]
        rows.append({"class": name, "n": int(cm[c].sum()), "recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1),
                     "f1": 2 * tp / max(2 * tp + fp + fn, 1),
                     "auroc_ovr": roc_auc_score(y == c, P[:, c]) if 0 < (y == c).sum() < len(y) else np.nan})
    return pd.DataFrame(rows).set_index("class")


def balanced_accuracy(y, pred, k):
    cm = confusion(y, pred, k); has = cm.sum(1) > 0
    return float((np.diag(cm)[has] / cm.sum(1)[has]).mean())


def macro_f1(y, pred, k):
    cm = confusion(y, pred, k)
    f = [2 * cm[c, c] / max(2 * cm[c, c] + (cm[:, c].sum() - cm[c, c]) + (cm[c].sum() - cm[c, c]), 1) for c in range(k) if cm[c].sum() > 0]
    return float(np.mean(f))


def cluster_bootstrap(y, pred, groups, stat, n=1000, seed=0):
    """95% CI by resampling LESIONS (not images): images of one lesion are not independent."""
    rng = np.random.default_rng(seed); g = pd.Series(np.arange(len(y))).groupby(np.asarray(groups)).apply(np.array)
    idx_by_group = list(g.values); vals = []
    for _ in range(n):
        pick = rng.integers(0, len(idx_by_group), len(idx_by_group))
        i = np.concatenate([idx_by_group[j] for j in pick])
        vals.append(stat(y[i], pred[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def sens_at_specificity(y_val, p_val, y_test, p_test, spec=0.90):
    """Operating point chosen on VALIDATION (threshold giving >= spec specificity), applied unchanged to test."""
    neg = np.sort(p_val[y_val == 0]); thr = neg[min(int(np.ceil(spec * len(neg))), len(neg) - 1)]
    pred = p_test > thr
    return float(pred[y_test == 1].mean()), float((~pred[y_test == 0]).mean()), float(thr)
