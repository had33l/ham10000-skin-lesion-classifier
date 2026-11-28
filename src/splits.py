"""LESION-WISE, class-stratified train/val/test split.

HAM10000 contains several images of the same lesion (different magnification/angle, or follow-up). Splitting by
image_id puts near-identical photos of one lesion on both sides of the split and inflates every metric.
StratifiedGroupKFold keeps all images of a lesion together AND keeps class proportions similar across splits.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def lesion_split(df, seed=0, test_folds=7, val_folds=6):
    """~14% test, ~14% validation, ~72% train (by lesion). Returns a Series of 'train'/'val'/'test'."""
    s = pd.Series("train", index=df.index)
    te = next(StratifiedGroupKFold(test_folds, shuffle=True, random_state=seed).split(df, df.dx, df.lesion_id))[1]
    s.iloc[te] = "test"
    rest = np.where(s.values != "test")[0]
    sub = df.iloc[rest]
    va = next(StratifiedGroupKFold(val_folds, shuffle=True, random_state=seed + 1).split(sub, sub.dx, sub.lesion_id))[1]
    s.iloc[rest[va]] = "val"
    return s


def image_random_split(df, seed=0):
    """The WRONG way (image-level random split). Only used to demonstrate leakage."""
    r = np.random.default_rng(seed).random(len(df))
    return pd.Series(np.where(r < 0.72, "train", np.where(r < 0.86, "val", "test")), index=df.index)


def shared_lesions(df, split):
    """Number of lesions that appear in more than one split (must be 0)."""
    n = pd.DataFrame({"lesion": df.lesion_id.values, "split": split.values}).groupby("lesion").split.nunique()
    return int((n > 1).sum())
