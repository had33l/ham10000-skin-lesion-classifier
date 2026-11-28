"""Torch-free baseline (colour/contrast/edge statistics + gradient boosting). Writes results/predictions_baseline.csv."""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
sys.path.insert(0, str(Path(__file__).parent / "src"))
from data import CLASSES, load_metadata, attach_paths
from baseline_features import image_features
from metrics import balanced_accuracy

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data/ham10000"); ap.add_argument("--split", default="results/split.csv")
ap.add_argument("--out", default="results/predictions_baseline.csv"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--jobs", type=int, default=-1)
a = ap.parse_args()
df = attach_paths(load_metadata(a.data), a.data).merge(pd.read_csv(a.split)[["image_id", "split"]], on="image_id")
X = np.vstack(Parallel(n_jobs=a.jobs)(delayed(image_features)(p) for p in df.path)); y = df.label.values
tr, va = (df.split == "train").values, (df.split == "val").values
best = None
for it in (100, 200, 400):                                   # chosen on the validation split only
    m = HistGradientBoostingClassifier(max_iter=it, learning_rate=0.05, max_leaf_nodes=15, class_weight="balanced", random_state=a.seed).fit(X[tr], y[tr])
    s = balanced_accuracy(y[va], m.predict(X[va]), 7)
    print(f"max_iter={it}: val balanced accuracy {s:.3f}")
    if best is None or s > best[0]:
        best = (s, m)
P = np.zeros((len(df), 7)); P[:, best[1].classes_] = best[1].predict_proba(X)
out = df[["image_id", "lesion_id", "split", "label", "dx"]].copy()
for c, name in enumerate(CLASSES):
    out[f"p_{name}"] = P[:, c]
Path(a.out).parent.mkdir(exist_ok=True); out.to_csv(a.out, index=False); print("wrote", a.out)
