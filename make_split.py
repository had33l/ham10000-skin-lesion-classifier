"""Create the lesion-wise split ONCE; every model reads it, so all models are scored on identical test lesions.
python make_split.py --data data/ham10000 [--seed 0]"""
import argparse, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent / "src"))
from data import load_metadata, CLASSES
from splits import lesion_split, shared_lesions

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data/ham10000"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="results/split.csv"); a = ap.parse_args()
df = load_metadata(a.data); df["split"] = lesion_split(df, a.seed)
assert shared_lesions(df, df.split) == 0, "a lesion appears in two splits"
Path(a.out).parent.mkdir(exist_ok=True); df[["image_id", "lesion_id", "dx", "split"]].to_csv(a.out, index=False)
print(f"split by lesion_id (seed {a.seed}); lesions shared between splits: 0")
print(pd.crosstab(df.dx, df.split).reindex(CLASSES)[["train", "val", "test"]])
print("images:", df.split.value_counts().to_dict(), "| lesions:", df.groupby("split").lesion_id.nunique().to_dict())
