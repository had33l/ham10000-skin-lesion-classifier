"""Sanity-check the download: counts, class balance, images per lesion, missing files.   python scripts/check_data.py data/ham10000"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import load_metadata, find_images, CLASSES

root = sys.argv[1] if len(sys.argv) > 1 else "data/ham10000"
df = load_metadata(root); imgs = find_images(root)
print(f"{len(df)} metadata rows, {df.lesion_id.nunique()} unique lesions, {len(imgs)} image files found")
print(f"images not found: {int((~df.image_id.isin(imgs)).sum())}")
print("images per lesion:", df.groupby("lesion_id").size().value_counts().sort_index().to_dict())
print("lesions with more than one diagnosis label:", int((df.groupby("lesion_id").dx.nunique() > 1).sum()))
vc = df.dx.value_counts().reindex(CLASSES)
print("class balance:\n", (vc.to_frame("n").assign(share=(100 * vc / len(df)).round(1))).to_string())
if "dx_type" in df.columns:
    print("confirmation type:", (df.dx_type.value_counts(normalize=True) * 100).round(1).to_dict())
print(f"always predicting '{vc.idxmax()}' gives {100*vc.max()/len(df):.1f}% accuracy and 0% recall on every other class")
