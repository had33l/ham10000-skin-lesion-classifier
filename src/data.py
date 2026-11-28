"""HAM10000 metadata + image lookup. Works with any folder layout (images may be split over part_1/part_2)."""
from pathlib import Path
import pandas as pd

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_NAMES = {"akiec": "Actinic keratoses / intraepithelial carcinoma", "bcc": "Basal cell carcinoma",
               "bkl": "Benign keratosis-like lesions", "df": "Dermatofibroma", "mel": "Melanoma",
               "nv": "Melanocytic nevi", "vasc": "Vascular lesions"}
REQUIRED = {"lesion_id", "image_id", "dx"}


def find_metadata(root):
    cands = sorted(p for p in Path(root).rglob("*") if p.is_file() and p.name.lower().startswith("ham10000_metadata"))
    if not cands:
        raise SystemExit(f"No HAM10000_metadata* file found under {root}. See README for the download steps.")
    return cands[0]


def load_metadata(root):
    df = pd.read_csv(find_metadata(root), sep=None, engine="python")      # sniffs , or tab
    missing = REQUIRED - set(df.columns)
    if missing:
        raise SystemExit(f"Metadata is missing columns {missing}; found {list(df.columns)}")
    bad = set(df.dx.unique()) - set(CLASSES)
    if bad:
        raise SystemExit(f"Unexpected diagnosis labels: {bad}")
    df["label"] = df.dx.map({c: i for i, c in enumerate(CLASSES)})
    return df


def find_images(root):
    return {p.stem: p for p in Path(root).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}


def attach_paths(df, root):
    imgs = find_images(root)
    df = df.copy(); df["path"] = df.image_id.map(lambda i: str(imgs.get(i, "")))
    n_missing = int((df.path == "").sum())
    if n_missing:
        raise SystemExit(f"{n_missing} images listed in the metadata were not found under {root}")
    return df
