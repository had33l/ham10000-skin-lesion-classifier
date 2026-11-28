"""Synthetic HAM10000-shaped data (metadata + JPEGs in two folders) for TESTING THE CODE ONLY."""
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageDraw

SHARE = {"nv": .67, "mel": .11, "bkl": .11, "bcc": .05, "akiec": .03, "vasc": .014, "df": .012}
COLOR = {"nv": (140, 90, 60), "mel": (60, 40, 45), "bkl": (170, 130, 100), "bcc": (225, 150, 150), "akiec": (200, 100, 90),
         "df": (190, 130, 100), "vasc": (190, 40, 60)}
SIZE = {"nv": .22, "mel": .34, "bkl": .26, "bcc": .24, "akiec": .2, "df": .14, "vasc": .12}


def image(rng, dx, base, size_j, W=120, H=90):
    im = Image.new("RGB", (W, H), tuple(int(c) for c in np.clip(np.array((222, 182, 160)) + rng.normal(0, 6, 3), 0, 255)))
    r = SIZE[dx] * size_j * W; cx, cy = W / 2 + rng.normal(0, 4), H / 2 + rng.normal(0, 3)
    col = tuple(int(c) for c in np.clip(np.array(base) + rng.normal(0, 8, 3), 0, 255))
    ImageDraw.Draw(im).ellipse([cx - r, cy - r * .8, cx + r, cy + r * .8], fill=col)
    a = np.asarray(im, dtype=np.float64) + rng.normal(0, 5, (H, W, 3))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def build(root, n_lesions=1500, seed=0):
    root = Path(root); rng = np.random.default_rng(seed); rows = []; k = 0
    dxs = rng.choice(list(SHARE), n_lesions, p=np.array(list(SHARE.values())) / sum(SHARE.values()))
    for li, dx in enumerate(dxs):
        base = np.clip(np.array(COLOR[dx]) + rng.normal(0, 18, 3), 0, 255); sj = rng.uniform(.8, 1.25)
        for _ in range(rng.choice([1, 2, 3], p=[.65, .25, .10])):          # several images per lesion
            k += 1; part = "HAM10000_images_part_1" if k % 2 else "HAM10000_images_part_2"
            (root / part).mkdir(parents=True, exist_ok=True)
            image(rng, dx, base, sj * rng.uniform(.95, 1.05)).save(root / part / f"ISIC_{k:07d}.jpg", quality=92)
            rows.append({"lesion_id": f"HAM_{li:07d}", "image_id": f"ISIC_{k:07d}", "dx": dx, "dx_type": rng.choice(["histo", "follow_up", "consensus"]),
                         "age": float(rng.integers(20, 85)), "sex": rng.choice(["male", "female"]), "localization": "back"})
    pd.DataFrame(rows).to_csv(root / "HAM10000_metadata.csv", index=False)
    return root
