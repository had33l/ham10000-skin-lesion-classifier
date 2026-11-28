"""Fine-tune an ImageNet-pretrained CNN on HAM10000 using the lesion-wise split from make_split.py.

  python train_cnn.py --arch efficientnet_b0 --epochs 15            # GPU strongly recommended (Colab is fine)
  python train_cnn.py --arch resnet18 --epochs 1 --limit 200        # quick smoke test on a small subset

NOT RUN BY ME: PyTorch could not be installed in my environment, so this file is untested. It uses the standard
torchvision API; if something fails, the traceback will point at the exact line. Output: results/predictions_<arch>.csv
(then `python report.py results/predictions_<arch>.csv` produces the metrics, no torch needed).

Seven mutually exclusive classes -> softmax + cross-entropy IS the right output here (contrast: multi-label ECG).
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms as T
sys.path.insert(0, str(Path(__file__).parent / "src"))
from data import CLASSES, load_metadata, attach_paths
from metrics import balanced_accuracy

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/ham10000"); ap.add_argument("--split", default="results/split.csv")
ap.add_argument("--arch", default="efficientnet_b0", choices=["resnet18", "resnet50", "efficientnet_b0"])
ap.add_argument("--epochs", type=int, default=15); ap.add_argument("--batch", type=int, default=32); ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--imbalance", choices=["weighted_loss", "sampler", "none"], default="weighted_loss")
ap.add_argument("--weight-power", type=float, default=0.5, help="class weight = (N/(K*n_c))**power; 1.0 = full inverse frequency")
ap.add_argument("--patience", type=int, default=5); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--limit", type=int, default=0, help="debug: use only this many images per split"); a = ap.parse_args()

torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"; print("device:", dev)
df = attach_paths(load_metadata(a.data), a.data).merge(pd.read_csv(a.split)[["image_id", "split"]], on="image_id")
if a.limit:
    df = pd.concat([g.sample(min(len(g), a.limit), random_state=a.seed) for _, g in df.groupby("split")]).reset_index(drop=True)

norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
train_tf = T.Compose([T.RandomResizedCrop(224, scale=(0.6, 1.0)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(180),
                      T.ColorJitter(0.15, 0.15, 0.1, 0.02), T.ToTensor(), norm])
eval_tf = T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor(), norm])   # shorter side -> 224, centre crop


class HAM(Dataset):
    def __init__(self, d, tf): self.paths, self.y, self.tf = d.path.tolist(), d.label.values, tf
    def __len__(self): return len(self.paths)
    def __getitem__(self, i): return self.tf(Image.open(self.paths[i]).convert("RGB")), int(self.y[i])


def loader(d, tf, shuffle=False, sampler=None):
    return DataLoader(HAM(d, tf), batch_size=a.batch, shuffle=shuffle and sampler is None, sampler=sampler, num_workers=a.workers, pin_memory=dev == "cuda")


def build(arch):
    if arch.startswith("resnet"):
        m = getattr(models, arch)(weights="DEFAULT"); m.fc = nn.Linear(m.fc.in_features, len(CLASSES))
    else:
        m = models.efficientnet_b0(weights="DEFAULT"); m.classifier[1] = nn.Linear(m.classifier[1].in_features, len(CLASSES))
    return m.to(dev)


tr, va = df[df.split == "train"], df[df.split == "val"]
counts = np.bincount(tr.label.values, minlength=len(CLASSES)).astype(float)
w = (counts.sum() / (len(CLASSES) * np.maximum(counts, 1))) ** a.weight_power
sampler = WeightedRandomSampler(w[tr.label.values], len(tr), replacement=True) if a.imbalance == "sampler" else None
loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=dev) if a.imbalance == "weighted_loss" else None)
print("train class counts:", dict(zip(CLASSES, counts.astype(int))), "| class weights:", dict(zip(CLASSES, w.round(2))))

net = build(a.arch); opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
train_dl, val_dl = loader(tr, train_tf, shuffle=True, sampler=sampler), loader(va, eval_tf)


def predict_probs(dl):
    net.eval(); out = []
    with torch.no_grad():
        for x, _ in dl:
            out.append(torch.softmax(net(x.to(dev)), 1).cpu().numpy())
    return np.vstack(out)


best, best_state, bad = -1.0, None, 0
for ep in range(a.epochs):
    net.train(); t0 = time.time(); tot = 0.0
    for x, y in train_dl:
        x, y = x.to(dev), y.to(dev); opt.zero_grad(); loss = loss_fn(net(x), y); loss.backward(); opt.step(); tot += loss.item() * len(y)
    sched.step()
    ba = balanced_accuracy(va.label.values, predict_probs(val_dl).argmax(1), len(CLASSES))      # model selection on VALIDATION balanced accuracy
    print(f"epoch {ep+1}/{a.epochs}  train loss {tot/len(tr):.4f}  val balanced acc {ba:.4f}  ({time.time()-t0:.0f}s)", flush=True)
    if ba > best:
        best, best_state, bad = ba, {k: v.detach().clone() for k, v in net.state_dict().items()}, 0
    else:
        bad += 1
        if bad >= a.patience:
            print("early stopping"); break
net.load_state_dict(best_state); print(f"best validation balanced accuracy: {best:.4f}")

out = []
for part in ("train", "val", "test"):                          # test is predicted once, after the model is fixed
    d = df[df.split == part].reset_index(drop=True); P = predict_probs(loader(d, eval_tf))
    o = d[["image_id", "lesion_id", "split", "label", "dx"]].copy()
    for c, name in enumerate(CLASSES):
        o[f"p_{name}"] = P[:, c]
    out.append(o)
Path("results").mkdir(exist_ok=True); f = f"results/predictions_{a.arch}.csv"; pd.concat(out).to_csv(f, index=False)
torch.save(best_state, f"results/{a.arch}_best.pt"); print("wrote", f, "-> now run: python report.py", f)
