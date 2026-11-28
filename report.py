"""Turn prediction CSVs into the README tables + confusion matrices (no torch needed).
python report.py results/predictions_baseline.csv results/predictions_efficientnet_b0.csv"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent / "src"))
from data import CLASSES
from metrics import per_class_table, balanced_accuracy, macro_f1, cluster_bootstrap, confusion, sens_at_specificity

ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--out", default="results"); a = ap.parse_args()
out = Path(a.out); out.mkdir(exist_ok=True); K = 7
L, summary = [], []
for f in a.files:
    name = Path(f).stem.replace("predictions_", ""); d = pd.read_csv(f)
    te, va = d[d.split == "test"], d[d.split == "val"]
    P = te[[f"p_{c}" for c in CLASSES]].values; y = te.label.values; pred = P.argmax(1)
    pc = per_class_table(y, P, CLASSES); pc.round(3).to_csv(out / f"per_class_{name}.csv")
    ba, bal = balanced_accuracy(y, pred, K), cluster_bootstrap(y, pred, te.lesion_id.values, lambda a_, b_: balanced_accuracy(a_, b_, K))
    mf, mfl = macro_f1(y, pred, K), cluster_bootstrap(y, pred, te.lesion_id.values, lambda a_, b_: macro_f1(a_, b_, K))
    mel = CLASSES.index("mel")
    sens, spec, _ = sens_at_specificity((va.label.values == mel).astype(int), va["p_mel"].values, (y == mel).astype(int), te["p_mel"].values)
    summary.append({"model": name, "accuracy": (pred == y).mean(), "balanced_acc": ba, "ba_lo": bal[0], "ba_hi": bal[1], "macro_f1": mf, "f1_lo": mfl[0], "f1_hi": mfl[1],
                    "mel_recall": pc.loc["mel", "recall"], "mel_sens@~90spec": sens, "mel_spec_achieved": spec, "n_test": len(te), "n_lesions": te.lesion_id.nunique()})
    L += [f"### {name}  (test: {len(te)} images from {te.lesion_id.nunique()} lesions)", "", pc.round(3).to_markdown(), ""]
    cm = confusion(y, pred, K); plt.figure(figsize=(5, 4.4)); plt.imshow(cm / cm.sum(1, keepdims=True).clip(1), cmap="Blues", vmin=0, vmax=1)
    plt.xticks(range(K), CLASSES, rotation=45); plt.yticks(range(K), CLASSES); plt.xlabel("predicted"); plt.ylabel("true")
    for i in range(K):
        for j in range(K):
            plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=7, color="white" if cm[i, j] / max(cm[i].sum(), 1) > .5 else "black")
    plt.title(f"{name}: row-normalised confusion (counts shown)"); plt.tight_layout(); plt.savefig(out / f"confusion_{name}.png", dpi=150); plt.close()
S = pd.DataFrame(summary).set_index("model"); maj = te.label.value_counts().idxmax()
head = ["| Model | Balanced acc. (95% CI) | Macro-F1 (95% CI) | Melanoma recall | Melanoma sens. @≈90% spec. | Plain accuracy |", "|---|---|---|---|---|---|"]
for m, r in S.iterrows():
    head.append(f"| {m} | {r.balanced_acc:.3f} ({r.ba_lo:.3f}–{r.ba_hi:.3f}) | {r.macro_f1:.3f} ({r.f1_lo:.3f}–{r.f1_hi:.3f}) | {r.mel_recall:.3f} | {r['mel_sens@~90spec']:.3f} (spec {r.mel_spec_achieved:.2f}) | {r.accuracy:.3f} |")
head.append(f"| *always predict {CLASSES[maj]}* | {1/K:.3f} | | 0.000 | | {(te.label == maj).mean():.3f} |")
txt = "\n".join(["## Summary (lesion-wise test set; CIs resample lesions)", ""] + head + [""] + L)
(out / "report.md").write_text(txt + "\n"); print(txt)
