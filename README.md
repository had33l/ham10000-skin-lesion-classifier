<!-- # Skin Lesion Classification with a Leakage-Free, Imbalance-Aware Evaluation

Classify dermatoscopic images into **7 diagnostic categories** (akiec, bcc, bkl, df, mel, nv, vasc), and evaluate the
way the data demands: **split by lesion, not by image**, and report **per-class recall**, not accuracy.

> **How the data is split (the most important line):** HAM10000 has several images of the same lesion
> (`lesion_id`). All images of a lesion go to the **same** split, and the split is class-stratified
> (`StratifiedGroupKFold`: ~72% train / ~14% validation / ~14% test). `make_split.py` asserts that zero lesions are shared,
> and every model reads the same `results/split.csv`, so all models are scored on identical test lesions.
> Hyper-parameters, class weights' effect and early stopping use the validation split only; test is predicted once.

## Why accuracy is the wrong headline

Melanocytic nevi (`nv`) are about two thirds of the data and the two smallest classes (`df`, `vasc`) under 3% together, so
a model that always says "nv" is ~two-thirds accurate and misses every melanoma. This repo reports **balanced accuracy
(mean per-class recall)**, per-class recall/precision/F1/AUROC, macro-F1, melanoma sensitivity at a fixed specificity (operating point
chosen on validation), and plain accuracy **only next to the always-predict-nv baseline**. Confidence intervals resample
**lesions**, not images, because images of one lesion are not independent.

## Results

_Baseline validation run completed (`max_iter=100` gave `0.503` val balanced accuracy; `max_iter=200` gave `0.494`, `max_iter=400` gave `0.464`). Fill test metrics from `results/report.md` after running `report.py`. Report only numbers you watched print._

| Model | Balanced acc. (95% CI) | Macro-F1 | Melanoma recall | Melanoma sens. @≈90% spec. | Accuracy |
|---|---|---|---|---|---|
| Colour/texture baseline (no deep learning) | _fill from report.md_ | | | | |
| EfficientNet-B0 (ImageNet-pretrained) | _fill from report.md_ | | | | |
| *always predict nv* | 0.143 | | 0.000 | | _≈0.67_ |

Add `results/confusion_*.png` and the per-class table (`results/per_class_*.csv`) to this README. The smallest classes have very few
test images (tens), so their recall has wide uncertainty: say so next to those numbers.

## Quickstart

```bash
python -m venv venv && source venv/bin/activate     # windows: venv\Scripts\activate
pip install -r requirements.txt                     # + install torch torchvision (pytorch.org)

# 1. Put HAM10000 data into data/ham10000/, then sanity-check it
python scripts/check_data.py data/ham10000
# 2. Lesion-wise split, created once and shared by all models
python make_split.py --data data/ham10000
# 3. Baseline (CPU, no torch) and CNN (GPU recommended: Colab is fine)
python train_baseline.py
# On Python 3.14+ with multiprocessing DataLoader, pass --workers 0 or guard __main__ in train_cnn.py
python train_cnn.py --arch efficientnet_b0 --epochs 15 --workers 2
# 4. Metrics, confusion matrices, README tables
python report.py results/predictions_baseline.csv results/predictions_efficientnet_b0.csv
pytest -q                                           # 8 tests on a synthetic HAM10000-shaped dataset -->