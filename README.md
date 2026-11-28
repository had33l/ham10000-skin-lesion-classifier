# Skin Lesion Classification with a Leakage-Free, Imbalance-Aware Evaluation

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

_Not run on the real dataset yet: fill from `results/report.md` after you run it. Report only numbers you watched print._

| Model | Balanced acc. (95% CI) | Macro-F1 | Melanoma recall | Melanoma sens. @≈90% spec. | Accuracy |
|---|---|---|---|---|---|
| Colour/texture baseline (no deep learning) | _run it_ | | | | |
| EfficientNet-B0 (ImageNet-pretrained) | _run it_ | | | | |
| *always predict nv* | 0.143 | | 0.000 | | _≈0.67_ |

Add `results/confusion_*.png` and the per-class table (`results/per_class_*.csv`) to this README. The smallest classes have very few
test images (tens), so their recall has wide uncertainty: say so next to those numbers.

## Quickstart

```bash
python -m venv venv && source venv/bin/activate     # windows: venv\Scripts\activate
pip install -r requirements.txt                     # + install PyTorch/torchvision for the CNN (pytorch.org)

# 1. Get the data (see "Data" below) into data/ham10000/, then sanity-check it
python scripts/check_data.py data/ham10000
# 2. Lesion-wise split, created once and shared by all models
python make_split.py --data data/ham10000
# 3. Baseline (CPU, no torch) and CNN (GPU recommended: Colab is fine)
python train_baseline.py
python train_cnn.py --arch efficientnet_b0 --epochs 15
# 4. Metrics, confusion matrices, README tables
python report.py results/predictions_baseline.csv results/predictions_efficientnet_b0.csv
pytest -q                                           # 8 tests on a synthetic HAM10000-shaped dataset
```

## Data

- **Source:** HAM10000 on Harvard Dataverse, doi:10.7910/DVN/DBW86T (free; you must accept the terms before download). The ISIC archive also hosts it.
- Put the images (any folder layout, e.g. `HAM10000_images_part_1/` and `_part_2/`) and `HAM10000_metadata*` anywhere under `data/ham10000/`; the loader finds them recursively. I did not redistribute any data (`data/` is git-ignored).
- **License: CC BY-NC 4.0: non-commercial use only, attribution required** (see Citation). Fine for a portfolio project; not for a product.

## Method

| Piece | Detail |
|---|---|
| Split (`src/splits.py`) | lesion-wise, class-stratified. A test shows an image-level random split *does* share lesions across sets |
| Baseline (`src/baseline_features.py`, `train_baseline.py`) | ~30 colour / lesion-vs-skin contrast / edge statistics → gradient boosting with balanced class weights. Answers "does the CNN beat simple colour statistics?" |
| CNN (`train_cnn.py`) | ImageNet-pretrained ResNet-18/50 or EfficientNet-B0, 224 px, flips/rotations/colour jitter, AdamW + cosine schedule, softmax cross-entropy with softened inverse-frequency class weights (or a weighted sampler), best epoch by **validation balanced accuracy**, early stopping. Softmax is right here: classes are mutually exclusive |
| Metrics (`src/metrics.py`, `report.py`) | per-class recall/precision/F1/one-vs-rest AUROC, balanced accuracy, macro-F1, melanoma sensitivity at ≈90% specificity (threshold from validation), lesion-level bootstrap CIs |

## Testing status (honest)

| Part | Status |
|---|---|
| metadata/image lookup, lesion-wise split (no shared lesions, all classes in every split), leakage demonstration, metrics, lesion-bootstrap CI, validation-set operating point, baseline, report | **8 tests pass** on a synthetic HAM10000-shaped dataset (`tests/fake_ham.py`). Synthetic numbers are meaningless and not reported |
| `train_cnn.py` | **not run by me** (PyTorch unavailable in my environment); syntax-checked only. Smoke-test it first: `python train_cnn.py --arch resnet18 --epochs 1 --limit 200` |
| behaviour on the real data (file layout, class counts) | not yet run: `scripts/check_data.py` verifies this |

## Limitations

- **No patient ID** in the metadata: different lesions of the same patient can land in different splits. Lesion-wise is the strictest split the metadata allows.
- Images come from two clinical sites (Austria and Australia) and some diagnoses are not pathology-confirmed (`dx_type` records how each was confirmed); results may not transfer to other populations or devices.
- Rulers, ink marks, vignettes and borders can be shortcuts a CNN learns instead of the lesion; inspect with Grad-CAM before trusting a high score.
- Small classes have very few test images, so their per-class numbers are uncertain.
- **Research only. Not a diagnostic tool.**

## What I'd do differently / next

1. Aggregate predictions per lesion (average over its images) and report lesion-level metrics.
2. Grad-CAM on correct and wrong melanoma predictions; test for shortcut features.
3. Calibrate probabilities and evaluate on an external dermatoscopy dataset.

## Citation

Tschandl, P., Rosendahl, C. & Kittler, H. *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.* Scientific Data 5, 180161 (2018). https://doi.org/10.1038/sdata.2018.161
