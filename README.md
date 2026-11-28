# HAM10000 Skin Lesion Classifier

Dermatoscopic skin lesion classification across the 7 diagnostic classes of the **HAM10000** dataset (`doi:10.7910/DVN/DBW86T`), evaluated with a **lesion-wise, class-stratified split** so multiple images from the same lesion never leak across train, validation, and test sets.

## Dataset & Split

* **Source:** HAM10000 (`10,015` dermatoscopic images across `7,470` unique lesions; `0` missing images; `0` lesions with conflicting diagnosis labels).
* **Class Imbalance:** Strongly skewed toward melanocytic nevi (`nv`, ~66.9% of the dataset), while smaller classes such as dermatofibroma (`df`, ~1.1%) and vascular lesions (`vasc`, ~1.4%) have far fewer samples. Always predicting `nv` gives `0.669` plain accuracy and `0.143` balanced accuracy (`0.000` recall on all other classes).
* **Leakage Prevention:** Lesion-grouped stratified splitting (`make_split.py` -> `results/split.csv`) evaluates all models on the exact same held-out test set: **1,431 images from 1,067 lesions**.

## Project Structure

```text
.
├── data/ham10000/        # Metadata CSV and image directories (git-ignored)
├── results/              # Shared split, predictions, per-class CSVs, confusion plots, report.md
├── scripts/              # Dataset verification scripts (e.g., check_data.py)
├── src/                  # Core dataset, splitting, model, and evaluation utilities
├── tests/                # Unit & pipeline test suite (pytest)
├── make_split.py         # Generates lesion-wise stratified train/val/test split
├── train_baseline.py     # Trains baseline classifier and writes results/predictions_baseline.csv
├── train_cnn.py          # Trains CNN architecture (e.g., efficientnet_b0) and writes predictions
└── report.py             # Computes test metrics, lesion-bootstrap CIs, confusion matrices, report.md