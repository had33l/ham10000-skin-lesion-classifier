import ast, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
from fake_ham import build
from data import load_metadata, find_images, attach_paths, CLASSES
from splits import lesion_split, image_random_split, shared_lesions
from metrics import per_class_table, balanced_accuracy, cluster_bootstrap, sens_at_specificity, confusion, macro_f1


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return build(tmp_path_factory.mktemp("ham"))


def run(script, *args, cwd=None):
    return subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], check=True, capture_output=True, text=True, cwd=cwd)


def test_metadata_and_images_found_across_two_folders(data):
    df = load_metadata(data); df = attach_paths(df, data)
    assert set(df.dx) <= set(CLASSES) and df.lesion_id.nunique() < len(df), "several images per lesion"
    assert len({Path(p).parent.name for p in df.path}) == 2


def test_lesion_split_never_shares_lesions_and_keeps_every_class_everywhere(data):
    df = load_metadata(data)
    for seed in range(3):
        s = lesion_split(df, seed)
        assert shared_lesions(df, s) == 0
        for part in ("train", "val", "test"):
            assert set(df.dx[s == part]) == set(CLASSES), f"{part} lost a class (stratification)"
        assert 0.10 < (s == "test").mean() < 0.20 and 0.10 < (s == "val").mean() < 0.20


def test_image_level_random_split_leaks_lesions(data):
    df = load_metadata(data)
    assert shared_lesions(df, image_random_split(df)) > 0       # why splitting on image_id is wrong


def test_metrics_expose_majority_class_trap():
    y = np.array([5] * 80 + [4] * 12 + [0] * 8); P = np.zeros((100, 7)); P[:, 5] = 1                  # always 'nv'
    pc = per_class_table(y, P, CLASSES)
    assert (P.argmax(1) == y).mean() == 0.8 and pc.loc["mel", "recall"] == 0 and balanced_accuracy(y, P.argmax(1), 7) == pytest.approx(1 / 3)
    assert macro_f1(y, P.argmax(1), 7) < 0.4


def test_cluster_bootstrap_resamples_lesions_and_brackets_estimate():
    rng = np.random.default_rng(0); n = 400; y = rng.integers(0, 3, n); pred = np.where(rng.random(n) < .7, y, rng.integers(0, 3, n))
    g = np.repeat(np.arange(n // 2), 2)
    lo, hi = cluster_bootstrap(y, pred, g, lambda a, b: balanced_accuracy(a, b, 3), n=300)
    assert lo < balanced_accuracy(y, pred, 3) < hi


def test_operating_point_is_set_on_validation_only():
    rng = np.random.default_rng(1); yv = rng.integers(0, 2, 500); pv = rng.random(500) * .6 + yv * .35
    yt = rng.integers(0, 2, 500); pt = rng.random(500) * .6 + yt * .35
    sens, spec, thr = sens_at_specificity(yv, pv, yt, pt, 0.9)
    assert 0.8 < spec < 0.97 and sens > 0.3


def test_torch_scripts_are_syntactically_valid():
    for f in ("train_cnn.py",):
        ast.parse((ROOT / f).read_text())


def test_end_to_end_baseline_and_report(data, tmp_path):
    chk = run("scripts/check_data.py", data); assert "images not found: 0" in chk.stdout
    run("make_split.py", "--data", data, "--out", tmp_path / "split.csv")
    run("train_baseline.py", "--data", data, "--split", tmp_path / "split.csv", "--out", tmp_path / "predictions_baseline.csv", "--jobs", 2)
    rep = run("report.py", tmp_path / "predictions_baseline.csv", "--out", tmp_path)
    s = pd.read_csv(tmp_path / "predictions_baseline.csv"); te = s[s.split == "test"]
    P = te[[f"p_{c}" for c in CLASSES]].values
    assert balanced_accuracy(te.label.values, P.argmax(1), 7) > 0.35, "baseline should beat chance (1/7=0.14) on separable synthetic classes"
    assert (tmp_path / "report.md").exists() and "always predict nv" in rep.stdout
