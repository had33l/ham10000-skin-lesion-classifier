"""Torch-free baseline: simple colour / contrast / edge statistics of the image. No deep learning."""
import numpy as np
from PIL import Image


def image_features(path, size=(128, 96)):
    im = Image.open(path).convert("RGB").resize(size)
    rgb = np.asarray(im, dtype=np.float64) / 255; hsv = np.asarray(im.convert("HSV"), dtype=np.float64) / 255
    lum = rgb.mean(2); h, w = lum.shape
    centre = np.zeros_like(lum, bool); centre[h // 4: 3 * h // 4, w // 4: 3 * w // 4] = True
    border = ~centre
    f = []
    for arr in (rgb, hsv):
        f += list(arr.reshape(-1, 3).mean(0)) + list(arr.reshape(-1, 3).std(0))
    f += list(rgb[centre].mean(0) - rgb[border].mean(0))                 # lesion-vs-skin colour contrast
    f += list(rgb[centre].std(0))
    dark = lum < (np.median(lum[border]) - 0.08)
    gy, gx = np.gradient(lum)
    grad = np.hypot(gx, gy)
    f += [dark.mean(), dark[centre].mean(), grad.mean(), grad[centre].mean(), grad[border].mean()]
    return np.array(f, dtype=np.float32)
