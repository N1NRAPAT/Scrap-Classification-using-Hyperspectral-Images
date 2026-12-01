import warnings
from pathlib import Path
import numpy as np
import spectral
from PIL import Image
from scipy import ndimage

warnings.filterwarnings("ignore", category=FutureWarning)

# --- settings to tune ---
MASK_THRESHOLD = 0.1    # mean intensity below this = background
PIXELS_PER_CLASS = 300  # max training pixels per class per image
EDGE_GAP = 3            # pixels around a spot not used as "clean"
PROB_THRESHOLD = 0.8    # probability needed to flag a pixel
MIN_SPOT_PIXELS = 5     # smaller blobs are ignored


def load_image(hdr_path):
    """Step 1-3: load (already calibrated), mask background, SNV."""
    cube = np.asarray(spectral.open_image(str(hdr_path)).load(), dtype=np.float32)
    obj = cube.mean(axis=2) > MASK_THRESHOLD
    X = cube[obj]
    X = (X - X.mean(axis=1, keepdims=True)) / (X.std(axis=1, keepdims=True) + 1e-8)
    return X, obj


def load_training_pixels(hdr_path):
    """Step 4: pick labelled pixels. Returns spectra and labels."""
    hdr_path = Path(hdr_path)
    name = hdr_path.parent.name
    X, obj = load_image(hdr_path)
    if name == "clean":
        labels = np.full(obj.shape, "clean", dtype=object)
        usable = obj
    else:
        mask_path = hdr_path.with_name(hdr_path.stem + "_mask.png")
        if not mask_path.exists():
            raise SystemExit(f"Missing mask: {mask_path}")
        spot = np.array(Image.open(mask_path).convert("L")) > 127
        if spot.shape != obj.shape:
            raise SystemExit(f"{mask_path}: size {spot.shape}, image is {obj.shape}")
        near = ndimage.binary_dilation(spot, iterations=EDGE_GAP)
        labels = np.where(spot, name, "clean").astype(object)
        usable = obj & (spot | ~near)

    y = labels[obj]
    ok = usable[obj]
    rng = np.random.default_rng(0)
    keep = []
    for c in sorted(set(y[ok])):
        idx = np.flatnonzero(ok & (y == c))
        keep.extend(rng.choice(idx, min(PIXELS_PER_CLASS, len(idx)), replace=False))
    return X[keep], y[keep].astype(str)


def find_spots(model, X, obj):
    """Detect spots. Returns {class: (map, count, area %, confidence %)}."""
    proba = model.predict_proba(X)
    best = proba.argmax(axis=1)
    results = {}
    for k, name in enumerate(model.classes_):
        if name == "clean":
            continue
        hit = np.zeros(obj.shape, bool)
        hit[obj] = (best == k) & (proba[:, k] > PROB_THRESHOLD)
        blobs, _ = ndimage.label(hit)
        sizes = np.bincount(blobs.ravel())
        good = np.flatnonzero(sizes >= MIN_SPOT_PIXELS)
        good = good[good != 0]
        final = np.isin(blobs, good)
        if len(good):
            conf = proba[final[obj], k].mean() * 100
            results[str(name)] = (final, len(good), final.sum() / obj.sum() * 100, conf)
    return results
