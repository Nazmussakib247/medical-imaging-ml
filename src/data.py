"""Download and load PneumoniaMNIST (MedMNIST v2).

PneumoniaMNIST is released under CC BY 4.0 by the MedMNIST team.
Images are 28x28 grayscale pediatric chest X-rays, label 0 = normal, 1 = pneumonia.
"""
import os
import urllib.request

import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
FILE_NAME = "pneumoniamnist.npz"

# official Zenodo record first, Hugging Face mirror as backup
URLS = [
    "https://zenodo.org/records/10519652/files/pneumoniamnist.npz?download=1",
    "https://huggingface.co/datasets/albertvillanova/medmnist-v2/resolve/main/data/pneumoniamnist.npz",
]

CLASS_NAMES = ["normal", "pneumonia"]
EXPECTED_KEYS = [
    "train_images", "train_labels",
    "val_images", "val_labels",
    "test_images", "test_labels",
]


def download(data_dir=DATA_DIR):
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, FILE_NAME)
    if os.path.exists(path):
        return path
    last_error = None
    for url in URLS:
        try:
            print("downloading", url)
            urllib.request.urlretrieve(url, path + ".part")
            os.replace(path + ".part", path)
            return path
        except Exception as e:  # try the next mirror
            print("failed:", e)
            last_error = e
    raise RuntimeError("could not download dataset: %s" % last_error)


def load_npz(path):
    raw = np.load(path)
    for key in EXPECTED_KEYS:
        if key not in raw.files:
            raise ValueError("missing key in npz file: " + key)
    splits = {}
    for name in ["train", "val", "test"]:
        x = raw[name + "_images"]
        y = raw[name + "_labels"].reshape(-1).astype(int)
        if len(x) != len(y):
            raise ValueError("image/label count mismatch in " + name)
        splits[name] = (x, y)
    return splits


def to_features(images):
    """Flatten 28x28 uint8 images into float vectors in [0, 1]."""
    x = np.asarray(images, dtype=np.float32)
    return x.reshape(len(x), -1) / 255.0


def load_dataset(path=None):
    if path is None:
        path = download()
    splits = load_npz(path)
    out = {}
    for name, (x, y) in splits.items():
        out[name] = (to_features(x), y)
    return out
