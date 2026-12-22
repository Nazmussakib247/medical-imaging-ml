import numpy as np
import pytest

from src.data import load_npz, to_features


def make_fake_npz(path, n=20):
    rng = np.random.default_rng(0)
    arrays = {}
    for split in ["train", "val", "test"]:
        arrays[split + "_images"] = rng.integers(0, 256, size=(n, 28, 28), dtype=np.uint8)
        arrays[split + "_labels"] = rng.integers(0, 2, size=(n, 1))
    np.savez(path, **arrays)


def test_load_npz_shapes(tmp_path):
    path = tmp_path / "fake.npz"
    make_fake_npz(path)
    splits = load_npz(path)
    assert set(splits) == {"train", "val", "test"}
    x, y = splits["train"]
    assert x.shape == (20, 28, 28)
    assert y.shape == (20,)


def test_missing_key_raises(tmp_path):
    path = tmp_path / "bad.npz"
    np.savez(path, train_images=np.zeros((2, 28, 28)))
    with pytest.raises(ValueError):
        load_npz(path)


def test_to_features_range():
    images = np.array([np.zeros((28, 28)), np.full((28, 28), 255)], dtype=np.uint8)
    x = to_features(images)
    assert x.shape == (2, 784)
    assert x.min() == 0.0
    assert x.max() == 1.0
