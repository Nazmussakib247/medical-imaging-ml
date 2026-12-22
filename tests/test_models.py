import numpy as np

from src.evaluate import compute_metrics, positive_scores
from src.models import MODELS


def toy_data(n=200):
    # two classes that differ in mean brightness, easy to separate
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, size=n)
    x = rng.normal(0.3, 0.1, size=(n, 784)) + y[:, None] * 0.3
    return x.astype(np.float32), y


def test_models_learn_simple_pattern():
    x, y = toy_data()
    for name, build in MODELS.items():
        model = build()
        model.fit(x[:150], y[:150])
        acc = (model.predict(x[150:]) == y[150:]).mean()
        assert acc > 0.9, name


def test_compute_metrics_perfect():
    y = np.array([0, 0, 1, 1])
    m = compute_metrics(y, y, np.array([0.1, 0.2, 0.8, 0.9]), ["a", "b"])
    assert m["accuracy"] == 1.0
    assert m["roc_auc"] == 1.0
    assert m["confusion_matrix"] == [[2, 0], [0, 2]]
    assert m["per_class"]["b"]["recall"] == 1.0


def test_positive_scores_shape():
    x, y = toy_data(60)
    model = MODELS["logistic_regression"]()
    model.fit(x, y)
    s = positive_scores(model, x)
    assert s.shape == (60,)
