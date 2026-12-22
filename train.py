"""Train and compare models on PneumoniaMNIST.

Usage:
    python train.py                 # downloads data into ./data
    python train.py --data path.npz # use a file you already have
"""
import argparse
import json
import os
import time

from src.data import CLASS_NAMES, load_dataset
from src.evaluate import compute_metrics, positive_scores
from src.models import MODELS
from src.plots import plot_confusion, plot_roc, plot_samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=None, help="path to pneumoniamnist.npz")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    data = load_dataset(args.data)
    x_train, y_train = data["train"]
    x_val, y_val = data["val"]
    x_test, y_test = data["test"]
    print("train", x_train.shape, "val", x_val.shape, "test", x_test.shape)

    plot_samples(x_train, y_train, CLASS_NAMES, os.path.join(args.out, "samples.png"))

    report = {"splits": {
        "train": len(y_train), "val": len(y_val), "test": len(y_test)}}
    fitted = {}
    for name, build in MODELS.items():
        start = time.time()
        model = build()
        model.fit(x_train, y_train)
        seconds = time.time() - start
        val_pred = model.predict(x_val)
        val_metrics = compute_metrics(y_val, val_pred, positive_scores(model, x_val), CLASS_NAMES)
        print("%-20s val acc %.4f  val macro-F1 %.4f  (%.1fs)" % (
            name, val_metrics["accuracy"], val_metrics["macro_f1"], seconds))
        fitted[name] = model
        report[name] = {"train_seconds": round(seconds, 1), "val": val_metrics}

    # model selection uses the validation set only, test is touched once at the end
    best = max(fitted, key=lambda n: report[n]["val"]["macro_f1"])
    report["best_model_by_val_macro_f1"] = best

    curves = {}
    for name, model in fitted.items():
        test_score = positive_scores(model, x_test)
        test_metrics = compute_metrics(y_test, model.predict(x_test), test_score, CLASS_NAMES)
        report[name]["test"] = test_metrics
        curves[name] = (y_test, test_score, test_metrics["roc_auc"])
        plot_confusion(test_metrics["confusion_matrix"], CLASS_NAMES,
                       name + " (test)", os.path.join(args.out, "confusion_%s.png" % name))
        print("%-20s test acc %.4f  test macro-F1 %.4f  test AUC %.4f" % (
            name, test_metrics["accuracy"], test_metrics["macro_f1"], test_metrics["roc_auc"]))
    plot_roc(curves, os.path.join(args.out, "roc_test.png"))

    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("best on validation:", best)


if __name__ == "__main__":
    main()
