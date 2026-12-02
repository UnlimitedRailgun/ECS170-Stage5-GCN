"""Test scores from node-level predictions, with true classes on matrix rows."""

import numpy as np

from local_code.base_class.evaluate import evaluate


def classification_metrics(target, prediction, n_classes):
    target = np.asarray(target, dtype=np.int64)
    prediction = np.asarray(prediction, dtype=np.int64)
    if target.ndim != 1 or target.shape != prediction.shape or not target.size:
        raise ValueError("Expected two equally sized, nonempty vectors of class indices")
    if min(target.min(), prediction.min()) < 0 or max(target.max(), prediction.max()) >= n_classes:
        raise ValueError("Class index outside the declared range")
    matrix = np.bincount(target * n_classes + prediction, minlength=n_classes**2)
    matrix = matrix.reshape(n_classes, n_classes)
    true_positive = matrix.diagonal().astype(float)
    support = matrix.sum(axis=1)
    predicted_count = matrix.sum(axis=0)

    def divide(numerator, denominator):
        return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0)

    precision = divide(true_positive, predicted_count)
    recall = divide(true_positive, support)
    f1 = divide(2 * true_positive, support + predicted_count)
    return {
        "n_test": int(target.size), "correct": int(true_positive.sum()),
        "accuracy": float(true_positive.sum() / target.size),
        "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()), "confusion_matrix": matrix.tolist(),
        "per_class": [
            {"index": k, "support": int(support[k]), "precision": float(precision[k]),
             "recall": float(recall[k]), "f1": float(f1[k])} for k in range(n_classes)
        ],
    }


class ClassificationScores(evaluate):
    def evaluate(self):
        return classification_metrics(*self.data)
