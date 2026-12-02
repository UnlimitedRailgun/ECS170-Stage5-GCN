"""Independently re-score predictions and replay the saved reference checkpoints."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from local_code.stage_5_code.dataset import CitationLoader, TEST_PER_CLASS
from local_code.stage_5_code.model import NodeClassifier


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require_equal(left, right, label):
    if not np.array_equal(left, right):
        raise ValueError(f"Mismatch in {label}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--data", type=Path, help="Optional path to the extracted instructor datasets")
    args = parser.parse_args()
    config = read_json(args.results / "settings.json")
    torch.set_num_threads(config["threads"])
    runs = replays = 0
    for dataset in config["datasets"]:
        folder = args.results / dataset
        info = read_json(folder / "dataset.json")
        classes = np.arange(len(info["classes"]))
        splits = np.genfromtxt(folder / "split.csv", delimiter=",", names=True, encoding="utf-8", dtype=None)
        require_equal(np.unique(splits["node_id"]).size, info["nodes"], "unique node IDs")
        require_equal(len(splits), info["nodes"], "node count")
        train = splits[splits["partition"] == "train"]
        test = splits[splits["partition"] == "test"]
        require_equal(np.bincount(train["class_index"], minlength=len(classes)), np.full(len(classes), 20), "train quota")
        require_equal(np.bincount(test["class_index"], minlength=len(classes)), np.full(len(classes), TEST_PER_CLASS[dataset]), "test quota")
        if np.intersect1d(train["node_id"], test["node_id"]).size:
            raise ValueError("Overlapping training/test IDs")
        graph = None
        if args.data:
            graph = CitationLoader(args.data, dataset, config["split_seed"]).load()
            if graph.description != info:
                raise ValueError("Dataset metadata or input file hashes differ")
            require_equal(graph.node_ids[graph.train.numpy()], train["node_id"], "reloaded training set")
            require_equal(graph.node_ids[graph.test.numpy()], test["node_id"], "reloaded test set")
            require_equal(graph.y.numpy(), splits["class_index"], "source file labels")
        for variant in config["variants"]:
            for seed in config["model_seeds"]:
                run = folder / variant / str(seed)
                metrics = read_json(run / "metrics.json")
                pred = np.genfromtxt(run / "predictions.csv", delimiter=",", names=True, dtype=np.int64)
                require_equal(pred["node_id"], test["node_id"], "test IDs")
                require_equal(pred["true_class"], test["class_index"], "test labels")
                y, yhat = pred["true_class"], pred["predicted_class"]
                p, r, f, _ = precision_recall_fscore_support(y, yhat, labels=classes, average="macro", zero_division=0)
                np.testing.assert_allclose([accuracy_score(y, yhat), p, r, f],
                                           [metrics[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")],
                                           rtol=0, atol=1e-12)
                require_equal(confusion_matrix(y, yhat, labels=classes), metrics["confusion_matrix"], "confusion counts")
                require_equal(int((y == yhat).sum()), metrics["correct"], "correct count")
                with (run / "history.csv").open() as log:
                    epochs = list(csv.DictReader(log))
                require_equal([int(row["epoch"]) for row in epochs], np.arange(1, config["epochs"] + 1), "epochs")
                loss = [float(row["training_cross_entropy"]) for row in epochs]
                if not np.isfinite(loss).all():
                    raise ValueError("Non-finite training loss")
                require_equal([loss[0], loss[-1]], [metrics["initial_train_loss"], metrics["final_train_loss"]], "logged loss")
                if graph is not None and variant == "gcn16" and seed == config["model_seeds"][0]:
                    model = NodeClassifier(info["features"], 16, len(classes), 0.5)
                    model.load_state_dict(torch.load(run / "weights.pt", map_location="cpu", weights_only=True))
                    model.eval()
                    with torch.no_grad():
                        logits, embeddings = model(graph.x, graph.adj)
                    require_equal(logits[graph.test].argmax(1).numpy(), yhat, "checkpoint predictions")
                    with np.load(run / "embeddings.npz", allow_pickle=False) as saved:
                        require_equal(saved["node_ids"], graph.node_ids, "embedding IDs")
                        np.testing.assert_allclose(saved["embeddings"], embeddings.numpy(), rtol=1e-5, atol=1e-6)
                    replays += 1
                runs += 1
        print(f"{dataset}: {len(train)} training and {len(test)} test nodes verified")
    print(f"Verified {runs} sets of test predictions and {replays} reference checkpoints.")


if __name__ == "__main__":
    main()
