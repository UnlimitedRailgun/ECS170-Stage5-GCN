"""Compare two GCN regularization settings on the same ten course Citeseer splits."""

import argparse
from csv import DictReader
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from local_code.stage_5_code.dataset import CitationLoader
from local_code.stage_5_code.experiment import save_json, write_rows
from local_code.stage_5_code.model import NodeClassifier


SPLIT_SEEDS = range(170, 180)
MODEL_SEED = 170


class CiteseerControlGCN(NodeClassifier):
    def __init__(self, graph, hidden=16):
        super().__init__(graph.x.shape[1], hidden, len(graph.classes), dropout=0.5)
        self.hidden_bias.requires_grad_(False)
        self.output_bias.requires_grad_(False)

    def forward(self, features, adjacency):
        if self.training:
            values = F.dropout(features.values(), p=0.5, training=True)
            features = torch.sparse_csr_tensor(
                features.crow_indices(), features.col_indices(), values, size=features.shape)
        return super().forward(features, adjacency)


def read_baseline(path):
    predictions = {seed: {} for seed in SPLIT_SEEDS}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in DictReader(stream):
            if row["dataset"] != "citeseer" or int(row["model_seed"]) != MODEL_SEED:
                continue
            seed, node = int(row["split_seed"]), int(row["node_id"])
            if seed not in predictions or node in predictions[seed]:
                raise ValueError(f"Unexpected baseline split or duplicate node: {seed}, {node}")
            predictions[seed][node] = int(row["true_class"]), int(row["predicted_class"])
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("stage_5_data"))
    parser.add_argument("--baseline", type=Path, default=Path("results/split_study/predictions.csv"))
    parser.add_argument("--output", type=Path, default=Path("results_new/citeseer_control"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    previous = read_baseline(args.baseline)
    torch.set_num_threads(4)
    scores, predictions = [], []

    for seed in SPLIT_SEEDS:
        graph = CitationLoader(args.data, "citeseer", seed).load()
        train_labels = graph.y[graph.train]
        if torch.bincount(train_labels, minlength=6).tolist() != [20] * 6:
            raise ValueError(f"Training quota mismatch on split {seed}")
        if set(graph.train.tolist()).intersection(graph.test.tolist()):
            raise ValueError(f"Training and test nodes overlap on split {seed}")
        torch.manual_seed(MODEL_SEED)
        model = CiteseerControlGCN(graph)
        _, all_predictions, _ = model.run(graph.x, graph.adj, graph.train, train_labels, 150)

        test_nodes = graph.node_ids[graph.test.numpy()].tolist()
        labels = graph.y[graph.test]
        if torch.bincount(labels, minlength=6).tolist() != [200] * 6:
            raise ValueError(f"Test quota mismatch on split {seed}")
        true_classes = labels.tolist()
        baseline = previous[seed]
        if dict(zip(test_nodes, true_classes, strict=True)) != {n: pair[0] for n, pair in baseline.items()}:
            raise ValueError(f"Test nodes or labels differ from the published split {seed}")

        test_predictions = all_predictions[graph.test.numpy()].tolist()
        old_correct = sum(y == p for y, p in baseline.values())
        new_correct = sum(y == p for y, p in zip(true_classes, test_predictions, strict=True))
        n_test = len(test_nodes)
        scores.append((seed, MODEL_SEED, n_test, old_correct, new_correct,
                       100 * old_correct / n_test, 100 * new_correct / n_test))
        predictions.extend((seed, MODEL_SEED, node, y, p) for node, y, p
                           in zip(test_nodes, true_classes, test_predictions, strict=True))
        print(f"Verified Citeseer split {seed}", flush=True)

    baseline_values = [score[-2] for score in scores]
    control_values = [score[-1] for score in scores]
    changes = [new - old for new, old in zip(control_values, baseline_values, strict=True)]
    summary = [(name, len(values), mean(values), stdev(values) / sqrt(len(values))) for name, values in
               (("baseline", baseline_values), ("input_and_hidden_dropout_zero_bias", control_values),
                ("paired_change", changes))]
    with TemporaryDirectory(dir=args.output.parent) as work:
        stage = Path(work) / "results"
        stage.mkdir()
        write_rows(stage / "per_split.csv", ["split_seed", "model_seed", "n_test", "baseline_correct",
                   "control_correct", "baseline_accuracy_pct", "control_accuracy_pct"], scores)
        write_rows(stage / "predictions.csv", ["split_seed", "model_seed", "node_id",
                   "true_class", "predicted_class"], predictions)
        write_rows(stage / "summary.csv", ["quantity", "n_splits", "mean_pct_or_pp", "standard_error_pp"], summary)
        save_json(stage / "settings.json", {
            "dataset": "citeseer", "split_seeds": list(SPLIT_SEEDS), "model_seed": MODEL_SEED,
            "training_labels_per_class": 20, "test_nodes_per_class": 200, "hidden": 16, "epochs": 150,
            "optimizer": "Adam", "learning_rate": 0.01, "weight_decay_input_only": 0.0005,
            "input_dropout": 0.5, "hidden_dropout": 0.5, "biases": "frozen at zero",
            "checkpoint": "final epoch", "validation_nodes": 0, "threads": 4, "torch_version": str(torch.__version__),
            "reference": "https://github.com/tkipf/gcn/tree/39a4089fe72ad9f055ed6fdb9746abdcfebc4d81/gcn"})
        stage.rename(args.output)


if __name__ == "__main__":
    main()
