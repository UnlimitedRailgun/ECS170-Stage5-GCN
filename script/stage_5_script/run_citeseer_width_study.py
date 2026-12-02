"""Compare GCN widths on paired Citeseer splits, with a separate input-dropout check."""

import argparse
import random
from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from local_code.stage_5_code.dataset import CitationLoader
from local_code.stage_5_code.experiment import VARIANTS, save_json, write_rows
from local_code.stage_5_code.model import NodeClassifier


WIDTHS = ("gcn16", "gcn32")
WITH_INPUT_DROPOUT = ("gcn16_input_dropout", "gcn32_input_dropout")
SPLITS = {
    "original": (range(170, 180), WIDTHS),
    "candidate": (range(180, 190), WIDTHS + WITH_INPUT_DROPOUT),
    "confirmation": (range(190, 200), WIDTHS),
}
MODEL_SEED = 170
EPOCHS = 150


class InputDropoutGCN(NodeClassifier):
    def forward(self, features, adjacency):
        if self.training:
            values = F.dropout(features.values(), p=0.5, training=True)
            features = torch.sparse_csr_tensor(
                features.crow_indices(), features.col_indices(), values, size=features.shape)
        return super().forward(features, adjacency)


def predict(graph, variant):
    random.seed(MODEL_SEED)
    np.random.seed(MODEL_SEED)
    torch.manual_seed(MODEL_SEED)
    hidden, use_edges = VARIANTS[variant.removesuffix("_input_dropout")]
    classifier = InputDropoutGCN if variant in WITH_INPUT_DROPOUT else NodeClassifier
    model = classifier(graph.x.shape[1], hidden, len(graph.classes), dropout=0.5, use_edges=use_edges)
    _, predicted, _ = model.run(graph.x, graph.adj, graph.train, graph.y[graph.train], EPOCHS)
    return predicted[graph.test.numpy()]


def run_study(data, output):
    torch.set_num_threads(4)
    scores, predictions, summaries = [], [], []
    for group, (seeds, variants) in SPLITS.items():
        accuracies, differences = defaultdict(list), defaultdict(list)
        for seed in seeds:
            graph = CitationLoader(data, "citeseer", seed).load()
            labels = graph.y[graph.test].numpy()
            test_nodes = graph.node_ids[graph.test.numpy()]
            by_model = {variant: predict(graph, variant) for variant in variants}
            baseline_correct = np.count_nonzero(by_model["gcn16"] == labels)
            for variant, predicted in by_model.items():
                correct = np.count_nonzero(predicted == labels)
                accuracy = 100 * correct / len(labels)
                change = 100 * (correct - baseline_correct) / len(labels)
                scores.append((group, seed, MODEL_SEED, variant, len(labels), correct, accuracy, change))
                accuracies[variant].append(accuracy)
                differences[variant].append(change)
            for i, (node, label) in enumerate(zip(test_nodes, labels, strict=True)):
                row = [by_model[v][i] if v in by_model else "" for v in WIDTHS + WITH_INPUT_DROPOUT]
                predictions.append((group, seed, MODEL_SEED, node, label, *row))
            print(f"{group}: completed split {seed}", flush=True)
        for variant in variants:
            values, gains = accuracies[variant], differences[variant]
            summaries.append((group, variant, len(values), mean(values), stdev(values) / sqrt(len(values)),
                              mean(gains), stdev(gains) / sqrt(len(gains))))

    write_rows(output / "predictions.csv", ["group", "split_seed", "model_seed", "node_id", "true_class",
               *WIDTHS, *WITH_INPUT_DROPOUT], predictions)
    write_rows(output / "per_split.csv", ["group", "split_seed", "model_seed", "model", "n_test",
               "correct", "accuracy_pct", "change_vs_gcn16_pp"], scores)
    write_rows(output / "summary.csv", ["group", "model", "n_splits", "mean_accuracy_pct",
               "accuracy_se_pp", "mean_change_vs_gcn16_pp", "paired_change_se_pp"], summaries)
    save_json(output / "settings.json", {
        "dataset": "citeseer", "source_sha256": graph.description["sha256"],
        "groups": {name: {"split_seeds": list(seeds), "models": list(variants)}
                   for name, (seeds, variants) in SPLITS.items()},
        "model_seed": MODEL_SEED, "epochs": EPOCHS, "checkpoint": "final epoch",
        "training_labels_per_class": 20, "test_nodes_per_class": 200, "validation_nodes": 0,
        "optimizer": "Adam", "learning_rate": 0.01, "weight_decay_input_weight_only": 0.0005,
        "hidden_dropout": 0.5, "input_dropout": {v: 0.5 if v in WITH_INPUT_DROPOUT else 0.0
                                                  for v in WIDTHS + WITH_INPUT_DROPOUT},
        "biases": "trainable for every model", "device": "cpu", "threads": 4,
        "torch_version": str(torch.__version__), "data_split_rng": "numpy.random.default_rng",
        "uncertainty": "sample standard deviation across splits divided by sqrt(n_splits)",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("stage_5_data"))
    parser.add_argument("--output", type=Path, default=Path("results_new/citeseer_width"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        result = Path(temp) / "results"
        result.mkdir()
        run_study(args.data, result)
        result.rename(args.output)


if __name__ == "__main__":
    main()
