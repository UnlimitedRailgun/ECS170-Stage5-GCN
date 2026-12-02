"""Select Citeseer input features using training labels, then evaluate a two-layer GCN."""

import argparse
from collections import defaultdict
from csv import DictReader
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

from local_code.stage_5_code.citeseer_features import REPRESENTATIONS, representations
from local_code.stage_5_code.dataset import CitationLoader
from local_code.stage_5_code.experiment import save_json, write_rows
from local_code.stage_5_code.metrics import classification_metrics
from local_code.stage_5_code.model import NodeClassifier


GROUPS = {"original": range(170, 180), "fresh": range(200, 210)}
MODEL_SEED = 170
EPOCHS = 150
FOLDS = 4


def fit(features, adjacency, rows, labels):
    torch.manual_seed(MODEL_SEED)
    model = NodeClassifier(features.shape[1], 32, 6, dropout=0.5)
    history, predictions, _ = model.run(features, adjacency, rows, labels, EPOCHS)
    return history, predictions


def validate(data, features, group, output):
    filename = f"validation_{group}.csv"
    if (output / filename).exists():
        raise FileExistsError(output / filename)
    validation = []
    for seed in GROUPS[group]:
        graph = CitationLoader(data, "citeseer", seed).load()
        rows, labels = graph.train, graph.y[graph.train]
        folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=1700 + seed)
        for fold, (train, val) in enumerate(folds.split(rows.numpy(), labels.numpy()), 1):
            for name in REPRESENTATIONS:
                _, predicted = fit(features[name], graph.adj, rows[train], labels[train])
                correct = np.count_nonzero(predicted[rows[val].numpy()] == labels[val].numpy())
                validation.append((seed, fold, name, len(train), len(val), correct))
        print(f"Validated {group} split {seed}", flush=True)
    with TemporaryDirectory(dir=output) as temp:
        staged = Path(temp) / filename
        write_rows(staged, ["split_seed", "fold", "representation", "n_train", "n_val", "correct"], validation)
        staged.rename(output / filename)


def read_choices(output, group):
    scores = defaultdict(dict)
    with (output / f"validation_{group}.csv").open(encoding="utf-8", newline="") as stream:
        for row in DictReader(stream):
            seed, fold = int(row["split_seed"]), int(row["fold"])
            name, correct = row["representation"], int(row["correct"])
            if seed not in GROUPS[group] or name not in REPRESENTATIONS or fold not in range(1, FOLDS + 1):
                raise ValueError("Unrecognized validation split, fold or representation")
            if (row["n_train"], row["n_val"]) != ("90", "30") or not 0 <= correct <= 30:
                raise ValueError("Invalid validation counts")
            if fold in scores[seed, name]:
                raise ValueError("Duplicate validation fold")
            scores[seed, name][fold] = correct
    choices = {}
    for seed in GROUPS[group]:
        totals = {}
        for name in REPRESENTATIONS:
            folds = scores[seed, name]
            if len(folds) != FOLDS:
                raise ValueError(f"Incomplete validation for split {seed}, {name}")
            totals[name] = sum(folds.values())
        # Equal totals favor the first (simpler) representation in the fixed list.
        choices[seed] = max(REPRESENTATIONS, key=totals.get)
    return choices


def evaluate(data, features, output):
    # Freeze the selections for both groups before accessing any test labels.
    choices = {group: read_choices(output, group) for group in GROUPS}
    destination = output / "evaluation"
    if destination.exists():
        raise FileExistsError(destination)
    points, predictions, curves, summaries = [], [], [], []
    for group, seeds in GROUPS.items():
        values = defaultdict(list)
        for seed in seeds:
            graph = CitationLoader(data, "citeseer", seed).load()
            chosen = choices[group][seed]
            runs = {name: fit(features[name], graph.adj, graph.train, graph.y[graph.train])
                    for name in dict.fromkeys(("original", chosen))}
            labels = graph.y[graph.test].numpy()
            test = graph.test.numpy()
            test_preds = {}
            for model, name in (("baseline", "original"), ("selected", chosen)):
                history, all_predictions = runs[name]
                test_preds[model] = all_predictions[test]
                scores = classification_metrics(labels, test_preds[model], 6)
                metrics = [100 * scores[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")]
                points.append((group, seed, MODEL_SEED, model, name, len(labels), scores["correct"], *metrics))
                curves.extend((group, seed, model, epoch, loss) for epoch, loss in enumerate(history, 1))
                values[model].append(metrics[0])
            predictions.extend((group, seed, MODEL_SEED, node, label, base, pred) for node, label, base, pred in
                               zip(graph.node_ids[test], labels, test_preds["baseline"], test_preds["selected"],
                                   strict=True))
            print(f"Scored {group} split {seed} with {chosen}", flush=True)
        values["paired_change"] = [b - a for a, b in zip(values["baseline"], values["selected"], strict=True)]
        for name, series in values.items():
            summaries.append((group, name, len(series), mean(series), stdev(series) / sqrt(len(series))))

    with TemporaryDirectory(dir=output) as temp:
        staged = Path(temp) / "evaluation"
        staged.mkdir()
        write_rows(staged / "per_split.csv", ["group", "split_seed", "model_seed", "model", "representation",
                   "n_test", "correct", "accuracy_pct", "macro_precision_pct", "macro_recall_pct", "macro_f1_pct"], points)
        write_rows(staged / "predictions.csv", ["group", "split_seed", "model_seed", "node_id", "true_class",
                   "baseline_pred", "selected_pred"], predictions)
        write_rows(staged / "training_curve.csv", ["group", "split_seed", "model", "epoch", "train_cross_entropy"], curves)
        write_rows(staged / "summary.csv", ["group", "quantity", "n_splits", "mean_pct_or_pp", "standard_error_pp"], summaries)
        save_json(staged / "settings.json", {
            "dataset": "citeseer", "source_sha256": graph.description["sha256"],
            "groups": {g: list(s) for g, s in GROUPS.items()}, "model_seed": MODEL_SEED,
            "epochs": EPOCHS, "hidden": 32, "hidden_dropout": 0.5, "learning_rate": 0.01,
            "weight_decay_input_weight_only": 0.0005, "biases": "trainable", "threads": 4,
            "train_per_class": 20, "test_per_class": 200, "extra_validation_labels": 0,
            "selection": "highest total inner validation accuracy; ties use candidate order",
            "candidates": list(REPRESENTATIONS), "inner_folds": FOLDS, "inner_fold_seed": "1700 + split_seed",
            "text_transform": "L2-normalized TF-IDF, optional rank-64 truncated SVD, and row normalization",
            "context": "own vector plus one- and two-step averages, with separately normalized blocks",
            "text_neighbors": "10 cosine neighbors in the latent text space, excluding self, weighted by positive cosine",
            "propagation": "the GCN uses the original normalized citation matrix in both layers",
            "torch_version": str(torch.__version__),
        })
        staged.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("stage_5_data"))
    parser.add_argument("--output", type=Path, default=Path("results_new/citeseer_features"))
    parser.add_argument("--step", choices=("all", "select-original", "select-fresh", "evaluate"), default="all")
    args = parser.parse_args()
    if args.step == "all" and args.output.exists():
        parser.error("Choose a new output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    graph = CitationLoader(args.data, "citeseer", MODEL_SEED).load()
    features = representations(graph.x, graph.adj)
    for group in GROUPS:
        if args.step in ("all", f"select-{group}"):
            validate(args.data, features, group, args.output)
    if args.step in ("all", "evaluate"):
        evaluate(args.data, features, args.output)


if __name__ == "__main__":
    main()
