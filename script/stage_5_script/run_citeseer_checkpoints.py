"""Select a two-layer GCN training schedule using only the 120 training labels."""

import argparse
import csv
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import torch
from sklearn.model_selection import StratifiedKFold
from torch.nn import functional as F

from local_code.stage_5_code.dataset import CitationLoader
from local_code.stage_5_code.experiment import save_json, write_rows
from local_code.stage_5_code.metrics import classification_metrics
from local_code.stage_5_code.model import NodeClassifier
from script.stage_5_script.run_citeseer_control import CiteseerControlGCN


GROUPS = {"original": range(170, 180), "fresh": range(220, 230)}
CONFIGS = ("hidden_dropout", "input_hidden_dropout_zero_bias")
EPOCHS = (25, 50, 75, 100, 150, 200)
BASELINE = (CONFIGS[0], 150)
MODEL_SEED = 170


def make_model(graph, config):
    torch.manual_seed(MODEL_SEED)
    if config == CONFIGS[0]:
        return NodeClassifier(graph.x.shape[1], 32, len(graph.classes), 0.5)
    return CiteseerControlGCN(graph, hidden=32)


def validate(data, output, group):
    target = output / f"validation_{group}.csv"
    if target.exists():
        raise FileExistsError(target)
    records = []
    for seed in GROUPS[group]:
        graph = CitationLoader(data, "citeseer", seed).load()
        rows, labels = graph.train, graph.y[graph.train]
        folds = StratifiedKFold(n_splits=4, shuffle=True, random_state=1700 + seed)
        for fold, (train, val) in enumerate(folds.split(rows.numpy(), labels.numpy()), 1):
            for config in CONFIGS:
                def record(epoch, model):
                    if epoch in EPOCHS:
                        model.eval()
                        with torch.no_grad():
                            logits = model(graph.x, graph.adj)[0][rows[val]]
                            correct = (logits.argmax(1) == labels[val]).sum().item()
                            loss = F.cross_entropy(logits, labels[val], reduction="sum").item()
                        records.append((seed, fold, config, epoch, len(train), len(val), correct, loss))
                        model.train()

                model = make_model(graph, config)
                model.run(graph.x, graph.adj, rows[train], labels[train], max(EPOCHS), after_epoch=record)
        print(f"Validated {group} split {seed}", flush=True)
    with TemporaryDirectory(dir=output) as work:
        stage = Path(work) / target.name
        write_rows(stage, ["split_seed", "fold", "config", "epoch", "n_train", "n_val", "correct",
                           "sum_cross_entropy"], records)
        stage.rename(target)


def read_choices(output, group):
    totals = defaultdict(list)
    seen = set()
    with (output / f"validation_{group}.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            seed, fold, config, epoch = int(row["split_seed"]), int(row["fold"]), row["config"], int(row["epoch"])
            correct, loss = int(row["correct"]), float(row["sum_cross_entropy"])
            key = (seed, fold, config, epoch)
            if (key in seen or (row["n_train"], row["n_val"]) != ("90", "30") or not 0 <= correct <= 30
                    or not math.isfinite(loss) or loss < 0):
                raise ValueError(f"Invalid validation record {key}")
            seen.add(key)
            totals[seed, config, epoch].append((correct, loss))
    if seen != set(product(GROUPS[group], range(1, 5), CONFIGS, EPOCHS)):
        raise ValueError("Incomplete validation results")
    def rank(seed, choice):
        correct, losses = zip(*totals[seed, *choice])
        return -sum(correct), sum(losses)
    return {seed: min(product(CONFIGS, EPOCHS), key=lambda choice: rank(seed, choice)) for seed in GROUPS[group]}


def evaluate(data, output):
    choices = {g: read_choices(output, g) for g in GROUPS}
    dest = output / "evaluation"
    if dest.exists():
        raise FileExistsError(dest)
    scores, predictions, curves, summary = [], [], [], []
    for group, seeds in GROUPS.items():
        accuracy = defaultdict(list)
        for seed in seeds:
            graph = CitationLoader(data, "citeseer", seed).load()
            chosen = choices[group][seed]
            runs = {}
            for config, epoch in dict.fromkeys((BASELINE, chosen)):
                model = make_model(graph, config)
                history, predicted, _ = model.run(graph.x, graph.adj, graph.train, graph.y[graph.train], epoch)
                runs[config, epoch] = history, predicted[graph.test.numpy()]
            labels = graph.y[graph.test].numpy()
            for name, choice in (("baseline", BASELINE), ("selected", chosen)):
                history, pred = runs[choice]
                metrics = classification_metrics(labels, pred, len(graph.classes))
                values = [100 * metrics[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")]
                scores.append((group, seed, MODEL_SEED, name, *choice, len(labels), metrics["correct"], *values))
                curves.extend((group, seed, name, epoch, loss) for epoch, loss in enumerate(history, 1))
                accuracy[name].append(values[0])
            predictions.extend((group, seed, MODEL_SEED, node, y, b, p) for node, y, b, p in zip(
                graph.node_ids[graph.test.numpy()], labels, runs[BASELINE][1], runs[chosen][1], strict=True))
        for name, values in accuracy.items():
            paired = [new - old for new, old in zip(values, accuracy["baseline"], strict=True)]
            summary.append((group, name, len(values), mean(values), stdev(values) / math.sqrt(len(values)),
                            mean(paired), stdev(paired) / math.sqrt(len(paired))))
    with TemporaryDirectory(dir=output) as work:
        stage = Path(work) / dest.name
        stage.mkdir()
        write_rows(stage / "summary.csv", ["group", "model", "n_splits", "mean_accuracy_pct", "accuracy_se_pp",
                   "paired_gain_pp", "paired_gain_se_pp"], summary)
        write_rows(stage / "per_split.csv", ["group", "split_seed", "model_seed", "model", "config", "epochs",
                   "n_test", "correct", "accuracy_pct", "macro_precision_pct", "macro_recall_pct", "macro_f1_pct"], scores)
        write_rows(stage / "predictions.csv", ["group", "split_seed", "model_seed", "node_id", "true_class",
                   "baseline", "selected"], predictions)
        write_rows(stage / "training_curve.csv", ["group", "split_seed", "model", "epoch", "train_cross_entropy"], curves)
        save_json(stage / "settings.json", {
            "dataset": "citeseer", "source_sha256": graph.description["sha256"],
            "groups": {name: list(seeds) for name, seeds in GROUPS.items()}, "model_seed": MODEL_SEED,
            "features": "unmodified course words", "graph": "original normalized course citation adjacency",
            "hidden_units": 32, "hidden_dropout": 0.5, "optimizer": "Adam", "learning_rate": 0.01,
            "weight_decay_input_weight_only": 0.0005, "train_per_class": 20, "test_per_class": 200,
            "extra_validation_labels": 0, "folds": 4, "fold_seed": "1700 + split_seed",
            "selection": "maximize total validation correct, then minimize total validation cross-entropy, then list order",
            "configs": {CONFIGS[0]: "trainable biases, hidden dropout only",
                        CONFIGS[1]: "frozen zero biases, 0.5 input and hidden dropout"}, "epochs": EPOCHS,
            "baseline": list(BASELINE), "threads": 4, "torch_version": str(torch.__version__),
        })
        stage.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("stage_5_data"))
    parser.add_argument("--output", type=Path, default=Path("results_new/citeseer_checkpoints"))
    parser.add_argument("--step", choices=("all", "select-original", "select-fresh", "evaluate"), default="all")
    args = parser.parse_args()
    if args.step == "all" and args.output.exists():
        parser.error("Choose a new output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    for group in GROUPS:
        if args.step in ("all", f"select-{group}"):
            validate(args.data, args.output, group)
    if args.step in ("all", "evaluate"):
        evaluate(args.data, args.output)


if __name__ == "__main__":
    main()
