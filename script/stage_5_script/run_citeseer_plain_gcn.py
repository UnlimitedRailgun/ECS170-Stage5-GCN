"""Reproduce the ordinary two-layer Citeseer GCN comparison on 20 course splits."""

import argparse
import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

from local_code.stage_5_code.dataset import CitationLoader
from local_code.stage_5_code.experiment import save_json, write_rows
from local_code.stage_5_code.model import NodeClassifier


@dataclass(frozen=True)
class Recipe:
    name: str
    width: int
    input_dropout: float
    hidden_dropout: float
    weight_decay: float = 0.0005
    train_bias: bool = False
    label_smoothing: float = 0.0
    learning_rate: float = 0.01


REPORTED = Recipe("strong_decay64", 64, 0.5, 0.5, weight_decay=0.002)
RECIPES = (
    Recipe("reference32", 32, 0.0, 0.5, train_bias=True),
    Recipe("drop32", 32, 0.5, 0.5),
    Recipe("drop64", 64, 0.5, 0.5),
    Recipe("drop128", 128, 0.5, 0.5),
    Recipe("reference64", 64, 0.0, 0.5, train_bias=True),
    Recipe("light_decay64", 64, 0.5, 0.5, weight_decay=0.0001),
    REPORTED,
    Recipe("high_dropout64", 64, 0.65, 0.65),
    Recipe("smooth64", 64, 0.35, 0.5, train_bias=True, label_smoothing=0.08),
    Recipe("fast64", 64, 0.5, 0.5, learning_rate=0.02),
)
GROUPS = {"original": range(170, 180), "new": range(230, 240)}
MODEL_SEED = 170
EPOCHS = (75, 150)


class SplitResult(NamedTuple):
    group: str
    split_seed: int
    model_seed: int
    setting: str
    epochs: int
    test_nodes: int
    correct: int
    accuracy_pct: str
    prediction_sha256: str


SUMMARY_FIELDS = (
    "group",
    "setting",
    "epochs",
    "n_splits",
    "total_correct",
    "total_test",
    "mean_accuracy_pct",
    "standard_error_pp",
    "splits_above_67_4",
)


def train(graph, recipe, checkpoints):
    torch.manual_seed(MODEL_SEED)
    model = NodeClassifier(
        graph.x.shape[1], recipe.width, len(graph.classes), recipe.hidden_dropout
    )
    model.hidden_bias.requires_grad_(recipe.train_bias)
    model.output_bias.requires_grad_(recipe.train_bias)
    optimizer = torch.optim.Adam(
        [
            {"params": [model.input_weight], "weight_decay": recipe.weight_decay},
            {"params": [model.hidden_bias, model.output_weight, model.output_bias]},
        ],
        lr=recipe.learning_rate,
    )
    labels = graph.y[graph.train]
    features = graph.x
    history, predictions = [], {}
    for epoch in range(1, max(checkpoints) + 1):
        model.train()
        inputs = features
        if recipe.input_dropout:
            values = F.dropout(features.values(), p=recipe.input_dropout, training=True)
            inputs = torch.sparse_csr_tensor(
                features.crow_indices(), features.col_indices(), values, size=features.shape
            )
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(inputs, graph.adj)
        loss = F.cross_entropy(logits[graph.train], labels, label_smoothing=recipe.label_smoothing)
        loss.backward()
        optimizer.step()
        history.append(loss.item())
        if epoch in checkpoints:
            model.eval()
            with torch.no_grad():
                logits, _ = model(features, graph.adj)
                predictions[epoch] = logits[graph.test].argmax(dim=1).numpy()
    return history, predictions


def prediction_digest(node_ids, truth, predicted):
    """SHA-256 of (node ID, true class, prediction), sorted by ID, as little-endian int64."""
    rows = np.column_stack((node_ids, truth, predicted))
    ordered = np.ascontiguousarray(rows[np.argsort(node_ids)], dtype="<i8")
    return sha256(ordered.tobytes()).hexdigest()


def summarize(split_rows):
    grouped = {}
    for row in split_rows:
        key = row.group, row.setting, row.epochs
        grouped.setdefault(key, []).append(row)
    summaries = []
    for (group, setting, epoch), rows in grouped.items():
        accuracies = [100 * row.correct / row.test_nodes for row in rows]
        summaries.append(
            (
                group,
                setting,
                epoch,
                len(rows),
                sum(row.correct for row in rows),
                sum(row.test_nodes for row in rows),
                f"{mean(accuracies):.8f}",
                f"{stdev(accuracies) / sqrt(len(rows)):.8f}",
                sum(a > 67.4 for a in accuracies),
            )
        )
    return summaries


def verify_reference(split_rows, reference):
    with reference.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {(r["group"], int(r["split_seed"]), r["setting"], int(r["epochs"])): r for r in rows}
    if len(expected) != len(rows):
        raise ValueError(f"Duplicate setting or split in {reference}")
    for group, seed, model_seed, setting, epoch, total, correct, _, digest in split_rows:
        key = group, seed, setting, epoch
        ref = expected.get(key)
        if ref is None or (
            int(ref["model_seed"]),
            int(ref["test_nodes"]),
            int(ref["correct"]),
            ref["prediction_sha256"],
        ) != (model_seed, total, correct, digest):
            raise ValueError(f"Prediction mismatch against {reference} for {key}")
    print(
        f"Matched the published counts and per-node prediction digests for {len(split_rows)} runs."
    )


def experiment(data, stage, recipes, checkpoints, groups, reference=None):
    columns = [f"{recipe.name}@{ep}" for recipe in recipes for ep in checkpoints]
    split_rows, losses = [], []
    with (stage / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("group", "split_seed", "node_id", "true_class", *columns))
        for group in groups:
            for seed in GROUPS[group]:
                graph = CitationLoader(data, "citeseer", seed).load()
                node_ids = graph.node_ids[graph.test.numpy()]
                truth = graph.y[graph.test].numpy()
                train_labels = graph.y[graph.train].numpy()
                if (
                    np.bincount(train_labels).tolist() != [20] * 6
                    or np.bincount(truth).tolist() != [200] * 6
                ):
                    raise ValueError(f"Unexpected Citeseer class quotas on split {seed}")
                if np.intersect1d(graph.train.numpy(), graph.test.numpy()).size:
                    raise ValueError(f"Training and test nodes overlap on split {seed}")
                guesses = []
                for recipe in recipes:
                    history, by_epoch = train(graph, recipe, checkpoints)
                    losses.extend(
                        (group, seed, recipe.name, ep, loss) for ep, loss in enumerate(history, 1)
                    )
                    for ep in checkpoints:
                        pred = by_epoch[ep]
                        correct = int(np.count_nonzero(pred == truth))
                        split_rows.append(
                            SplitResult(
                                group,
                                seed,
                                MODEL_SEED,
                                recipe.name,
                                ep,
                                len(truth),
                                correct,
                                f"{100 * correct / len(truth):.8f}",
                                prediction_digest(node_ids, truth, pred),
                            )
                        )
                        guesses.append(pred)
                writer.writerows(
                    (group, seed, *values) for values in zip(node_ids, truth, *guesses, strict=True)
                )
                print(f"Scored Citeseer split {seed}", flush=True)
    if reference is not None:
        verify_reference(split_rows, reference)
    write_rows(stage / "per_split.csv", SplitResult._fields, split_rows)
    write_rows(stage / "summary.csv", SUMMARY_FIELDS, summarize(split_rows))
    write_rows(
        stage / "training_curve.csv",
        ("group", "split_seed", "setting", "epoch", "training_loss"),
        losses,
    )
    save_json(
        stage / "settings.json",
        {
            "dataset": "Citeseer",
            "model": "one ordinary two-layer NodeClassifier with ReLU",
            "inputs": "original row-normalized words and original symmetric normalized citation edges with self-loops",
            "groups": {name: list(GROUPS[name]) for name in groups},
            "model_seed": MODEL_SEED,
            "train_per_class": 20,
            "test_per_class": 200,
            "optimizer": "Adam with weight decay on the first weight matrix only",
            "checkpoints": list(checkpoints),
            "settings": [asdict(recipe) for recipe in recipes],
            "selection": "Fixed settings specified before scoring. The original-group maximum is exploratory.",
            "statistic": "unweighted mean accuracy and sample standard error across ten splits",
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("stage_5_data"))
    parser.add_argument("--output", type=Path, default=Path("results_new/citeseer_plain_gcn"))
    parser.add_argument(
        "--all-settings", action="store_true", help="run all 20 settings (default: reported GCN-64)"
    )
    parser.add_argument(
        "--group", choices=tuple(GROUPS), help="run only one of the two ten-split groups"
    )
    parser.add_argument(
        "--reference", type=Path, help="check per-node digests against the published per_split.csv"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    if args.reference is not None and not args.reference.is_file():
        parser.error("The reference per_split.csv file must exist")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    recipes = RECIPES if args.all_settings else (REPORTED,)
    checkpoints = EPOCHS if args.all_settings else (75,)
    groups = (args.group,) if args.group else tuple(GROUPS)
    with TemporaryDirectory(dir=args.output.parent) as work:
        stage = Path(work) / "results"
        stage.mkdir()
        experiment(args.data, stage, recipes, checkpoints, groups, args.reference)
        stage.rename(args.output)


if __name__ == "__main__":
    main()
