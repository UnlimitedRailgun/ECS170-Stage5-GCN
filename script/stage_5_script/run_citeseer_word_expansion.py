"""Compare full-vocabulary GCN inputs and an optional training-label propagation step."""

import argparse
from collections import Counter, defaultdict
from csv import DictReader
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

from local_code.stage_5_code.dataset import CitationLoader
from local_code.stage_5_code.experiment import save_json, write_rows
from local_code.stage_5_code.metrics import classification_metrics
from local_code.stage_5_code.model import NodeClassifier
from local_code.stage_5_code.word_expansion import WordExpandedGCN, refine_probabilities, word_graph


GROUPS = {"original": range(170, 180), "fresh": range(210, 220)}
MODELS = ("baseline", "expanded", "baseline_refined", "expanded_refined")


def fit_models(graph, neighbors, transition, train, labels):
    predictions, histories = {}, {}
    for name in ("baseline", "expanded"):
        torch.manual_seed(170)
        if name == "baseline":
            model = NodeClassifier(graph.x.shape[1], 32, 6, dropout=0.5)
        else:
            model = WordExpandedGCN(graph.x.shape[1], neighbors)
        history, direct, _ = model.run(graph.x, graph.adj, train, labels, 150)
        with torch.no_grad():
            logits, _ = model(graph.x, graph.adj)
            probs = torch.softmax(logits, dim=1).numpy()
        refined = refine_probabilities(probs, transition, train.numpy(), labels.numpy())
        predictions[name], predictions[name + "_refined"] = direct, refined.argmax(axis=1)
        histories[name] = history
    return predictions, histories


def validate(data, neighbors, transition, output, group):
    filename = f"validation_{group}.csv"
    if (output / filename).exists():
        raise FileExistsError(output / filename)
    records = []
    for seed in GROUPS[group]:
        graph = CitationLoader(data, "citeseer", seed).load()
        rows, labels = graph.train, graph.y[graph.train]
        folds = StratifiedKFold(n_splits=4, shuffle=True, random_state=1700 + seed)
        for fold, (train, val) in enumerate(folds.split(rows.numpy(), labels.numpy()), 1):
            predicted, _ = fit_models(graph, neighbors, transition, rows[train], labels[train])
            for name in MODELS:
                correct = np.count_nonzero(predicted[name][rows[val].numpy()] == labels[val].numpy())
                records.append((seed, fold, name, len(train), len(val), correct))
        print(f"Validated {group} split {seed}", flush=True)
    with TemporaryDirectory(dir=output) as temp:
        dest = Path(temp) / filename
        write_rows(dest, ["split_seed", "fold", "model", "n_train", "n_val", "correct"], records)
        dest.rename(output / filename)


def select_models(output, group):
    scores = defaultdict(Counter)
    seen = set()
    with (output / f"validation_{group}.csv").open(encoding="utf-8", newline="") as stream:
        for row in DictReader(stream):
            key = seed, fold, name = int(row["split_seed"]), int(row["fold"]), row["model"]
            correct = int(row["correct"])
            if key in seen or (row["n_train"], row["n_val"]) != ("90", "30") or not 0 <= correct <= 30:
                raise ValueError("Invalid validation record")
            seen.add(key)
            scores[seed][name] += correct
    expected = {(s, f, n) for s in GROUPS[group] for f in range(1, 5) for n in MODELS}
    if seen != expected:
        raise ValueError("Incomplete validation records")
    return {s: max(MODELS, key=lambda name: scores[s][name]) for s in GROUPS[group]}


def evaluate(data, neighbors, transition, output):
    choices = {g: select_models(output, g) for g in GROUPS}
    dest = output / "evaluation"
    if dest.exists():
        raise FileExistsError(dest)
    runs, predictions, curves, summaries = [], [], [], []
    for group, seeds in GROUPS.items():
        accuracies = defaultdict(list)
        for seed in seeds:
            graph = CitationLoader(data, "citeseer", seed).load()
            by_model, histories = fit_models(graph, neighbors, transition, graph.train, graph.y[graph.train])
            test = graph.test.numpy()
            true = graph.y[graph.test].numpy()
            selected = choices[group][seed]
            by_model["selected"] = by_model[selected]
            for name, predicted in by_model.items():
                metrics = classification_metrics(true, predicted[test], 6)
                scores = [100 * metrics[key] for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1")]
                runs.append((group, seed, 170, name, selected if name == "selected" else name,
                             len(test), metrics["correct"], *scores))
                accuracies[name].append(scores[0])
            for name, history in histories.items():
                curves.extend((group, seed, name, epoch, loss) for epoch, loss in enumerate(history, 1))
            for idx in test:
                predictions.append((group, seed, 170, graph.node_ids[idx], graph.y[idx].item(),
                                    *[by_model[name][idx] for name in (*MODELS, "selected")]))
            print(f"Scored {group} split {seed}", flush=True)
        for name, scores in accuracies.items():
            differences = [s - b for s, b in zip(scores, accuracies["baseline"], strict=True)]
            summaries.append((group, name, len(scores), mean(scores), stdev(scores) / sqrt(len(scores)),
                              mean(differences), stdev(differences) / sqrt(len(differences))))
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp) / "evaluation"
        stage.mkdir()
        write_rows(stage / "summary.csv", ["group", "model", "n_splits", "mean_accuracy_pct", "accuracy_se_pp",
                   "paired_gain_pp", "paired_gain_se_pp"], summaries)
        write_rows(stage / "per_split.csv", ["group", "split_seed", "model_seed", "model", "actual_model",
                   "n_test", "correct", "accuracy_pct", "macro_precision_pct", "macro_recall_pct", "macro_f1_pct"], runs)
        write_rows(stage / "predictions.csv", ["group", "split_seed", "model_seed", "node_id", "true_class",
                   *MODELS, "selected"], predictions)
        write_rows(stage / "training_curve.csv", ["group", "split_seed", "model", "epoch", "train_cross_entropy"], curves)
        save_json(stage / "settings.json", {
            "dataset": "citeseer", "source_sha256": graph.description["sha256"],
            "groups": {g: list(s) for g, s in GROUPS.items()}, "model_seed": 170,
            "hidden": 32, "epochs": 150, "dropout_hidden": 0.5, "optimizer": "Adam", "learning_rate": 0.01,
            "weight_decay_input_weight_only": 0.0005, "train_per_class": 20, "test_per_class": 200,
            "inner_folds": 4, "inner_fold_seed": "1700 + split_seed", "extra_validation_labels": 0,
            "candidate_tie_order": list(MODELS), "model_selection": "most correct across four training-only folds",
            "text_similarity": "cosine of L2-normalized TF-IDF plus its normalized citation-neighborhood mean",
            "text_neighbors": 10, "text_weight": "row-normalized positive cosine cubed; excludes self",
            "expanded_input": "0.35 * X + 0.65 * T X", "gcn_layers": "original symmetric citation operator",
            "refinement": "12 iterations, 0.25 GCN probability restart, equal citation and text transition weight",
            "clamping": "one-hot labels of current fitting rows only", "threads": 4, "torch": str(torch.__version__),
        })
        stage.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("stage_5_data"))
    parser.add_argument("--output", type=Path, default=Path("results_new/citeseer_word_expansion"))
    parser.add_argument("--step", choices=("all", "select-original", "select-fresh", "evaluate"), default="all")
    args = parser.parse_args()
    if args.step == "all" and args.output.exists():
        parser.error("Choose a new output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    graph = CitationLoader(args.data, "citeseer", 170).load()
    neighbors, transition = word_graph(graph.x, graph.adj)
    for group in GROUPS:
        if args.step in ("all", f"select-{group}"):
            validate(args.data, neighbors, transition, args.output, group)
    if args.step in ("all", "evaluate"):
        evaluate(args.data, neighbors, transition, args.output)


if __name__ == "__main__":
    main()
