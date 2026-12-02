"""Evaluate a label-free pretrained GCN on the original and previously unused Citeseer splits."""

import argparse
from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from local_code.stage_5_code.dataset import CitationLoader
from local_code.stage_5_code.experiment import save_json, write_rows
from local_code.stage_5_code.infomax import PretrainedInputGCN, centered_unit, pretrain, readout_features, select_kernel
from local_code.stage_5_code.metrics import classification_metrics
from local_code.stage_5_code.model import NodeClassifier
from local_code.stage_5_code.word_expansion import refine_probabilities, word_graph


GROUPS = {"original": range(170, 180), "fresh": range(220, 230)}
MODELS = ("baseline", "pretrained_gcn32", "linear_probe", "validated_kernel", "ensemble", "ensemble_refined")


def centered_scores(scores):
    centered = scores - scores.mean(axis=1, keepdims=True)
    return centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-12)


def run_study(data, output, learned=None):
    torch.set_num_threads(4)
    shared = CitationLoader(data, "citeseer", 170).load()
    encoded, local, best_epoch, pretrain_loss = learned if learned is not None else pretrain(shared.x, shared.adj)
    words, embeddings, extra = readout_features(shared.x, shared.adj, encoded, local)
    probe_inputs = (centered_unit(encoded) * sqrt(encoded.shape[1])).numpy().astype(np.float64)
    _, transition = word_graph(shared.x, shared.adj)
    kernels, validation = {}, []
    with threadpool_limits(limits=2, user_api="blas"):
        for group, seeds in GROUPS.items():
            for seed in seeds:
                graph = CitationLoader(data, "citeseer", seed).load()
                choice, scores, trials = select_kernel(words, embeddings, graph.train.numpy(), graph.y[graph.train].numpy())
                kernels[seed] = scores
                validation.extend((group, seed, *row, row[:3] == choice) for row in trials)
    # All readout settings are now fixed. Test labels are accessed only for scoring.
    points, predictions, curves, summary = [], [], [], []
    for group, seeds in GROUPS.items():
        by_model = defaultdict(list)
        for seed in seeds:
            graph = CitationLoader(data, "citeseer", seed).load()
            rows, labels = graph.train, graph.y[graph.train]
            scores = {"validated_kernel": kernels[seed]}
            for name in ("baseline", "pretrained_gcn32"):
                torch.manual_seed(170)
                model = (NodeClassifier(graph.x.shape[1], 32, 6, 0.5) if name == "baseline"
                         else PretrainedInputGCN(graph.x.shape[1], extra))
                history, _, _ = model.run(graph.x, graph.adj, rows, labels, 150)
                with torch.no_grad():
                    logits, _ = model(graph.x, graph.adj)
                    scores[name] = logits.numpy()
                curves.extend((group, seed, name, epoch, loss) for epoch, loss in enumerate(history, 1))
            with threadpool_limits(limits=2, user_api="blas"):
                probe = LogisticRegression(C=1.0, max_iter=500, random_state=170)
                probe.fit(probe_inputs[rows.numpy()], labels.numpy())
                scores["linear_probe"] = probe.decision_function(probe_inputs)
            scores["ensemble"] = sum(centered_scores(scores[k]) for k in ("baseline", "pretrained_gcn32", "validated_kernel")) / 3
            prob = torch.softmax(torch.from_numpy(scores["ensemble"] * 6), dim=1).numpy()
            scores["ensemble_refined"] = refine_probabilities(prob, transition, rows.numpy(), labels.numpy())
            test = graph.test.numpy()
            truth = graph.y[graph.test].numpy()
            predicted = {name: scores[name][test].argmax(axis=1) for name in MODELS}
            for name, guessed in predicted.items():
                m = classification_metrics(truth, guessed, 6)
                metrics = [100 * m[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")]
                points.append((group, seed, 170, name, len(test), m["correct"], *metrics))
                by_model[name].append(metrics[0])
            predictions.extend((group, seed, 170, node, truth[i], *[predicted[name][i] for name in MODELS])
                               for i, node in enumerate(graph.node_ids[test]))
            print(f"Scored {group} split {seed}", flush=True)
        for name in MODELS:
            values = by_model[name]
            gains = [v - b for v, b in zip(values, by_model["baseline"], strict=True)]
            summary.append((group, name, len(values), mean(values), stdev(values) / sqrt(len(values)),
                            mean(gains), stdev(gains) / sqrt(len(gains))))
    write_rows(output / "summary.csv", ["group", "model", "n_splits", "mean_accuracy_pct", "accuracy_se_pp",
               "paired_gain_pp", "paired_gain_se_pp"], summary)
    write_rows(output / "per_split.csv", ["group", "split_seed", "model_seed", "model", "n_test", "correct",
               "accuracy_pct", "macro_precision_pct", "macro_recall_pct", "macro_f1_pct"], points)
    write_rows(output / "predictions.csv", ["group", "split_seed", "model_seed", "node_id", "true_class", *MODELS], predictions)
    write_rows(output / "validation.csv", ["group", "split_seed", "embedding_fraction", "kernel", "ridge_penalty",
               "loo_correct_of_120", "loo_mse", "selected"], validation)
    write_rows(output / "pretraining_curve.csv", ["epoch", "unlabeled_loss"], enumerate(pretrain_loss, 1))
    write_rows(output / "training_curve.csv", ["group", "split_seed", "model", "epoch", "train_cross_entropy"], curves)
    save_json(output / "settings.json", {
        "dataset": "citeseer", "source_sha256": shared.description["sha256"], "groups": {g: list(s) for g, s in GROUPS.items()},
        "models": list(MODELS), "seed": 170, "threads": 4, "train_per_class": 20, "test_per_class": 200,
        "additional_labels": 0, "pretraining": "DGI-style clean/shuffled discrimination on all course words and citation edges",
        "encoder_width": 512, "encoder_activation": "PReLU", "encoder_lr": 0.001, "encoder_max_epochs": 1000,
        "encoder_min_epochs": 100, "encoder_patience": 30, "completed_epochs": len(pretrain_loss), "best_epoch": best_epoch,
        "gcn32": "150 epochs, Adam lr 0.01, first-layer weight decay 0.0005, dropout 0.5",
        "pretrained_gcn32_inputs": "original words plus centered, normalized local and graph encoder activations",
        "linear_probe": "L2 multinomial logistic regression, C=1, on centered standardized encoder activations",
        "kernel_features": "normalized two-hop words and normalized encoder/one-more-hop embeddings",
        "kernel_selection": "maximum leave-one-out accuracy on 120 fitting nodes; ties prefer lowest leave-one-out MSE",
        "ensemble": "equal weight for centered unit score vectors from baseline, pretrained_gcn32, and validated_kernel",
        "ensemble_refined": "softmax of 6 times ensemble score, then the same twelve training-label-clamped propagation updates",
        "reference": "https://arxiv.org/abs/1809.10341", "torch_version": str(torch.__version__),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("stage_5_data"))
    parser.add_argument("--output", type=Path, default=Path("results_new/citeseer_pretraining"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "results"
        stage.mkdir()
        run_study(args.data, stage)
        stage.rename(args.output)


if __name__ == "__main__":
    main()
