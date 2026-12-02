"""Train the Stage 5 models on the three course datasets."""

import argparse
import platform
import random
from pathlib import Path

import numpy as np
import scipy
import torch

from local_code.stage_5_code.dataset import CitationLoader, TEST_PER_CLASS
from local_code.stage_5_code.experiment import NodeSetting, RunResult, VARIANTS, save_json, summarize_models, write_rows
from local_code.stage_5_code.metrics import ClassificationScores
from local_code.stage_5_code.model import NodeClassifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("stage_5_data"), help="Folder containing cora, citeseer and pubmed")
    parser.add_argument("--output", type=Path, default=Path("results_new"))
    parser.add_argument("--datasets", choices=TEST_PER_CLASS, nargs="+", default=list(TEST_PER_CLASS))
    parser.add_argument("--variants", choices=VARIANTS, nargs="+", default=list(VARIANTS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[170, 171, 172])
    parser.add_argument("--split-seed", type=int, default=170)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.epochs, args.threads) < 1:
        parser.error("epochs and threads must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose a new or empty output folder to keep each experiment's settings together")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    rows = []
    save_json(args.output / "settings.json", {
        "python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__,
        "scipy": scipy.__version__, "device": "cpu", "threads": args.threads, "epochs": args.epochs,
        "split_seed": args.split_seed, "model_seeds": args.seeds, "variants": args.variants,
        "datasets": args.datasets, "lr": 0.01, "weight_decay_input_weight_only": 0.0005,
        "dropout_hidden": 0.5, "optimizer": "Adam", "checkpoint": "final epoch"})
    for name in args.datasets:
        loader = CitationLoader(args.data, name, args.split_seed)
        graph = loader.load()
        folder = args.output / name
        folder.mkdir()
        save_json(folder / "dataset.json", graph.description)
        groups = np.full(len(graph.node_ids), "context", dtype="U7")
        groups[graph.train.numpy()] = "train"
        groups[graph.test.numpy()] = "test"
        write_rows(folder / "split.csv", ["node_id", "class_index", "partition"],
                   zip(graph.node_ids, graph.y.numpy(), groups))
        for variant in args.variants:
            hidden, use_edges = VARIANTS[variant]
            for seed in args.seeds:
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                model = NodeClassifier(graph.x.shape[1], hidden, len(graph.classes), 0.5, use_edges)
                setting = NodeSetting(variant, seed, args.epochs, variant == "gcn16" and seed == args.seeds[0])
                setting.prepare(loader, model, RunResult(folder / variant / str(seed)),
                                ClassificationScores("Macro metrics", "All topic classes"))
                metrics = setting.load_run_save_evaluate()
                row = {key: metrics[key] for key in ("dataset", "variant", "seed", "parameters", "n_test",
                       "correct", "accuracy", "macro_precision", "macro_recall", "macro_f1")}
                rows.append(row)
                print(f"{name:8} {variant:5} seed={seed} test={metrics['correct']}/{metrics['n_test']}", flush=True)
    write_rows(args.output / "run_summary.csv", rows[0].keys(), [r.values() for r in rows])
    summarize_models(rows, args.output / "model_summary.csv")


if __name__ == "__main__":
    main()
