"""Measure GCN-16 accuracy across the ten class-balanced course splits."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys
from tempfile import TemporaryDirectory

from local_code.stage_5_code.dataset import TEST_PER_CLASS
from local_code.stage_5_code.experiment import save_json, write_rows


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("stage_5_data"))
    parser.add_argument("--output", type=Path, default=Path("results_new/split_study"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1 or args.output.exists():
        parser.error("Use a positive thread count and a new output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    seeds = list(range(170, 180))
    model_seed = 170
    per_split, predictions = [], []
    with TemporaryDirectory(dir=args.output.parent) as work:
        published = Path(work) / "summary"
        published.mkdir()
        for split_seed in seeds:
            with TemporaryDirectory(dir=work) as tmp:
                run = Path(tmp) / "run"
                subprocess.run([sys.executable, "-m", "script.stage_5_script.run_experiments",
                                "--data", str(args.data), "--output", str(run), "--variants", "gcn16",
                                "--seeds", str(model_seed), "--split-seed", str(split_seed),
                                "--epochs", "150", "--threads", str(args.threads)], check=True)
                if split_seed == seeds[0]:
                    settings = json.loads((run / "settings.json").read_text(encoding="utf-8"))
                    del settings["split_seed"]
                    settings.update(split_seeds=seeds, train_per_class=20, test_per_class=TEST_PER_CLASS,
                                    standard_error="sample SD of split accuracies / sqrt(number of splits)")
                    save_json(published / "settings.json", settings)
                for row in read_csv(run / "run_summary.csv"):
                    dataset = row["dataset"]
                    records = read_csv(run / dataset / "gcn16" / str(model_seed) / "predictions.csv")
                    correct = sum(p["true_class"] == p["predicted_class"] for p in records)
                    total = len(records)
                    if (correct, total) != (int(row["correct"]), int(row["n_test"])):
                        raise ValueError(f"Prediction count mismatch for {dataset}, split {split_seed}")
                    per_split.append((dataset, split_seed, model_seed, correct, total, 100 * correct / total))
                    predictions.extend((dataset, split_seed, model_seed, p["node_id"], p["true_class"],
                                        p["predicted_class"]) for p in records)
            print(f"Verified split {split_seed}", flush=True)
        summary = []
        for dataset in TEST_PER_CLASS:
            values = [row[-1] for row in per_split if row[0] == dataset]
            if len(values) != len(seeds):
                raise ValueError(f"Incomplete split results for {dataset}")
            sd = stdev(values)
            summary.append((dataset, len(values), mean(values), sd, sd / math.sqrt(len(values))))
        write_rows(published / "per_split.csv", ["dataset", "split_seed", "model_seed", "correct",
                                                 "n_test", "accuracy_pct"], per_split)
        write_rows(published / "predictions.csv", ["dataset", "split_seed", "model_seed", "node_id",
                                                   "true_class", "predicted_class"], predictions)
        write_rows(published / "summary.csv", ["dataset", "n_splits", "mean_accuracy_pct",
                                               "sample_sd_pp", "standard_error_pp"], summary)
        published.rename(args.output)


if __name__ == "__main__":
    main()
