import csv
import json

import numpy as np
import torch

from local_code.base_class.result import result
from local_code.base_class.setting import setting


VARIANTS = {"gcn16": (16, True), "gcn32": (32, True), "mlp16": (16, False)}
SCORES = ("accuracy", "macro_precision", "macro_recall", "macro_f1")


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_rows(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def summarize_models(rows, output):
    groups = {}
    for row in rows:
        key = row["dataset"], row["variant"]
        groups.setdefault(key, []).append(row)
    header = ["dataset", "variant", "seeds"]
    for score in SCORES:
        header.extend((score + "_mean_pct", score + "_sd_pp"))
    summary = []
    for (dataset_name, variant), group in groups.items():
        line = [dataset_name, variant, len(group)]
        for score in SCORES:
            values = np.array([float(run[score]) for run in group]) * 100
            line.extend((values.mean(), values.std(ddof=1) if len(values) > 1 else ""))
        summary.append(line)
    write_rows(output, header, summary)


class RunResult(result):
    def __init__(self, folder):
        super().__init__("Node classification run", "CSV, JSON and optional reference checkpoint")
        self.folder = folder

    def save(self):
        graph, model, history, test_pred, embedding, metrics, keep_embeddings = self.data
        self.folder.mkdir(parents=True, exist_ok=False)
        write_rows(self.folder / "history.csv", ["epoch", "training_cross_entropy"], enumerate(history, 1))
        rows = graph.test.numpy()
        write_rows(self.folder / "predictions.csv", ["node_id", "true_class", "predicted_class"],
                   zip(graph.node_ids[rows], graph.y[graph.test].numpy(), test_pred))
        if keep_embeddings:
            np.savez_compressed(self.folder / "embeddings.npz", node_ids=graph.node_ids, embeddings=embedding)
            torch.save(model.state_dict(), self.folder / "weights.pt")
        save_json(self.folder / "metrics.json", metrics)

    def load(self):
        return json.loads((self.folder / "metrics.json").read_text(encoding="utf-8"))


class NodeSetting(setting):
    def __init__(self, variant, seed, epochs, keep_embeddings):
        super().__init__("Class-balanced node split", "One full graph per dataset")
        self.variant = variant
        self.seed = seed
        self.epochs = epochs
        self.keep_embeddings = keep_embeddings

    def load_run_save_evaluate(self):
        graph = self.dataset.load()
        history, predictions, embedding = self.method.run(
            graph.x, graph.adj, graph.train, graph.y[graph.train], self.epochs)
        test_pred = predictions[graph.test.numpy()]
        self.evaluate.data = (graph.y[graph.test].numpy(), test_pred, len(graph.classes))
        metrics = self.evaluate.evaluate()
        metrics.update(dataset=graph.name, variant=self.variant, seed=self.seed, epochs=self.epochs,
                       hidden=embedding.shape[1], parameters=sum(p.numel() for p in self.method.parameters()),
                       initial_train_loss=history[0], final_train_loss=history[-1])
        self.result.data = (graph, self.method, history, test_pred, embedding, metrics, self.keep_embeddings)
        self.result.save()
        return metrics
