"""Load the instructor's node/link files and apply the splits specified in ReadMe.pdf."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from local_code.base_class.dataset import dataset


TEST_PER_CLASS = {"cora": 150, "citeseer": 200, "pubmed": 200}


@dataclass
class CitationGraph:
    name: str
    x: torch.Tensor
    adj: torch.Tensor
    y: torch.Tensor
    train: torch.Tensor
    test: torch.Tensor
    node_ids: np.ndarray
    classes: list
    description: dict


def to_torch_csr(matrix):
    matrix = matrix.astype(np.float32).tocsr()
    matrix.sort_indices()
    return torch.sparse_csr_tensor(torch.from_numpy(matrix.indptr), torch.from_numpy(matrix.indices),
                                   torch.from_numpy(matrix.data), size=matrix.shape)


class CitationLoader(dataset):
    def __init__(self, folder, name, split_seed):
        super().__init__(name, "Citation graph with a class-balanced node split")
        self.dataset_source_folder_path = Path(folder) / name
        self.split_seed = split_seed

    def load(self):
        if self.data is not None:
            return self.data
        folder = self.dataset_source_folder_path
        node_file, link_file = folder / "node", folder / "link"
        with node_file.open(encoding="utf-8") as stream:
            width = len(stream.readline().split()) - 2
        raw_ids, raw_labels = np.loadtxt(node_file, usecols=(0, width + 1), dtype=str, unpack=True)
        node_ids = raw_ids.astype(np.int64)
        classes, labels = np.unique(raw_labels, return_inverse=True)
        n = len(node_ids)
        lookup = {node: row for row, node in enumerate(node_ids)}
        if len(lookup) != n:
            raise ValueError("Node IDs must be unique")
        features = sp.csr_matrix(np.loadtxt(node_file, usecols=range(1, width + 1), dtype=np.float32))
        totals = np.asarray(features.sum(axis=1)).ravel()
        scales = np.divide(1, totals, out=np.zeros_like(totals), where=totals != 0)
        features = sp.diags(scales) @ features

        edges = np.loadtxt(link_file, dtype=np.int64, ndmin=2)
        mapped = np.fromiter((lookup[node] for node in edges.ravel()), dtype=np.int64).reshape(-1, 2)
        links = sp.csr_matrix((np.ones(len(mapped), dtype=np.float32), mapped.T), shape=(n, n))
        links = links.maximum(links.T).tocsr()
        links.setdiag(0)
        links.eliminate_zeros()
        links.data.fill(1)
        unique_edges = links.nnz // 2
        links.setdiag(1)
        degrees = np.asarray(links.sum(axis=1)).ravel()
        inv_sqrt = sp.diags(degrees ** -0.5)
        adjacency = inv_sqrt @ links @ inv_sqrt

        rng = np.random.default_rng(self.split_seed)
        test_quota = TEST_PER_CLASS[self.dataset_name]
        train, test = [], []
        for k, label in enumerate(classes):
            order = rng.permutation(np.flatnonzero(labels == k))
            if len(order) < 20 + test_quota:
                raise ValueError(f"Insufficient nodes for the required split in class {label}")
            train.extend(order[:20])
            test.extend(order[20:20 + test_quota])
        train, test = np.sort(train), np.sort(test)
        description = {
            "name": self.dataset_name, "nodes": n, "features": width, "classes": classes.tolist(),
            "class_counts": np.bincount(labels).tolist(), "directed_link_rows": len(edges),
            "raw_self_links": int((mapped[:, 0] == mapped[:, 1]).sum()),
            "undirected_edges_excluding_self": unique_edges, "zero_feature_rows": int((totals == 0).sum()),
            "train": len(train), "test": len(test), "other": n - len(train) - len(test),
            "train_per_class": 20, "test_per_class": test_quota, "split_seed": self.split_seed,
            "sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in (node_file, link_file)},
        }
        self.data = CitationGraph(self.dataset_name, to_torch_csr(features), to_torch_csr(adjacency),
                                  torch.tensor(labels, dtype=torch.long), torch.from_numpy(train),
                                  torch.from_numpy(test), node_ids, classes.tolist(), description)
        return self.data
