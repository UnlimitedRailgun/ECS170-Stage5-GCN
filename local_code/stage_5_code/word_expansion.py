"""Expand the full Citeseer word vectors using unlabeled paper similarity."""

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize

from .citeseer_features import scipy_csr
from .dataset import to_torch_csr
from .model import NodeClassifier


def word_graph(features, adjacency):
    words = TfidfTransformer().fit_transform(scipy_csr(features))
    citations = normalize(scipy_csr(adjacency), norm="l1")
    context = normalize(words + normalize(citations @ words))
    similarity = (context @ context.T).toarray()
    np.fill_diagonal(similarity, -np.inf)
    neighbors = 10
    indices = np.argsort(-similarity, axis=1, kind="stable")[:, :neighbors]
    weights = np.maximum(np.take_along_axis(similarity, indices, axis=1), 0) ** 3
    rows = np.repeat(np.arange(len(indices)), neighbors)
    text = sp.csr_matrix((weights.ravel(), (rows, indices.ravel())), shape=similarity.shape)
    text = normalize(text, norm="l1")
    return to_torch_csr(text), ((citations + text) * 0.5).tocsr()


class WordExpandedGCN(NodeClassifier):
    """Apply the existing GCN to X' = 0.35 X + 0.65 T X without materializing X'."""

    def __init__(self, n_features, neighbors):
        super().__init__(n_features, 32, 6, dropout=0.5)
        self.register_buffer("neighbors", neighbors, persistent=False)

    def project_features(self, features):
        local = super().project_features(features)
        return 0.35 * local + 0.65 * torch.sparse.mm(self.neighbors, local)


def refine_probabilities(probabilities, transition, train_rows, train_labels):
    """Diffuse predictions with restart and fix only the known training labels."""
    rows = np.asarray(train_rows)
    clamped = np.eye(probabilities.shape[1], dtype=probabilities.dtype)[np.asarray(train_labels)]
    current = probabilities.copy()
    current[rows] = clamped
    for _ in range(12):
        current = 0.25 * probabilities + 0.75 * (transition @ current)
        current[rows] = clamped
    return current
