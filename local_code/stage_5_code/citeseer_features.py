"""Unsupervised text representations for the Citeseer GCN."""

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from .dataset import to_torch_csr


REPRESENTATIONS = ("original", "tfidf", "lsa64", "lsa64_citations", "lsa64_text_citations")


def scipy_csr(matrix):
    return sp.csr_matrix((matrix.values().numpy(), matrix.col_indices().numpy(),
                          matrix.crow_indices().numpy()), shape=tuple(matrix.shape))


def text_neighbors(vectors, neighbors=10):
    similarities = vectors @ vectors.T
    np.fill_diagonal(similarities, -np.inf)
    indices = np.argsort(-similarities, axis=1, kind="stable")[:, :neighbors]
    weights = np.maximum(np.take_along_axis(similarities, indices, axis=1), 0)
    rows = np.repeat(np.arange(len(vectors)), neighbors)
    graph = sp.csr_matrix((weights.ravel(), (rows, indices.ravel())), shape=similarities.shape)
    return normalize(graph, norm="l1")


def contextual_features(vectors, transition):
    once = transition @ vectors
    twice = transition @ once
    blocks = np.hstack((vectors, normalize(once), normalize(twice)))
    return torch.from_numpy(np.ascontiguousarray(normalize(blocks), dtype=np.float32))


def representations(features, adjacency):
    """Fit features on the observed texts and citations. No labels enter this function."""
    with threadpool_limits(limits=2, user_api="blas"):
        terms = TfidfTransformer().fit_transform(scipy_csr(features)).tocsr()
        projection = TruncatedSVD(n_components=64, n_iter=7, random_state=170)
        vectors = normalize(projection.fit_transform(terms)).astype(np.float32)
        citations = normalize(scipy_csr(adjacency), norm="l1")
        combined = (citations + text_neighbors(vectors)) * 0.5
        return {
            "original": features,
            "tfidf": to_torch_csr(terms),
            "lsa64": torch.from_numpy(np.ascontiguousarray(vectors)),
            "lsa64_citations": contextual_features(vectors, citations),
            "lsa64_text_citations": contextual_features(vectors, combined),
        }
