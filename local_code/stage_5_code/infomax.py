"""A one-layer graph encoder trained to distinguish real and shuffled node features."""

import torch
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.preprocessing import normalize
from torch import nn
from torch.nn import functional as F

from .citeseer_features import scipy_csr
from .model import NodeClassifier


class InfomaxEncoder(nn.Module):
    def __init__(self, n_features, width):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_features, width))
        self.bias = nn.Parameter(torch.zeros(width))
        self.activation = nn.PReLU()
        self.discriminator = nn.Parameter(torch.empty(width, width))
        nn.init.xavier_uniform_(self.weight)
        nn.init.xavier_uniform_(self.discriminator)

    def encode(self, projected, adjacency):
        return self.activation(torch.sparse.mm(adjacency, projected) + self.bias)


def pretrain(features, adjacency):
    """The objective sees only the course features and the normalized citation graph."""
    torch.manual_seed(170)
    model = InfomaxEncoder(features.shape[1], 512)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    history = []
    best_loss, best_epoch = float("inf"), 0
    best_vectors, best_local = None, None
    for epoch in range(1, 1001):
        optimizer.zero_grad(set_to_none=True)
        projected = torch.sparse.mm(features, model.weight)
        clean = model.encode(projected, adjacency)
        permutation = torch.randperm(features.shape[0])
        corrupted = model.encode(projected[permutation], adjacency)
        summary = torch.sigmoid(clean.mean(dim=0))
        discriminator = model.discriminator @ summary
        positive = clean @ discriminator
        negative = corrupted @ discriminator
        loss = 0.5 * (F.softplus(-positive).mean() + F.softplus(negative).mean())
        loss_value = loss.item()
        history.append(loss_value)
        if loss_value < best_loss:
            best_loss, best_epoch = loss_value, epoch
            best_vectors = clean.detach().clone()
            with torch.no_grad():
                best_local = model.activation(projected + model.bias).clone()
        if epoch >= 100 and epoch - best_epoch >= 30:
            break
        loss.backward()
        optimizer.step()
    return best_vectors, best_local, best_epoch, history


def centered_unit(vectors):
    centered = vectors - vectors.mean(dim=0)
    scaled = centered / centered.square().mean(dim=0).sqrt().clamp_min(1e-6)
    return F.normalize(scaled, dim=1)


def readout_features(features, adjacency, encoded, local):
    raw = scipy_csr(features)
    edges = scipy_csr(adjacency)
    words = normalize(edges @ (edges @ raw)).tocsr()
    hidden = centered_unit(encoded)
    second_hop = F.normalize(torch.sparse.mm(adjacency, hidden), dim=1)
    embeddings = F.normalize(torch.cat((hidden, second_hop), dim=1), dim=1).numpy()
    scale = float(np.median(np.sqrt(np.asarray(raw.multiply(raw).sum(axis=1)).ravel())))
    extra = scale * F.normalize(torch.cat((centered_unit(local), hidden), dim=1), dim=1)
    return words, embeddings, extra


class PretrainedInputGCN(NodeClassifier):
    """The stock GCN-32 with adjoining sparse word and dense pretrained feature blocks."""

    def __init__(self, n_words, extra):
        super().__init__(n_words + extra.shape[1], 32, 6, dropout=0.5)
        self.n_words = n_words
        self.register_buffer("extra", extra, persistent=False)

    def project_features(self, features):
        word_projection = torch.sparse.mm(features, self.input_weight[:self.n_words])
        return word_projection + self.extra @ self.input_weight[self.n_words:]


def select_kernel(words, embeddings, train, labels):
    """Choose a graph-embedding readout by exact leave-one-out validation on training nodes."""
    word_dot = (words @ words[train].T).toarray().astype(np.float64)
    embed_dot = (embeddings @ embeddings[train].T).astype(np.float64)
    word_sq = np.asarray(words.multiply(words).sum(axis=1)).ravel().astype(np.float64)
    embed_sq = np.einsum("ij,ij->i", embeddings, embeddings).astype(np.float64)
    targets = np.eye(6)[labels] - 1 / 6
    identity = np.eye(len(train))
    records = []
    best = None
    for fraction in (0.5, 0.25, 0.75, 0.0, 1.0):
        dot = (1 - fraction) * word_dot + fraction * embed_dot
        norms = (1 - fraction) * word_sq + fraction * embed_sq
        sq_dist = np.maximum(norms[:, None] + norms[train][None, :] - 2 * dot, 0)
        for kernel, features in (("linear", dot), ("rbf", np.exp(-sq_dist))):
            gram = features[train]
            gram = (gram + gram.T) * 0.5
            for penalty in (1.0, 0.1, 10.0):
                factor = cho_factor(gram + penalty * identity, lower=True, check_finite=False)
                inverse = cho_solve(factor, identity, check_finite=False)
                coefficients = inverse @ targets
                held_out = targets - coefficients / np.diag(inverse)[:, None]
                correct = int(np.count_nonzero(held_out.argmax(axis=1) == labels))
                mse = float(np.square(held_out - targets).mean())
                records.append((fraction, kernel, penalty, correct, mse))
                key = (-correct, mse)
                if best is None or key < best[0]:
                    best = (key, (fraction, kernel, penalty), features @ coefficients)
    return best[1], best[2], records
