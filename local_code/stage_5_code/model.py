"""Full-batch node classifiers. The sparse propagation matrix stays fixed per graph."""

import torch
from torch import nn
from torch.nn import functional as F

from local_code.base_class.method import method


class NodeClassifier(method, nn.Module):
    def __init__(self, n_features, hidden, n_classes, dropout, use_edges=True):
        method.__init__(self, "GCN" if use_edges else "MLP", "Full-batch node classifier")
        nn.Module.__init__(self)
        self.input_weight = nn.Parameter(torch.empty(n_features, hidden))
        self.hidden_bias = nn.Parameter(torch.zeros(hidden))
        self.output_weight = nn.Parameter(torch.empty(hidden, n_classes))
        self.output_bias = nn.Parameter(torch.zeros(n_classes))
        self.dropout = nn.Dropout(dropout)
        self.use_edges = use_edges
        nn.init.xavier_uniform_(self.input_weight)
        nn.init.xavier_uniform_(self.output_weight)

    def project_features(self, features):
        return torch.sparse.mm(features, self.input_weight)

    def forward(self, features, adjacency):
        hidden = self.project_features(features)
        if self.use_edges:
            hidden = torch.sparse.mm(adjacency, hidden)
        embedding = F.relu(hidden + self.hidden_bias)
        logits = self.dropout(embedding) @ self.output_weight
        if self.use_edges:
            logits = torch.sparse.mm(adjacency, logits)
        return logits + self.output_bias, embedding

    def run(self, features, adjacency, train_rows, train_labels, epochs, after_epoch=None):
        optimizer = torch.optim.Adam([
            {"params": [self.input_weight], "weight_decay": 5e-4},
            {"params": [self.hidden_bias, self.output_weight, self.output_bias]},
        ], lr=0.01)
        self.train()
        history = []
        for epoch in range(1, epochs + 1):
            optimizer.zero_grad(set_to_none=True)
            logits, _ = self(features, adjacency)
            loss = F.cross_entropy(logits[train_rows], train_labels)
            loss.backward()
            optimizer.step()
            history.append(loss.item())
            if after_epoch is not None:
                after_epoch(epoch, self)
        self.eval()
        with torch.no_grad():
            logits, embeddings = self(features, adjacency)
        return history, logits.argmax(1).cpu().numpy(), embeddings.cpu().numpy()
