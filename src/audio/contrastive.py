"""WHAT: Optional supervised contrastive projection for harder unknown separation.
WHY: Compare the projected embedding against original features in validation.
"""
from __future__ import annotations
import numpy as np
import torch


class SupConHead:
    """Small PyTorch linear projection trained with a supervised contrastive loss."""

    def __init__(self, dim: int = 64, seed: int = 42, epochs: int = 30):
        self.dim = dim
        self.epochs = epochs
        torch.manual_seed(seed)
        self.linear = None

    def fit(self, emb: np.ndarray, labels: np.ndarray) -> "SupConHead":
        x = torch.tensor(np.asarray(emb, dtype=np.float32))
        y = torch.tensor(np.asarray(labels, dtype=np.int64))
        if len(np.unique(y.numpy())) < 2:
            self.linear = torch.nn.Linear(x.shape[1], self.dim)
            return self
        self.linear = torch.nn.Linear(x.shape[1], self.dim)
        optimizer = torch.optim.Adam(self.linear.parameters(), lr=0.01)
        for _ in range(self.epochs):
            z = torch.nn.functional.normalize(self.linear(x), dim=1)
            sim = z @ z.t() / 0.2
            mask = y[:, None] == y[None, :]
            eye = torch.eye(len(y), dtype=torch.bool)
            mask = mask & ~eye
            logits = sim.masked_fill(eye, -9e15)
            logsum = torch.logsumexp(logits, dim=1)
            pos = (logits * mask).masked_fill(~mask, -9e15).logsumexp(dim=1)
            loss = -(pos - logsum).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return self

    def transform(self, emb: np.ndarray) -> np.ndarray:
        if self.linear is None:
            return np.asarray(emb, dtype=np.float32)
        with torch.no_grad():
            z = self.linear(torch.tensor(np.asarray(emb, dtype=np.float32)))
            z = torch.nn.functional.normalize(z, dim=1)
        return z.numpy().astype(np.float32)


if __name__ == "__main__":
    x = np.eye(4, dtype=np.float32)
    y = np.array([0, 0, 1, 1])
    print(SupConHead(epochs=2).fit(x, y).transform(x).shape)
