"""The frozen-backbone predictor f: a small MLP on patch embeddings.

Design constraints that keep the C1 comparison honest:

* identical architecture, optimiser, epochs and seed for every arm -- only the
  *training supports* differ (that is what the arms study);
* trained on SOURCE categories only, then frozen for target evaluation;
* one logit per patch, so the output is a dense anomaly map like every baseline
  it will be compared against.

It is deliberately small (2 hidden layers, 256 units). A bigger f would let
capacity, not the supports, explain any gain -- exactly the confound the audit
demands we exclude.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

__all__ = ["PatchMLP", "train_predictor", "predict"]


class PatchMLP(nn.Module):
    def __init__(self, dim: int, hidden: int = 256, depth: int = 2):
        super().__init__()
        layers: list[nn.Module] = []
        prev = dim
        for _ in range(depth):
            layers += [nn.Linear(prev, hidden), nn.LayerNorm(hidden), nn.GELU()]
            prev = hidden
        layers += [nn.Linear(prev, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_predictor(x: np.ndarray, y: np.ndarray, dim: int, epochs: int = 12,
                    lr: float = 1e-3, batch: int = 4096, seed: int = 0,
                    val: tuple[np.ndarray, np.ndarray] | None = None,
                    verbose: bool = False):
    """Train f on (supports or anchors) and return the frozen module."""
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PatchMLP(dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()

    xt = torch.from_numpy(x.astype(np.float32))
    yt = torch.from_numpy(y.astype(np.float32))
    n = xt.shape[0]
    g = torch.Generator().manual_seed(seed)

    best_state, best_val = None, float("inf")
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=g)
        tot = 0.0
        for start in range(0, n, batch):
            idx = perm[start : start + batch]
            xb, yb = xt[idx].to(device), yt[idx].to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        msg = f"ep {ep + 1:02d} train {tot / n:.4f}"
        if val is not None:
            xv, yv = val
            model.eval()
            with torch.no_grad():
                pv = model(torch.from_numpy(xv.astype(np.float32)).to(device))
                vl = float(nn.functional.binary_cross_entropy_with_logits(
                    pv, torch.from_numpy(yv.astype(np.float32)).to(device)))
            msg += f" val {vl:.4f}"
            if vl < best_val:
                best_val = vl
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if verbose:
            print(msg)

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


@torch.no_grad()
def predict(model, x: np.ndarray, batch: int = 8192) -> np.ndarray:
    device = next(model.parameters()).device
    out = []
    for start in range(0, x.shape[0], batch):
        xb = torch.from_numpy(x[start : start + batch].astype(np.float32)).to(device)
        out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)
