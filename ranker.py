"""Optional PyTorch training for LANDER's frozen move ranker.

Concatenate the feature and reward arrays returned by lander.move_samples
across states, then call model = fit(features, rewards). Use the resulting
model.numpy_weights() as the weights argument to lander.solve.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class BottleneckMovePolicy(nn.Module):
    """Score each candidate independently using its 37 move features."""

    def __init__(self, dropout=0.05):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(37, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(128, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)

    def numpy_weights(self):
        """Export a snapshot in the parameter order expected by lander.rank."""
        return tuple(p.detach().cpu().numpy().copy() for p in self.parameters())


def ranking_loss(scores, labels, targets, pair=None):
    """Weighted classification, scaled improvement regression and margin ranking."""
    classification = F.binary_cross_entropy_with_logits(
        scores, labels, pos_weight=scores.new_tensor(2.0)
    )
    regression = F.smooth_l1_loss(scores.relu(), targets)
    ranking = scores.new_zeros(())
    if pair is not None:
        good, bad = pair
        ranking = F.margin_ranking_loss(good, bad, torch.ones_like(good), margin=0.25)
    return classification + 0.20 * regression + 0.25 * ranking


def fit(features, rewards, *, epochs=80, batch_size=4096, seed=42, device="cpu"):
    """Fit on offline PAVA labels. Pair sampling uses the entire training set."""
    features = np.asarray(features, dtype=np.float32)
    rewards = np.asarray(rewards, dtype=np.float32)
    if rewards.ndim != 1 or not rewards.size or features.shape != (len(rewards), 37):
        raise ValueError("Expected nonempty features (N, 37) and rewards (N,)")
    if not np.isfinite(features).all() or not np.isfinite(rewards).all():
        raise ValueError("Training inputs must be finite")
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")

    positive = rewards > 1e-9
    good, bad = np.flatnonzero(positive), np.flatnonzero(~positive)
    scale = max(1., float(np.percentile(rewards[good], 95))) if good.size else 1.
    pair_count = min(1024, good.size, bad.size)
    x = torch.as_tensor(features, device=device)
    labels = torch.as_tensor(positive, dtype=torch.float32, device=device)
    targets = torch.as_tensor(np.maximum(rewards, 0) / scale, device=device)

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = BottleneckMovePolicy().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4)
    for _ in range(epochs):
        order = rng.permutation(len(rewards))
        for start in range(0, len(order), batch_size):
            idx = torch.as_tensor(order[start:start + batch_size], device=device)
            scores = model(x[idx])
            pair = None
            if pair_count:
                a = torch.as_tensor(rng.choice(good, pair_count, replace=False), device=device)
                b = torch.as_tensor(rng.choice(bad, pair_count, replace=False), device=device)
                pair = model(x[a]), model(x[b])
            loss = ranking_loss(scores, labels[idx], targets[idx], pair)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    return model.eval()
