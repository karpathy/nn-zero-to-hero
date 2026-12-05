"""Training loop and evaluation."""

from collections.abc import Callable

import torch
import torch.nn.functional as F


def default_lr(i: int) -> float:
    return 0.1 if i < 100_000 else 0.01


def train(model, X: torch.Tensor, Y: torch.Tensor, steps: int, batch_size: int,
          g: torch.Generator, lr_fn: Callable[[int], float] = default_lr,
          log_every: int = 10_000) -> list[float]:
    """Minibatch SGD. Returns log10(loss) for every step."""
    params = model.parameters()
    losses = []
    for i in range(steps):
        ix = torch.randint(0, X.shape[0], (batch_size,), generator=g)
        loss = F.cross_entropy(model(X[ix], training=True), Y[ix])

        for p in params:
            p.grad = None
        loss.backward()

        lr = lr_fn(i)
        for p in params:
            p.data += -lr * p.grad

        losses.append(loss.log10().item())
        if log_every and i % log_every == 0:
            print(f'{i:7d}/{steps}: {loss.item():.4f}')
    return losses


@torch.no_grad()
def split_loss(model, X: torch.Tensor, Y: torch.Tensor) -> float:
    """Mean cross-entropy over a whole split, using the running batch-norm stats."""
    return F.cross_entropy(model(X, training=False), Y).item()
