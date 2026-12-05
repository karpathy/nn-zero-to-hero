"""The network: embedding -> [linear -> batch norm -> tanh] x N -> logits."""

import torch


class NameModel:
    """Character-level MLP with batch norm.

    The vocabulary (stoi/itos) is stored on the model so it can never drift out of sync
    with the embedding table.
    """

    def __init__(self, stoi: dict[str, int], block_size: int, char_dims: int,
                 hidden_sizes: list[int], g: torch.Generator,
                 momentum: float = 0.001, eps: float = 1e-5):
        self.stoi = stoi
        self.itos = {i: s for s, i in stoi.items()}
        self.block_size = block_size
        self.momentum = momentum
        self.eps = eps
        vocab_size = len(stoi)

        self.C = torch.randn((vocab_size, char_dims), generator=g)
        self.layers: list[dict[str, torch.Tensor]] = []
        fan_in = block_size * char_dims
        for h in hidden_sizes:
            self.layers.append({
                # Kaiming init for tanh: gain 5/3, scaled by THIS layer's fan-in
                'W': torch.randn((fan_in, h), generator=g) * (5 / 3) / fan_in ** 0.5,
                'gain': torch.ones((1, h)),
                'bias': torch.zeros((1, h)),
                # running statistics for inference: buffers, not trained by gradients
                'mean': torch.zeros((1, h)),
                'var': torch.ones((1, h)),
            })
            fan_in = h
        # small output layer, so the initial loss is close to -ln(1/vocab_size)
        self.W_out = torch.randn((fan_in, vocab_size), generator=g) * 0.01
        self.b_out = torch.zeros(vocab_size)

        for p in self.parameters():
            p.requires_grad = True

    def parameters(self) -> list[torch.Tensor]:
        """Everything gradient descent should update (running stats are excluded)."""
        ps = [self.C]
        for layer in self.layers:
            ps += [layer['W'], layer['gain'], layer['bias']]
        return ps + [self.W_out, self.b_out]

    def num_parameters(self) -> int:
        return sum(p.nelement() for p in self.parameters())

    def _batch_norm(self, h: torch.Tensor, layer: dict, training: bool) -> torch.Tensor:
        if training:
            mean = h.mean(0, keepdim=True)
            var = h.var(0, keepdim=True, correction=0)
            with torch.no_grad():
                # in place, so the stored tensors are updated
                layer['mean'].mul_(1 - self.momentum).add_(self.momentum * mean)
                layer['var'].mul_(1 - self.momentum).add_(self.momentum * var)
        else:
            mean, var = layer['mean'], layer['var']
        return layer['gain'] * (h - mean) / torch.sqrt(var + self.eps) + layer['bias']

    def __call__(self, X: torch.Tensor, training: bool) -> torch.Tensor:
        """X: (batch, block_size) character indices -> logits (batch, vocab_size).

        training=True uses batch statistics and updates the running stats;
        training=False uses the running stats (required for single examples).
        """
        x = self.C[X].view(X.shape[0], -1)
        for layer in self.layers:
            x = torch.tanh(self._batch_norm(x @ layer['W'], layer, training))
        return x @ self.W_out + self.b_out
