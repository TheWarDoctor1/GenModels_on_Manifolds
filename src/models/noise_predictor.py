import torch
import torch.nn as nn


class NoisePredictor(nn.Module):
    """
    Predicts Gaussian noise from an interpolated sample and time.

    Input:
        x: (batch_size, D)
        t: (batch_size,)

    Output:
        predicted noise: (batch_size, D)
    """

    def __init__(
        self,
        d_in,
        hidden_dim=256,
        depth=4,
    ):
        super().__init__()

        self.x_proj = nn.Linear(d_in, hidden_dim)
        self.t_proj = nn.Linear(1, hidden_dim)

        layers = []

        for _ in range(depth):
            layers.extend([
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
            ])

        layers.append(nn.Linear(hidden_dim, d_in))

        self.network = nn.Sequential(*layers)

    def forward(self, x, t):
        if t.ndim == 1:
            t = t.unsqueeze(1)

        h = self.x_proj(x) + self.t_proj(t)

        return self.network(h)