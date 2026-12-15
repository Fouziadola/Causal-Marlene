import torch
import torch.nn as nn

class RNAEncoder(nn.Module):
    """
    Gene-level RNA expression encoder.
    Input: (batch_size, n_genes)
    Output: (batch_size, n_genes, hidden_dim)
    """
    def __init__(self, n_genes: int, hidden_dim: int = 64):
        super().__init__()
        self.n_genes = n_genes
        self.hidden_dim = hidden_dim
        self.projection = nn.Linear(1, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.refinement = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.activation = nn.GELU()

    def forward(self, x):
        if x.ndim != 2:
            raise ValueError("RNA input must have shape (batch_size, n_genes)")
        if x.shape[1] != self.n_genes:
            raise ValueError(f"Expected {self.n_genes} genes, got {x.shape[1]}")
        x = x.unsqueeze(-1)
        h = self.projection(x)
        h = self.norm(h)
        h = h + self.refinement(h)
        return self.activation(h)\n