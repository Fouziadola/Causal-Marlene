import torch
import torch.nn as nn

class GeneWisePooling(nn.Module):
    """
    Pools cell representations separately for each gene.

    Input: (n_cells, n_genes, hidden_dim)
    Output: (n_genes, n_seeds)
    """
    def __init__(self, hidden_dim=64, n_seeds=16):
        super().__init__()
        self.pooling_score = nn.Linear(hidden_dim, 1)
        self.projection = nn.Linear(hidden_dim, n_seeds)
        self.norm = nn.LayerNorm(n_seeds)

    def forward(self, x):
        if x.ndim != 3:
            raise ValueError("Expected (n_cells, n_genes, hidden_dim)")
        scores = self.pooling_score(x)
        weights = torch.softmax(scores, dim=0)
        pooled = (weights * x).sum(dim=0)
        output = self.projection(pooled)
        return self.norm(output)\n