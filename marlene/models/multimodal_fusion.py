import torch
import torch.nn as nn

class MultiModalFusion(nn.Module):
    """
    Learnable gated fusion of gene-level RNA and ATAC features.
    Inputs: (batch_size, n_genes, hidden_dim)
    Output: (batch_size, n_genes, hidden_dim)
    """
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid()
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, rna, atac):
        if rna.shape != atac.shape:
            raise ValueError("RNA and ATAC representations must have identical shapes")
        combined = torch.cat([rna, atac], dim=-1)
        alpha = self.gate(combined)
        fused = alpha * rna + (1 - alpha) * atac
        return self.norm(fused)\n