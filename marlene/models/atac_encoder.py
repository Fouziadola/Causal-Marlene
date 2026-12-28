import torch
import torch.nn as nn

class ATACEncoder(nn.Module):
    """
    Converts peak-level accessibility into gene-level representations.
    Inputs:
        atac: (batch_size, n_peaks)
        peak_to_gene: (n_peaks, n_genes)
    Output: (batch_size, n_genes, hidden_dim)
    """
    def __init__(self, n_peaks: int, n_genes: int, hidden_dim: int = 64):
        super().__init__()
        self.n_peaks = n_peaks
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

    def forward(self, atac, peak_to_gene):
        if atac.ndim != 2:
            raise ValueError("ATAC input must be 2-dimensional")
        if atac.shape[1] != self.n_peaks:
            raise ValueError("Incorrect number of ATAC peaks")
        if peak_to_gene.shape != (self.n_peaks, self.n_genes):
            raise ValueError("Incorrect peak-to-gene matrix shape")
        peak_to_gene = peak_to_gene.to(device=atac.device, dtype=atac.dtype)
        if peak_to_gene.layout != torch.strided:
            gene_accessibility = torch.sparse.mm(
                peak_to_gene.transpose(0, 1),
                atac.transpose(0, 1)
            ).transpose(0, 1)
        else:
            gene_accessibility = atac @ peak_to_gene
        h = self.projection(gene_accessibility.unsqueeze(-1))
        h = self.norm(h)
        h = h + self.refinement(h)
        return self.activation(h)