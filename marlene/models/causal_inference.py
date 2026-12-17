import torch
import torch.nn as nn


class InterventionEffectEstimator(nn.Module):
    """
    Intervention-aware gene-level effect estimator.

    Inputs:
        treated: (batch_size, n_genes)
        control: (batch_size, n_genes)

    Outputs:
        gene_effects: (n_genes,)
        overall_effect: scalar

    Note:
        Effects are associational estimates unless supported
        by an appropriate causal identification strategy.
    """

    def __init__(self, n_genes: int, hidden_dim: int = 64):
        super().__init__()

        self.n_genes = n_genes

        self.effect_network = nn.Sequential(
            nn.Linear(2 * n_genes, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_genes)
        )

    def forward(self, treated, control):
        if treated.ndim != 2 or control.ndim != 2:
            raise ValueError("Inputs must have shape (batch_size, n_genes)")

        if treated.shape != control.shape:
            raise ValueError("Treated and control shapes must match")

        if treated.shape[1] != self.n_genes:
            raise ValueError(f"Expected {self.n_genes} genes")

        inputs = torch.cat([treated, control], dim=-1)

        gene_effects = self.effect_network(inputs).mean(dim=0)

        overall_effect = gene_effects.abs().mean()

        return gene_effects, overall_effect
