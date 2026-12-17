
from typing import List

import numpy as np
import torch
import torch.nn as nn
from torch.nn.init import xavier_uniform_

from .attention import F_SelfAttention
from .marlene import TopK
from .rna_encoder import RNAEncoder
from .atac_encoder import ATACEncoder
from .multimodal_fusion import MultiModalFusion
from .gene_pooling import GeneWisePooling
from .causal_inference import InterventionEffectEstimator


class MarleneMultiOmics(nn.Module):
    """
    Multi-omics extension of Marlene.

    Inputs:
        rna_seq: list of (cells, genes) tensors, one per timepoint
        atac_seq: list of (cells, peaks) tensors, one per timepoint
        peak_to_gene: (peaks, genes) mapping matrix

    Outputs:
        classification logits and temporal attention matrices.
    """

    def __init__(
        self,
        *,
        n_genes: int,
        n_peaks: int,
        n_classes: int,
        TF_mask=None,
        hidden_dim: int = 64,
        n_seeds: int = 16,
        sparse_q: float = 0.98,
        n_hidden=None,
        modality="combined",
    ):
        super().__init__()

        if modality not in ("combined", "rna", "atac"):
            raise ValueError(
                "modality must be 'combined', 'rna', or 'atac'."
            )

        self.modality = modality

        self.n_genes = n_genes
        self.n_peaks = n_peaks
        self.n_classes = n_classes
        self.n_seeds = n_seeds
        self.n_hidden = n_hidden

        if TF_mask is not None:
            TF_mask = torch.as_tensor(TF_mask, dtype=torch.bool)
            if TF_mask.numel() != n_genes:
                raise ValueError("TF_mask must contain one value per gene.")

        self.register_buffer("TF_mask", TF_mask)

        self.rna_encoder = RNAEncoder(n_genes, hidden_dim)
        self.atac_encoder = ATACEncoder(n_peaks, n_genes, hidden_dim)
        self.fusion = MultiModalFusion(hidden_dim)
        self.gene_pooling = GeneWisePooling(hidden_dim, n_seeds)
        self.causal_estimator = InterventionEffectEstimator(n_genes, hidden_dim)

        self.topk = TopK(n_seeds, n_seeds)
        self.attention = F_SelfAttention(sparse_q=sparse_q)

        self.query_w = nn.Parameter(torch.empty(n_seeds, n_seeds))
        self.key_w = nn.Parameter(torch.empty(n_seeds, n_seeds))

        self.gru_query = nn.GRU(n_seeds, n_seeds)
        self.gru_key = nn.GRU(n_seeds, n_seeds)

        if n_hidden is None:
            self.lin1 = nn.Linear(n_genes, n_classes)
        else:
            self.lin1 = nn.Linear(n_genes, n_hidden)
            self.relu = nn.ReLU()
            self.lin2 = nn.Linear(n_hidden, n_classes)

        self.reset_params()

    def reset_params(self):
        xavier_uniform_(self.query_w)
        xavier_uniform_(self.key_w)

    def forward(
        self,
        rna_seq: List[torch.Tensor],
        atac_seq: List[torch.Tensor],
        peak_to_gene: torch.Tensor,
        attn_only: bool = False,
        treated_rna=None,
        control_rna=None,
    ):
        if len(rna_seq) == 0 or len(rna_seq) != len(atac_seq):
            raise ValueError("RNA and ATAC sequences must have equal nonzero length.")

        if peak_to_gene.shape != (self.n_peaks, self.n_genes):
            raise ValueError("Incorrect peak_to_gene matrix dimensions.")

        device = self.query_w.device
        peak_to_gene = peak_to_gene.to(device=device)

        attn_seq = []
        query_w = self.query_w
        key_w = self.key_w

        for rna, atac in zip(rna_seq, atac_seq):
            rna = rna.to(device)
            atac = atac.to(device)

            if rna.shape[0] != atac.shape[0]:
                raise ValueError("RNA and ATAC cells must be paired in the same order.")

            if self.modality == "rna":
                gene_features = self.rna_encoder(rna)

            elif self.modality == "atac":
                gene_features = self.atac_encoder(atac, peak_to_gene)

            else:
                rna_features = self.rna_encoder(rna)
                atac_features = self.atac_encoder(atac, peak_to_gene)
                gene_features = self.fusion(rna_features, atac_features)

            # (genes, n_seeds)
            h = self.gene_pooling(gene_features)

            # Temporal evolution of query and key weights
            h_pool = self.topk(h)

            _, query_state = self.gru_query(h_pool.unsqueeze(0), query_w.unsqueeze(0))
            _, key_state = self.gru_key(h_pool.unsqueeze(0), key_w.unsqueeze(0))

            query_w = query_state[-1]
            key_w = key_state[-1]

            A = self.attention(
                x=h,
                query_w=query_w,
                key_w=key_w,
                TF_mask=self.TF_mask,
            )
            attn_seq.append(A)

        attn_seq = torch.stack(attn_seq)

        if attn_only:
            return attn_seq

        outputs = []

        for rna, A in zip(rna_seq, attn_seq):
            rna = rna.to(device)

            if self.TF_mask is not None:
                rna = rna[..., self.TF_mask]

            out = self.lin1(rna @ A.T)

            if self.n_hidden is not None:
                out = self.lin2(self.relu(out))

            outputs.append(out.sum(dim=0))

        logits = torch.stack(outputs).sum(dim=0)

        if (treated_rna is None) != (control_rna is None):
            raise ValueError("Provide both treated_rna and control_rna.")

        if treated_rna is not None:
            gene_effects, overall_effect = self.causal_estimator(
                treated_rna.to(device),
                control_rna.to(device),
            )
            return logits, attn_seq, gene_effects, overall_effect

        return logits, attn_seq
