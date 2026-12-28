# Causal-Marlene: Biological Analysis Results

## Dataset
- GEO accession: GSE154873
- Biological system: MCF7 breast cancer cells
- Conditions: Vehicle and E2
- Matched cells: 6,438
- RNA and ATAC modalities were processed from the same cells.

## Model
- Combined RNA + ATAC architecture.
- Gated multimodal fusion.
- Gene-wise pooling and attention-based representation.
- Selected RNA features: 4,000 genes.
- Peak-to-gene mapping: nearest annotated TSS within 100 kb.
- The proximity-based mapping is a heuristic, not experimentally confirmed enhancer-gene evidence.

## Preliminary evaluation
- Training: 160 groups.
- Held-out evaluation: 39 groups.
- Reported held-out group accuracy: 1.00.
- Reported held-out loss: 0.00.
- Groups were formed from cells in the same experiment.
- The dataset does not provide independent biological replicate identifiers.
- Therefore, these results do not establish independent biological generalization.

## Exploratory attention analysis
- Vehicle groups: 18.
- E2 groups: 21.
- GINS2 incoming attention share:
  - Vehicle: approximately 17.06%.
  - E2: approximately 33.01%.
- PBX1 -> GINS2 was found in RegNetwork and showed higher model attention under E2.
- The strongest 1,000 differential attention pairs contained one RegNetwork match.
- No TRRUST matches were found among those 1,000 pairs.

## Interpretation and limitations
- Attention values represent learned model associations, not proof of regulatory or causal interactions.
- The peak-to-gene mapping is based on genomic proximity.
- Database overlap is preliminary and limited.
- The current dataset does not establish causal effects or independent replicate validation.
- Further differential-expression, accessibility, pathway, and regulatory validation analyses are needed.

## Files
- `condition_attention_matrices.npz`: Vehicle, E2, and difference attention matrices.
- `selected_gene_mapping.csv`: mapping of model indices to selected genes.
- `top_1000_candidate_pairs.csv`: strongest differential attention candidates.
- `database_validated_pairs.csv`: database-supported candidate pairs.
- `known_gins2_interactions.csv`: known RegNetwork interactions involving GINS2.
- `gins2_group_attention.csv`: group-level GINS2 attention summaries.
