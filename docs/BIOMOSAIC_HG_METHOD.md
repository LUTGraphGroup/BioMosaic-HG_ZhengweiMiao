# BioMosaic-HG method record

## Registered identity

- Short name: **BioMosaic-HG**
- Full name: **BioMosaic-HG: Reliability-Guided Cross-Mediator Hypergraph
  Learning with Multi-Source Biological Semantics for Drug Repositioning**
- Code release: Paper4.0
- Parent implementation: Paper3.9-V3-Final (copied, not edited in place)

## Suggestion 1: reliability-aware dual adaptation

For node type `t`, let `s_t` be the frozen authoritative semantic feature and
`h_t=P_t(s_t)` its established type-specific projection. A compact structural
context `c_t` is constructed from non-DDA support degrees, semantic
availability/missingness and cross-side mediator coverage. The added branch is:

`u_t = GELU(A_t LN(c_t))`

`(gamma_t, beta_t) = B_t u_t`

`h'_t = h_t + alpha_t g_t [tanh(gamma_t) * LN(h_t) + beta_t]`

where `A_t,B_t` are rank-16 projections, `g_t` is a node-wise sigmoid gate and
`alpha_t = 0.20 sigmoid(a_t)` starts at 0.05. This branch is deliberately small;
the source feature matrix is frozen and is not compressed into a replacement
representation.

For BioKG, authoritative KEGG conversion and membership mappings additionally
connect UniProt genes to the KEGG pathway nodes already present in BioKG. This
adds 17,475 weighted, bidirectional graph incidences. It does not add or infer
any target DDA edge.

## Suggestion 2: cross-mediator hypergraph interaction

The original node-to-mediator and mediator-to-node route is expanded to:

`drug/disease -> gene and phenotype/pathway -> cross-mediator interaction -> drug/disease`

A sparse candidate graph is fixed before training. Candidate gene--mediator
pairs must share non-DDA drug/disease incidence or appear in the audited BioKG
gene--pathway bridge. At most six high-confidence neighbours are kept per
endpoint from each direction.

For a selected source mediator `j` and destination mediator `i`, attention head
`m` uses low-rank queries, keys and values:

`e_ij^m = <Q_m h_i, K_m h_j>/sqrt(d_m) + log(rho_ij r_j)`

`a_ij^m = softmax_j(e_ij^m)`

`z_i = W_O concat_m sum_j a_ij^m V_m h_j`

The update is `h'_i = h_i + beta q_i LN(z_i)`, where `q_i` depends on source
reliability, support degree and attention certainty. The scale
`beta = 0.20 sigmoid(b)` starts at 0.05. Gene-to-mediator and
mediator-to-gene updates read the same state snapshot, avoiding order bias.

## Leakage controls

- Neither context construction nor crosstalk candidate construction reads DDA
  edges, split labels, validation metrics or test metrics.
- BioKG bridge provenance, raw source hashes and generated edge hashes are
  stored under `data/BioKG`.
- Fixed DDA splits, class ratios and formal test aggregation remain unchanged
  from each dataset's registered V3 main experiment.

## Clean ablations

- Append `--no_reliability_dual_adapter` to remove Suggestion 1's adapter.
- Append `--no_mediator_crosstalk` to remove Suggestion 2.
- On BioKG, append `--no_biokg_gene_pathway_bridge` to remove the curated bridge.
- All other arguments and the DDA split seed must remain identical.
