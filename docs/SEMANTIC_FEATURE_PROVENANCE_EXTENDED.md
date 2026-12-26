# Authentic initial-feature specification

The semantic pipeline reads only `*_to_idx.json`. It never reads DDA labels or
biological edge tables while creating initial features.

| Entity | Authoritative input | Encoder | Raw dimension |
|---|---|---|---:|
| Drug | PubChem Connectivity SMILES (CID, name or DrugBank cross-reference query) | Uni-Mol v1 CLS | 512 |
| Gene / protein | UniProtKB amino-acid sequence; reviewed human GeneID/symbol mapping where applicable | ESM-2 `esm2_t33_650M_UR50D`, residue mean | 1,280 |
| OpenBioLink disease | Disease Ontology name + definition | SapBERT CLS | 768 |
| OpenBioLink phenotype | Human Phenotype Ontology name + definition | SapBERT CLS | 768 |
| PrimeKG disease / phenotype | Exact PrimeKG biomedical entity label | SapBERT CLS | 768 |
| BioKG disease | NLM MeSH label + note | SapBERT CLS | 768 |
| BioKG `SMP*` pathway | SMPDB pathway name + description | SapBERT CLS | 768 |
| BioKG `hsaNNNNN` / `mapNNNNN` pathway | KEGG PATHWAY name + description + class + module text; canonicalized to `mapNNNNN` semantics | SapBERT CLS | 768 |

The Hugging Face model revisions are pinned in
`code/build_semantic_features.py`; the Uni-Mol package version is pinned in
`requirements-features.txt`. Uni-Mol Tools 0.1.4 is intentional: newer releases
require PyTorch and NumPy versions incompatible with the tested DGL 2.2.1 /
PyTorch 2.3 training environment.

Every output NPZ contains `vectors`, `row_idx`, `entity_id`, `observed_mask`,
`input_sha256`, `source_model`, and `source_manifest_sha256`. Source URLs and
mapping decisions are retained in `data/<dataset>/semantic_inputs/*.jsonl`.
For BioKG, `SEMANTIC_FEATURE_AUDIT.json` additionally records the fraction of
drug-pathway and disease-pathway edges whose mediator endpoint has an observed
semantic vector.  These auxiliary tables are used only for auditing coverage;
`drug-disease.csv` is never read during feature construction.

The raw pretrained models are frozen during HGNN training. A type-specific
linear layer projects each raw dimension into the common hidden space. A source
lookup that cannot be resolved remains an all-zero row with
`observed_mask=False`; the model substitutes one learned missing vector for that
type. It never relabels a random vector as a biochemical feature.
