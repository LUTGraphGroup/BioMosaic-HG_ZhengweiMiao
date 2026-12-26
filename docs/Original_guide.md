# BioMosaic-HG Paper4.0

**Full name:** BioMosaic-HG: Reliability-Guided Cross-Mediator Hypergraph
Learning with Multi-Source Biological Semantics for Drug Repositioning

This is an independent successor directory copied from
`ProGene-TraNce-Paper3.9-V3-Final`. The source directory is not modified.

## What changed

### Suggestion 1: reliability-aware dual semantic--structural adaptation

The authoritative drug, disease, gene, phenotype and pathway features remain
frozen. A small FiLM-style adapter reads only DDA-label-free context:
semantic availability, relation-wise support degree, missingness and mediator
cross-side coverage. It adds a learned residual whose scale starts at `0.05`
and is hard-bounded below `0.20`. This enriches the state before hypergraph
propagation without replacing the original semantic vectors.

For BioKG, the same suggestion adds an audited UniProt--KEGG gene/pathway
bridge. The shipped `data/BioKG/gene-pathway.csv` contains 17,475 curated
memberships aligned to the existing BioKG indices. It was built without
opening `drug-disease.csv`; provenance and hashes are in
`data/BioKG/GENE_PATHWAY_BRIDGE_AUDIT.json`.

### Suggestion 2: reliability-guided cross-mediator interaction

Each typed hypergraph layer now follows:

`node -> gene/phenotype(pathway) -> cross-mediator attention -> node`

Gene--phenotype/pathway candidate pairs come from shared supporting incidence
and the audited BioKG bridge, never DDA labels. Bidirectional low-rank
multi-head attention uses source reliability, specificity, attention certainty
and a node-wise gate. The residual also starts at `0.05` and is bounded by
`0.20`. Top-k sparsification (`k=6`) prevents hubs from dominating.

Both additions are explicit switches. Omitting `--reliability_dual_adapter` or
`--mediator_crosstalk` recovers the corresponding V3 path for clean ablation.

## New-server environment

```bash
cd /root/autodl-tmp/BioMosaic-HG-Paper4.0

unset OMP_NUM_THREADS OMP_NUM_THREADSS
export OMP_NUM_THREADS=4
export DGLBACKEND=pytorch
export PIP_DEFAULT_TIMEOUT=600
export PIP_RETRIES=20
export PIP_RESUME_RETRIES=20

bash setup_server.sh
source .venv/bin/activate
bash smoke_final.sh all
```

`setup_server.sh` pins PyTorch 2.3.0+cu121, DGL 2.2.1+cu121 and torchdata
0.7.1, and reuses a complete project environment when one already exists.

## Main experiments

Run one formal ten-fold experiment (seed 2027):

```bash
cd /root/autodl-tmp/BioMosaic-HG-Paper4.0
source .venv/bin/activate
export DGLBACKEND=pytorch

nohup bash run_final.sh OpenBioLink > biomosaic_openbiolink.log 2>&1 &
echo $! | tee biomosaic_openbiolink.pid
tail -f biomosaic_openbiolink.log
```

Replace `OpenBioLink` with `PrimeKG` or `BioKG`. The scripts preserve the
registered V3 data split and evaluation protocol while enabling both new
modules. Override only the model seed with `BIOMOSAIC_SEED`, for example:

```bash
BIOMOSAIC_SEED=1234 bash run_final.sh OpenBioLink
```

## PrimeKG case study

After the final PrimeKG ten-fold experiment is complete, the independent
case-study module can rank only previously unobserved drug--disease pairs by
ensembling all ten pre-registered fold checkpoints. It does not retrain the
model or alter the main experiment. See `CASE_STUDY_README.md` for the strict
protocol, interpretation guardrails and server command.

## Rebuild the BioKG bridge only if needed

The bridge and its raw source cache are already shipped. To rebuild from the
authoritative KEGG REST mappings:

```bash
source .venv/bin/activate
python code/build_biokg_gene_pathway_bridge.py --data_root data --refresh
```

Rebuilding changes the evidence snapshot and therefore requires regenerating
the release manifest before treating the result as the same reproducible
package.

## Integrity and outputs

```bash
python verify_release.py
```

Outputs remain under `code/Logs_/...`. Formal paper values must come from the
pre-registered test summaries; validation peaks and selected top folds are
diagnostic only.

## Entity cold-start evaluation

The original pair-wise main experiment is unchanged. Optional DDA-edge
entity cold-start protocols are provided separately for unseen drugs and
unseen diseases. They use five edge-balanced, entity-disjoint folds, retain
only DDA-label-free biological side information, and additionally report
full-candidate macro MRR, Recall@10/20 and NDCG@10/20. See
`COLD_START_README.md` and run `bash smoke_cold_start.sh` before training.

For direct comparison with the original TraNce protocol, the additive
`run_trance_compatible_cold_start.sh` launcher performs five independent
random repeats. Each repeat holds out 20% of drugs or diseases, uses balanced
1:1 positive/unobserved samples in train, validation and test, and selects one
checkpoint from validation AUC+AUPR+MCC with patience 10. The independent
test set and full-candidate ranking evaluation remain intact.
