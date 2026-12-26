# BioMosaic-HG formal experiment protocol

## Common rules

- Model seed: 2027; fixed DDA split seed: 1234.
- Formal evaluation: all ten folds, without deleting difficult folds or
  selecting post-hoc top folds.
- Validation/test class ratio: 1:1.
- All known DDA positives are excluded from negative pools.
- Checkpoint selection uses validation data only; test labels never select an
  epoch, model, threshold or structural candidate.
- Report the ten-fold mean, sample standard deviation and 95% confidence
  interval for AUC, AUPR, Accuracy, Precision, Recall, F1 and MCC.
- The two new modules start with a residual scale of 0.05 and are bounded by
  0.20; this registered setting must not be tuned on test outcomes.

## Dataset routes

| Dataset | Second mediator | Train ratio | Batch | Formal entry |
|---|---|---:|---:|---|
| OpenBioLink | Phenotype | 1:30 | 1024 | `bash run_final.sh OpenBioLink` |
| PrimeKG | Phenotype | 1:30 | 1024 | `bash run_final.sh PrimeKG` |
| BioKG | Pathway + audited gene/pathway bridge | 1:10 | 8192 | `bash run_final.sh BioKG` |

All three routes enable the same reliability-aware dual adapter and sparse
cross-mediator interaction. BioKG alone enables the pathway reliability gate
and curated UniProt--KEGG bridge because its native pathway incidence is much
sparser. This dataset-specific routing uses supporting biology only and does
not change target DDA splits or formal evaluation.

## Primary outputs

Results are stored under:

`code/Logs_/BioMosaic-HG-Paper4.0/<Dataset>/<run_name>/`

Paper values must be taken from the pre-registered primary test section in
`test_summary.json`. Validation peaks and exploratory fold selections must not
replace those values.
