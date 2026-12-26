# BioMosaic-HG entity cold-start protocol

This extension is additive.  The default `--dda_split_mode pair` and every
existing `run_final*.sh` command preserve the original main experiment.

## Protocols

- `cold_drug`: test drugs never occur in train or validation DDA pairs.
- `cold_disease`: test diseases never occur in train or validation DDA pairs.
- DDA-label-free semantic features and DG/SG/DM/SM biological relations remain
  available.  The correct description is therefore *DDA-edge entity
  cold-start with biological side information*.
- Five edge-balanced entity folds are used.  Validation entities are also
  disjoint from train and test entities.
- Negative pairs are sampled only inside the corresponding train,
  validation or test cold-entity domain.  All known positives are excluded.
- Full-candidate macro MRR, Recall@10/20 and NDCG@10/20 are evaluated from the
  pre-registered primary checkpoint without test-label checkpoint selection.
- Cold-start launchers use validation-only early stopping with patience 10 and
  permit stopping after epoch 10.  The maximum epoch limit and all other
  dataset-specific optimization settings remain unchanged.

### TraNce-compatible repeated holdout

`--cold_start_partition_protocol trance_random_repeated` provides a separate
comparison protocol without changing the strict edge-balanced folds above.
In each of five independent repeats, 20% of the selected entity type is
randomly held out for test; a disjoint validation entity subset is sampled
from the remainder. An entity may reappear in the test set of another repeat,
which is expected for repeated random holdout. Train, validation and test use
1:1 positive/unobserved samples. Checkpoints use validation AUC+AUPR+MCC only;
the test set remains independent and is never used for model selection.

## Commands

One experiment:

```bash
bash run_cold_start.sh OpenBioLink cold_drug
```

One TraNce-compatible five-repeat experiment:

```bash
bash run_trance_compatible_cold_start.sh OpenBioLink cold_drug
```

All three datasets and both protocols:

```bash
nohup bash run_cold_start_suite.sh > biomosaic_cold_start_suite.log 2>&1 &
echo $! | tee biomosaic_cold_start_suite.pid
tail -F biomosaic_cold_start_suite.log
```

The suite is restart-safe at the run level: a valid five-fold
`test_summary.json` is skipped; an incomplete run is rerun under the same
pre-registered name and protocol.
