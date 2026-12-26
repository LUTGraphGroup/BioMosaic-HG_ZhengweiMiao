# BioMosaic-HG parameter sensitivity protocol

This module changes one parameter at a time and leaves the final-model data,
split seed, negative ratios, feature system, loss functions, and checkpoint
selection rule unchanged.

## What counts as a hypergraph hop?

The released final configuration uses `--num_layers 2`.  Each layer is one
typed hypergraph propagation block containing a node-to-mediator stage and a
mediator-to-node stage, with the sparse gene--phenotype/pathway interaction
inserted between them.  Therefore the final model performs two complete
hypergraph propagation blocks (four directed incidence traversals), rather
than two ordinary graph edges.

## One-factor grids

| Family | Tested values | Final-model reference |
|---|---:|---:|
| Propagation blocks `L` | 1, 2, 3, 4 | 2 |
| Attention heads `H` | 2, 4, 8 | 4 |
| Cross-mediator Top-`K` | 3, 6, 9, 12 | 6 |
| Semantic-adapter rank `r` | 8, 16, 32 | 16 |

The three-fold screening stage always uses Folds 1--3 and patience 10 for all
candidates, including the baseline.  It is exploratory and must not be
reported as a ten-fold result.  The confirmation stage uses all ten fixed
folds and inherits the final model's pre-registered training schedule.

## Commands

Run only the propagation-depth screening first:

```bash
bash run_parameter_sensitivity.sh OpenBioLink screen3 depth
```

Run all four screening groups:

```bash
bash run_parameter_sensitivity.sh OpenBioLink screen3 all
```

Confirm a group on all ten fixed folds:

```bash
bash run_parameter_sensitivity.sh OpenBioLink full10 depth
```

Replace `OpenBioLink` with `PrimeKG` or `BioKG` without changing the protocol.
The runner skips only complete, parseable results.  It writes machine-readable
CSV/JSON summaries and, when Matplotlib is available, a four-panel PDF/PNG
figure under:

```
code/Logs_/BioMosaic-HG-Paper4.0/<DATASET>/parameter_sensitivity_summary/
```

All reported means use `preregistered_primary_test_metrics`; validation peaks
are not substituted for test results, and no low-scoring fold is removed.

