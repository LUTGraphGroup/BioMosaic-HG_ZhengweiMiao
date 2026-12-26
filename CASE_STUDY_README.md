# PrimeKG case-study protocol

This module performs **post-hoc hypothesis generation only**. It does not
retrain BioMosaic-HG, change the registered train/validation/test splits, or
modify any completed result. It uses the ten `peak_weight_average.ckpt`
checkpoints from the final PrimeKG experiment and restores their architecture
from the experiment's own `run_config.json`.

The three diseases are fixed before inference to cover distinct biological
settings:

- Alzheimer disease (neurodegeneration);
- idiopathic pulmonary fibrosis (fibrotic disease);
- glioblastoma (disease) (oncology).

For each disease, every indexed PrimeKG drug is considered after removing all
drug--disease edges already observed anywhere in the source graph. Each fold
produces a validation-only calibrated probability and a rank. The exported
ensemble score is the ten-fold mean; uncertainty is the sample standard
deviation and a two-sided 95% t interval. Top-10/Top-20 fold counts quantify
ranking stability.

Mechanistic support is deliberately conservative. The script reports only
observed two-hop `drug--gene--disease` and `drug--phenotype--disease` paths.
These paths are structural evidence, not learned causal attribution. The
ranked candidates must subsequently be checked against independent literature,
clinical-trial, indication, safety and novelty sources before they enter the
paper.

## Run on the server

```bash
cd /root/autodl-tmp/BioMosaic-HG-Paper4.0
source .venv/bin/activate

export DGLBACKEND=pytorch
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

RESULT_DIR="code/Logs_/BioMosaic-HG-Paper4.0/PrimeKG/primekg_biomosaic_hg_L4_K9_R8_earlystop10_10fold_seed2027"

nohup bash run_case_study_PrimeKG.sh "$RESULT_DIR" \
  > primekg_case_study.log 2>&1 &
echo $! | tee primekg_case_study.pid
tail -F primekg_case_study.log
```

The script refuses to run if `test_summary.json` does not cover exactly Folds
1--10, any primary metric is non-finite, or any required fold checkpoint is
missing.

## Outputs

Outputs are written to `<RESULT_DIR>/case_study_primekg/`:

- `primekg_case_study_all_candidates.csv`: every eligible candidate, all ten
  fold scores and ranks;
- `primekg_case_study_top_candidates.csv`: compact Top-20 lists;
- `primekg_case_study_mechanism_evidence.csv`: two-hop biological support;
- `primekg_case_study_summary.json`: protocol, hashes and checkpoint audit;
- `primekg_case_study_candidate_stability.png/.pdf`: paper-ready ranking
  stability figure.

If the inference environment does not contain `matplotlib`, the CSV/JSON
outputs are still complete. Install the optional plotting dependency or copy
the Top-20 CSV to a lightweight analysis machine, then regenerate the audited
publication figure without loading PyTorch or DGL:

```bash
python -m pip install matplotlib
python code/plot_case_study.py \
  --input "$RESULT_DIR/case_study_primekg/primekg_case_study_top_candidates.csv" \
  --output-dir "$RESULT_DIR/case_study_primekg"
```

This creates `primekg_case_study_validation_spectrum.png/.pdf`, which adds
fold uncertainty, Top-10 recurrence, structural support, and explicitly
post-hoc external-evidence markers. The external markers are an audit layer;
they are not model inputs and must be reviewed when the literature changes.

Do not describe the output as a validated new indication until independent
external evidence has been collected.
