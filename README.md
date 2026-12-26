# BioMosaic-HG

Reliability-guided cross-mediator hypergraph learning for drug repositioning.

This source tree contains model code, preprocessing, data checks and training entry points. A separate source-only ZIP omits every dataset. No saved predictions, trained models, performance tables or trajectories are distributed here.

## Environment

The training launchers use Bash on Linux and look for `.venv/bin/python` inside the project. The original setup targets Python 3.12, PyTorch 2.3.0 with CUDA 12.1 and DGL 2.2.1. Use a fresh project directory. Review `setup_server.sh` first because it can recreate the project environment. GPU training requires a compatible NVIDIA driver. On a compatible Linux host, from this directory:

```bash
bash setup_server.sh
source .venv/bin/activate
```

The optional download and feature-building requirements are separate. Existing prepared NPZ inputs do not require re-encoding.

## Inputs

| Version | Drugs | Diseases | Genes | Other nodes | DDA pairs |
|---|---:|---:|---:|---|---:|
| OpenBioLink | 499 | 331 | 2,917 | 1,547 phenotypes | 1,547 |
| PrimeKG | 1,507 | 1,125 | 7,477 | 3,911 phenotypes | 8,601 |
| BioKG | 2,142 | 1,780 | 21,931 | 1,276 pathways | 50,563 |
| BioKG_PathwayUpdated | 2,142 | 1,780 | 21,931 | 1,714 pathways | 50,563 |

The full local copy uses `data/{OpenBioLink,PrimeKG,BioKG}/` and `extensions/BioKG_PathwayUpdated/data/BioKG/`. Keep both BioKG versions in place. An entity mapping assigns zero-based row indices. Edge CSVs reference those indices. NPZ files store input vectors, IDs, row indices and observation masks. An unobserved vector is marked in the mask. `drug-disease.csv` supplies labels for splitting and supervision. Auxiliary edges provide graph context.

For a source-only copy, place the prepared inputs at the paths above. The benchmark URLs are recorded in `code/paper3_specs.py`. Downloading base relations alone does not supply the semantic features or the augmented BioKG graph. See `docs/SEMANTIC_FEATURES.md` for the optional feature preparation workflow. Check the terms of the source databases and encoders before redistributing any material.

## Verify and launch

Run the following from a clean full copy before generating outputs. The first check verifies the local release inventory, the next checks mappings, feature rows and relations in all four versions. The third command only previews a training command.

```bash
python -B verify_release.py
python -B check_inputs.py
python -B launch.py PrimeKG --show
```

To start training, omit `--show`. Choose one of the four version names from the table. The added launcher passes L=4, H=4, K=9 and semantic adapter rank R=8 explicitly, with cross-mediator projection rank 16, model seed 2027, split seed 1234, ten folds and patience 10. Other settings, including the minimum training epochs, come from the dataset-specific shell profiles. The original shell profiles have different defaults. This is a configuration example, with no claim of exact replay of a particular historical run.

## Source map

- `code/main.py`, `model.py` and `model_train.py` implement training and evaluation.
- `code/dataloader.py`, `hypergraph_data.py` and `cold_start.py` handle data, graphs and splits.
- The semantic and reliability modules live in `code/`. Data preparation, validation and unit tests are in the same directory.
- The `run_*.sh` scripts include cold-start, ablation, parameter and case-study workflows. Review their own arguments separately. The main launcher only covers the main prediction task.
- `docs/Original_guide.md` and the other method notes preserve earlier usage examples. Replace machine-specific example paths with the location of this copy.
