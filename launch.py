"""Select an input version and make the main hyperparameters explicit."""
from pathlib import Path
import argparse
import shlex
import subprocess

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["OpenBioLink", "PrimeKG", "BioKG", "BioKG_PathwayUpdated"])
    parser.add_argument("--show", action="store_true", help="print the command without starting training")
    args = parser.parse_args()
    updated = args.dataset == "BioKG_PathwayUpdated"
    dataset = "BioKG" if updated else args.dataset
    data = (ROOT / "extensions" / args.dataset / "data") if updated else ROOT / "data"
    cmd = ["bash", "run_final_" + dataset + ".sh", "--data_root", str(data),
           "--num_layers", "4", "--num_heads", "4", "--crosstalk_topk", "9",
           "--semantic_adapter_rank", "8", "--crosstalk_rank", "16",
           "--seed", "2027", "--dda_split_seed", "1234", "--K_fold", "10",
           "--fold_ids", "all", "--patience", "10",
           "--run_name", args.dataset + "_L4_H4_K9_R8_10fold_seed2027"]
    print(shlex.join(cmd), flush=True)
    if args.show:
        return
    if not (data / dataset / "drug-disease.csv").is_file():
        parser.error("Install the matching dataset under " + str(data))
    if dataset == "BioKG":
        for location in {data, ROOT / "data"}:
            for fname in ("gene-pathway.csv", "GENE_PATHWAY_BRIDGE_AUDIT.json"):
                if not (location / "BioKG" / fname).is_file():
                    parser.error("Missing BioKG bridge input in " + str(location))
    subprocess.run(cmd, cwd=ROOT, check=True)

if __name__ == "__main__":
    main()
