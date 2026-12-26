"""Author-published TraNce benchmark schemas and paper statistics."""

DATASET_SPECS = {
    "OpenBioLink": {
        "mediator": "phenotype",
        "download_url": (
            "https://drive.google.com/drive/folders/"
            "1K7yE0mgQOZsKCcDM-k_rYZFYmKmxWbrZ"),
        "entities": {
            "drug": 499,
            "disease": 331,
            "gene": 2917,
            "phenotype": 1547,
        },
        "edges": {
            "drug-disease.csv": (1547, ("drug_idx", "disease_idx")),
            "drug-gene.csv": (8960, ("drug_idx", "gene_idx")),
            "disease-gene.csv": (574, ("disease_idx", "gene_idx")),
            "drug-phenotype.csv": (
                25459, ("drug_idx", "phenotype_idx")),
            "disease-phenotype.csv": (
                1091, ("disease_idx", "phenotype_idx")),
        },
    },
    "PrimeKG": {
        "mediator": "phenotype",
        "download_url": (
            "https://drive.google.com/drive/folders/"
            "1jqJGuecCuvgi-0gNtQuPNv2HyXt-rFjO"),
        "entities": {
            "drug": 1507,
            "disease": 1125,
            "gene": 7477,
            "phenotype": 3911,
        },
        "edges": {
            "drug-disease.csv": (8601, ("drug_idx", "disease_idx")),
            "drug-gene.csv": (12249, ("drug_idx", "gene_idx")),
            "disease-gene.csv": (50527, ("disease_idx", "gene_idx")),
            "drug-phenotype.csv": (
                51805, ("drug_idx", "phenotype_idx")),
            "disease-phenotype.csv": (
                13949, ("disease_idx", "phenotype_idx")),
        },
    },
    "BioKG": {
        "mediator": "pathway",
        "download_url": (
            "https://drive.google.com/drive/folders/"
            "1lVFo0o2dTV8FH6uhd73-x9RTOgLU-buL"),
        "entities": {
            "drug": 2142,
            "disease": 1780,
            "gene": 21931,
            "pathway": 1276,
        },
        "edges": {
            "drug-disease.csv": (50563, ("drug_idx", "disease_idx")),
            "drug-gene.csv": (7732, ("drug_idx", "gene_idx")),
            "disease-gene.csv": (91076, ("disease_idx", "gene_idx")),
            "drug-pathway.csv": (3521, ("drug_idx", "pathway_idx")),
            "disease-pathway.csv": (
                1150, ("disease_idx", "pathway_idx")),
        },
    },
}


def required_files(dataset_name):
    spec = DATASET_SPECS[dataset_name]
    mappings = ["{}_to_idx.json".format(name) for name in spec["entities"]]
    return tuple(mappings + list(spec["edges"]))
