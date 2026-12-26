"""Build a DDA-label-free BioKG UniProt--KEGG pathway bridge.

Only authoritative identifier conversion and pathway membership endpoints are
used.  ``drug-disease.csv`` is deliberately neither opened nor inspected.
Raw responses are cached so repeated runs are fast and reproducible.
"""

import argparse
import csv
import hashlib
import json
import os
import tempfile
import time
import urllib.request


SOURCES = {
    "uniprot_to_hsa_gene": "https://rest.kegg.jp/conv/hsa/uniprot",
    "hsa_gene_to_pathway": "https://rest.kegg.jp/link/pathway/hsa",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_text(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    descriptor, temporary_path = tempfile.mkstemp(
        prefix=".biomosaic_", dir=os.path.dirname(path), text=True)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)


def retrieve(url, cache_path, timeout, retries, refresh):
    if os.path.isfile(cache_path) and not refresh:
        with open(cache_path, encoding="utf-8") as handle:
            return handle.read(), "cache"
    last_error = None
    for attempt in range(retries):
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "BioMosaic-HG/4.0"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                text = response.read().decode("utf-8")
            if not text.strip():
                raise RuntimeError("empty response")
            atomic_write_text(cache_path, text)
            return text, "network"
        except Exception as error:  # pragma: no cover - network dependent
            last_error = error
            if attempt + 1 < retries:
                time.sleep(min(2 ** attempt, 8))
    raise RuntimeError("Unable to retrieve {}: {}".format(url, last_error))


def strip_prefix(value):
    return value.strip().split(":", 1)[-1]


def parse_two_column(text):
    for line in text.splitlines():
        fields = line.strip().split("\t")
        if len(fields) >= 2:
            yield fields[0], fields[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--refresh", action="store_true")
    arguments = parser.parse_args()

    dataset_path = os.path.abspath(os.path.join(arguments.data_root, "BioKG"))
    cache_path = os.path.join(dataset_path, "gene_pathway_sources")
    os.makedirs(cache_path, exist_ok=True)
    with open(os.path.join(dataset_path, "gene_to_idx.json"), encoding="utf-8") as handle:
        gene_to_idx = json.load(handle)
    with open(os.path.join(dataset_path, "pathway_to_idx.json"), encoding="utf-8") as handle:
        pathway_to_idx = json.load(handle)

    source_text = {}
    source_audit = {}
    for source_name, url in SOURCES.items():
        raw_path = os.path.join(cache_path, source_name + ".tsv")
        text, retrieval = retrieve(
            url, raw_path, arguments.timeout, arguments.retries,
            arguments.refresh)
        source_text[source_name] = text
        source_audit[source_name] = {
            "url": url,
            "cache_file": os.path.relpath(raw_path, dataset_path).replace("\\", "/"),
            "retrieval": retrieval,
            "sha256": sha256_file(raw_path),
        }

    uniprot_to_hsa = {}
    for left, right in parse_two_column(source_text["uniprot_to_hsa_gene"]):
        if left.startswith("up:"):
            accession, hsa_gene = strip_prefix(left), strip_prefix(right)
        else:
            accession, hsa_gene = strip_prefix(right), strip_prefix(left)
        uniprot_to_hsa.setdefault(accession, set()).add(hsa_gene)

    hsa_to_pathways = {}
    for left, right in parse_two_column(source_text["hsa_gene_to_pathway"]):
        if left.startswith("hsa:"):
            hsa_gene, pathway = strip_prefix(left), strip_prefix(right)
        else:
            hsa_gene, pathway = strip_prefix(right), strip_prefix(left)
        hsa_to_pathways.setdefault(hsa_gene, set()).add(pathway)

    rows = {}
    mapped_genes = set()
    mapped_pathways = set()
    for accession, gene_idx in gene_to_idx.items():
        accessions = (accession, accession.split("-", 1)[0])
        exact = accession in uniprot_to_hsa
        for candidate in accessions:
            for hsa_gene in uniprot_to_hsa.get(candidate, ()):
                for pathway in hsa_to_pathways.get(hsa_gene, ()):
                    pathway_code = pathway.replace("path:", "")
                    map_code = "map" + pathway_code[3:] if pathway_code.startswith("hsa") else pathway_code
                    aligned_pathway = (
                        pathway_code if pathway_code in pathway_to_idx
                        else map_code if map_code in pathway_to_idx else None)
                    if aligned_pathway is None:
                        continue
                    confidence = 1.0 if exact and candidate == accession else 0.90
                    key = (int(gene_idx), int(pathway_to_idx[aligned_pathway]))
                    rows[key] = max(rows.get(key, 0.0), confidence)
                    mapped_genes.add(int(gene_idx))
                    mapped_pathways.add(int(pathway_to_idx[aligned_pathway]))

    output_path = os.path.join(dataset_path, "gene-pathway.csv")
    lines = ["gene_idx,pathway_idx,confidence\n"]
    for (gene_idx, pathway_idx), confidence in sorted(rows.items()):
        lines.append("{},{},{:.2f}\n".format(
            gene_idx, pathway_idx, confidence))
    atomic_write_text(output_path, "".join(lines))

    audit = {
        "schema_version": "BioMosaic-HG-gene-pathway-v1",
        "dataset": "BioKG",
        "construction": "UniProt accession -> KEGG human gene -> KEGG pathway",
        "no_label_leakage": True,
        "drug_disease_labels_used": False,
        "drug_disease_file_opened": False,
        "validation_or_test_metrics_used": False,
        "sources": source_audit,
        "edge_file": {
            "path": "gene-pathway.csv",
            "sha256": sha256_file(output_path),
            "rows": len(rows),
        },
        "coverage": {
            "mapped_genes": len(mapped_genes),
            "total_biokg_genes": len(gene_to_idx),
            "mapped_pathways": len(mapped_pathways),
            "total_biokg_pathways": len(pathway_to_idx),
        },
        "confidence": {
            "exact_uniprot_mapping": 1.0,
            "isoform_to_canonical_mapping": 0.90,
        },
    }
    audit_path = os.path.join(dataset_path, "GENE_PATHWAY_BRIDGE_AUDIT.json")
    atomic_write_text(
        audit_path, json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    if not rows:
        raise RuntimeError("No BioKG gene-pathway edges were aligned")


if __name__ == "__main__":
    main()
