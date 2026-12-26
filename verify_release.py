#!/usr/bin/env python3
import csv
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "code"))
from paper3_specs import DATASET_SPECS, required_files  # noqa: E402
from generate_release_manifest import release_files  # noqa: E402


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fail(message, errors):
    errors.append(message)
    print("FAIL:", message)


def validate_dataset(name, errors):
    spec = DATASET_SPECS[name]
    folder = os.path.join(ROOT, "data", name)
    for filename in required_files(name):
        if not os.path.isfile(os.path.join(folder, filename)):
            fail("{}/{} is missing".format(name, filename), errors)

    for entity_type, expected in spec["entities"].items():
        path = os.path.join(folder, "{}_to_idx.json".format(entity_type))
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as handle:
            mapping = json.load(handle)
        if len(mapping) != expected:
            fail("{} {} mapping: expected {}, got {}".format(
                name, entity_type, expected, len(mapping)), errors)

    for filename, (expected, _) in spec["edges"].items():
        path = os.path.join(folder, filename)
        if not os.path.isfile(path):
            continue
        with open(path, newline="", encoding="utf-8-sig") as handle:
            count = sum(1 for _ in csv.DictReader(handle))
        if count != expected:
            fail("{} {}: expected {} edges, got {}".format(
                name, filename, expected, count), errors)

    audit_path = os.path.join(folder, "SEMANTIC_FEATURE_AUDIT.json")
    if not os.path.isfile(audit_path):
        fail("{} semantic audit is missing".format(name), errors)
        return
    with open(audit_path, encoding="utf-8") as handle:
        audit = json.load(handle)
    if audit.get("drug_disease_labels_used") is not False:
        fail("{} audit does not certify label-free feature generation".format(name), errors)
    if audit.get("no_label_leakage") is not True:
        fail("{} audit does not certify no label leakage".format(name), errors)
    types = audit.get("types", {})
    for entity_type in spec["entities"]:
        row = types.get(entity_type)
        if not isinstance(row, dict):
            fail("{} audit lacks {} metadata".format(name, entity_type), errors)
            continue
        feature_file = row.get("feature_file")
        path = os.path.join(folder, feature_file or "")
        if not feature_file or not os.path.isfile(path):
            fail("{} {} feature file is missing".format(name, entity_type), errors)
            continue
        expected_hash = row.get("feature_sha256") or row.get("sha256")
        actual_hash = sha256(path)
        if expected_hash != actual_hash:
            fail("{} {} feature hash mismatch".format(name, entity_type), errors)
        if row.get("total") != spec["entities"][entity_type]:
            fail("{} {} feature row count metadata mismatch".format(
                name, entity_type), errors)
    print("PASS: {}".format(name))


def validate_manifest(errors):
    path = os.path.join(ROOT, "SHA256SUMS.txt")
    if not os.path.isfile(path):
        fail("SHA256SUMS.txt is missing", errors)
        return
    with open(path, encoding="utf-8") as handle:
        rows = [line.rstrip("\n") for line in handle if line.strip()]
    manifest_files = set()
    for line in rows:
        expected, relpath = line.split("  ", 1)
        manifest_files.add(relpath)
        target = os.path.join(ROOT, *relpath.split("/"))
        if not os.path.isfile(target):
            fail("manifest target missing: {}".format(relpath), errors)
        elif sha256(target) != expected:
            fail("manifest hash mismatch: {}".format(relpath), errors)
    actual_files = set(release_files())
    if manifest_files != actual_files:
        for relpath in sorted(actual_files - manifest_files):
            fail("release file absent from manifest: {}".format(relpath), errors)
        for relpath in sorted(manifest_files - actual_files):
            fail("manifest contains excluded/unknown file: {}".format(relpath), errors)
    print("PASS: release manifest ({} files)".format(len(rows)))


def validate_biokg_bridge(errors):
    folder = os.path.join(ROOT, "data", "BioKG")
    edge_path = os.path.join(folder, "gene-pathway.csv")
    audit_path = os.path.join(folder, "GENE_PATHWAY_BRIDGE_AUDIT.json")
    if not os.path.isfile(edge_path) or not os.path.isfile(audit_path):
        fail("BioKG gene-pathway bridge or audit is missing", errors)
        return
    with open(audit_path, encoding="utf-8") as handle:
        audit = json.load(handle)
    if (audit.get("no_label_leakage") is not True
            or audit.get("drug_disease_labels_used") is not False
            or audit.get("drug_disease_file_opened") is not False):
        fail("BioKG bridge lacks DDA-label-free certification", errors)
    edge_audit = audit.get("edge_file", {})
    if edge_audit.get("sha256") != sha256(edge_path):
        fail("BioKG gene-pathway edge hash mismatch", errors)
    with open(edge_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != edge_audit.get("rows"):
        fail("BioKG gene-pathway edge count mismatch", errors)
    if not rows:
        fail("BioKG gene-pathway bridge is empty", errors)
    print("PASS: BioKG DDA-label-free gene-pathway bridge ({} edges)".format(
        len(rows)))


def main():
    errors = []
    for name in ("OpenBioLink", "PrimeKG", "BioKG"):
        validate_dataset(name, errors)
    validate_biokg_bridge(errors)
    validate_manifest(errors)
    if errors:
        print("Release verification failed with {} error(s).".format(len(errors)))
        return 1
    print("Release verification: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
