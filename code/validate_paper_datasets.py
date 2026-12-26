"""Validate downloaded TraNce paper datasets against Tables 2 and 3."""

import argparse
import csv
import hashlib
import json
import os

from paper3_specs import DATASET_SPECS, required_files


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_mapping(path, expected_count):
    with open(path, "r", encoding="utf-8-sig") as handle:
        mapping = json.load(handle)
    indices = [int(value) for value in mapping.values()]
    expected = list(range(expected_count))
    if len(mapping) != expected_count or sorted(indices) != expected:
        raise ValueError(
            "{} is not a contiguous mapping with {} rows".format(
                path, expected_count))
    return mapping


def _validate_edges(path, expected_rows, columns, entity_counts):
    seen = set()
    rows = 0
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [column for column in columns if column not in reader.fieldnames]
        if missing:
            raise ValueError("{} is missing columns {}".format(path, missing))
        for row in reader:
            pair = tuple(int(row[column]) for column in columns)
            if pair in seen:
                raise ValueError("{} contains duplicate pair {}".format(path, pair))
            seen.add(pair)
            rows += 1
    if rows != expected_rows:
        raise ValueError(
            "{} has {} rows; paper reports {}".format(
                path, rows, expected_rows))

    for position, column in enumerate(columns):
        entity = column[:-4] if column.endswith("_idx") else column
        count = entity_counts[entity]
        if any(pair[position] < 0 or pair[position] >= count for pair in seen):
            raise ValueError("{} contains out-of-range {}".format(path, column))
    return rows


def validate_dataset_dir(dataset_name, dataset_dir):
    spec = DATASET_SPECS[dataset_name]
    missing = [
        name for name in required_files(dataset_name)
        if not os.path.isfile(os.path.join(dataset_dir, name))
    ]
    if missing:
        raise FileNotFoundError(
            "{} is missing {}".format(dataset_dir, ", ".join(missing)))

    mapping_counts = {}
    for entity, expected_count in spec["entities"].items():
        filename = "{}_to_idx.json".format(entity)
        mapping = _load_mapping(
            os.path.join(dataset_dir, filename), expected_count)
        mapping_counts[entity] = len(mapping)

    edge_counts = {}
    for filename, (expected_rows, columns) in spec["edges"].items():
        edge_counts[filename] = _validate_edges(
            os.path.join(dataset_dir, filename),
            expected_rows, columns, spec["entities"])

    return {
        "dataset": dataset_name,
        "status": "passed",
        "mediator": spec["mediator"],
        "entities": mapping_counts,
        "edges": edge_counts,
        "files": {
            name: {
                "bytes": os.path.getsize(os.path.join(dataset_dir, name)),
                "sha256": _sha256(os.path.join(dataset_dir, name)),
            }
            for name in required_files(dataset_name)
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="../data")
    parser.add_argument(
        "--dataset", choices=["all", "installed"] + list(DATASET_SPECS),
        default="all")
    parser.add_argument(
        "--report", default=None,
        help="optional JSON output; defaults to DATA_ROOT/PAPER3_VALIDATION.json")
    args = parser.parse_args()

    data_root = os.path.abspath(args.data_root)
    if args.dataset == "all":
        selected = list(DATASET_SPECS)
    elif args.dataset == "installed":
        selected = [
            name for name in DATASET_SPECS
            if os.path.isdir(os.path.join(data_root, name))]
        if not selected:
            raise FileNotFoundError(
                "No supported dataset directory is installed under {}".format(
                    data_root))
    else:
        selected = [args.dataset]
    reports = {
        name: validate_dataset_dir(name, os.path.join(data_root, name))
        for name in selected
    }
    output = args.report or os.path.join(data_root, "PAPER3_VALIDATION.json")
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(reports, handle, indent=2, ensure_ascii=False)
    print(json.dumps(reports, indent=2, ensure_ascii=False))
    print("Validation report: {}".format(output))


if __name__ == "__main__":
    main()
