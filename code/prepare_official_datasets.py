"""Locate official Drive downloads and copy only validated paper files."""

import argparse
import json
import os
import shutil
import zipfile

from paper3_specs import DATASET_SPECS, required_files
from validate_paper_datasets import validate_dataset_dir


def _safe_extract(archive, destination):
    destination_abs = os.path.abspath(destination)
    with zipfile.ZipFile(archive) as handle:
        for member in handle.infolist():
            member_path = os.path.abspath(
                os.path.join(destination_abs, member.filename))
            if os.path.commonpath([destination_abs, member_path]) != destination_abs:
                raise ValueError("Unsafe archive member: {}".format(member.filename))
        handle.extractall(destination_abs)


def _extract_archives(source_root):
    extraction_root = os.path.join(source_root, "_extracted")
    for root, dirs, files in os.walk(source_root):
        if os.path.abspath(root).startswith(os.path.abspath(extraction_root)):
            continue
        for filename in files:
            if not filename.lower().endswith(".zip"):
                continue
            archive = os.path.join(root, filename)
            destination = os.path.join(
                extraction_root, os.path.splitext(filename)[0])
            marker = os.path.join(destination, ".extracted")
            if os.path.isfile(marker):
                continue
            os.makedirs(destination, exist_ok=True)
            _safe_extract(archive, destination)
            with open(marker, "w", encoding="utf-8") as handle:
                handle.write(os.path.abspath(archive) + "\n")


def _candidate_directories(source_root, dataset_name):
    required = set(required_files(dataset_name))
    candidates = []
    for root, _, files in os.walk(source_root):
        if required.issubset(set(files)):
            candidates.append(root)
    return candidates


def _find_valid_source(source_root, dataset_name):
    failures = []
    for candidate in _candidate_directories(source_root, dataset_name):
        try:
            validate_dataset_dir(dataset_name, candidate)
            return candidate
        except (ValueError, FileNotFoundError) as error:
            failures.append("{}: {}".format(candidate, error))
    detail = "\n".join(failures) if failures else "no complete candidate found"
    raise FileNotFoundError(
        "Could not locate the official {} files under {}:\n{}".format(
            dataset_name, source_root, detail))


def _copy_dataset(source, data_root, dataset_name):
    destination = os.path.join(data_root, dataset_name)
    if os.path.isdir(destination) and os.listdir(destination):
        validate_dataset_dir(dataset_name, destination)
        print("Already valid; keeping {}".format(destination))
        return destination
    if os.path.isdir(destination):
        os.rmdir(destination)

    staging = os.path.join(data_root, ".{}.staging".format(dataset_name))
    if os.path.exists(staging):
        raise FileExistsError(
            "Remove incomplete staging directory before retrying: {}".format(staging))
    os.makedirs(staging)
    for filename in required_files(dataset_name):
        shutil.copy2(os.path.join(source, filename), os.path.join(staging, filename))
    with open(os.path.join(staging, "SOURCE.json"), "w", encoding="utf-8") as handle:
        json.dump({
            "dataset": dataset_name,
            "official_drive_url": DATASET_SPECS[dataset_name]["download_url"],
            "copied_from": os.path.abspath(source),
            "original_required_files_unchanged": True,
        }, handle, indent=2, ensure_ascii=False)
    validate_dataset_dir(dataset_name, staging)
    os.replace(staging, destination)
    return destination


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_root", default="../downloads")
    parser.add_argument("--data_root", default="../data")
    args = parser.parse_args()
    source_root = os.path.abspath(args.source_root)
    data_root = os.path.abspath(args.data_root)
    os.makedirs(data_root, exist_ok=True)
    _extract_archives(source_root)
    for dataset_name in DATASET_SPECS:
        source = _find_valid_source(source_root, dataset_name)
        destination = _copy_dataset(source, data_root, dataset_name)
        print("Prepared {} from {} -> {}".format(
            dataset_name, source, destination))


if __name__ == "__main__":
    main()
