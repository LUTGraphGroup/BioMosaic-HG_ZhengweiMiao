"""Regenerate the deterministic BioMosaic-HG release inventory and hashes."""

import hashlib
import os


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXCLUDED_DIRECTORIES = {".git", ".venv", "__pycache__", "Logs_"}
# Locally downloaded experiment outputs at the project root are not release
# source files.  Dataset folders with the same names under data/ remain part
# of the release.
EXCLUDED_ROOT_DIRECTORIES = {"OpenBioLink", "PrimeKG", "BioKG"}
EXCLUDED_FILES = {"SHA256SUMS.txt", "RELEASE_INVENTORY.txt"}
EXCLUDED_SUFFIXES = {".log", ".pid", ".pyc"}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def release_files():
    output = []
    for directory, names, filenames in os.walk(ROOT):
        root_exclusions = (
            EXCLUDED_ROOT_DIRECTORIES if directory == ROOT else set())
        names[:] = sorted(
            name for name in names
            if name not in EXCLUDED_DIRECTORIES
            and name not in root_exclusions)
        for filename in sorted(filenames):
            path = os.path.join(directory, filename)
            relative = os.path.relpath(path, ROOT).replace(os.sep, "/")
            if relative in EXCLUDED_FILES:
                continue
            if os.path.splitext(filename)[1].lower() in EXCLUDED_SUFFIXES:
                continue
            output.append(relative)
    return sorted(output)


def main():
    files = release_files()
    inventory_path = os.path.join(ROOT, "RELEASE_INVENTORY.txt")
    manifest_path = os.path.join(ROOT, "SHA256SUMS.txt")
    with open(inventory_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(files) + "\n")
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as handle:
        for relative in files:
            path = os.path.join(ROOT, *relative.split("/"))
            handle.write("{}  {}\n".format(sha256(path), relative))
    print("Generated release manifest for {} files".format(len(files)))


if __name__ == "__main__":
    main()
