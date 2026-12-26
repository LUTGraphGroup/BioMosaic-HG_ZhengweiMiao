#!/usr/bin/env python3
"""Build real, row-aligned initial features for Paper3 datasets.

Resolution and encoding are separate, resumable stages.  Every final NPZ stores
the exact entity order and an observed_mask.  Missing rows are zeros and are
handled by the model's learned type-specific fallback vector.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

from semantic_sources import SemanticResolver, atomic_write_text, ordered_entities


DATASETS = ("OpenBioLink", "PrimeKG", "BioKG")
MEDIATOR = {
    "OpenBioLink": "phenotype",
    "PrimeKG": "phenotype",
    "BioKG": "pathway",
}
MODEL_BY_KIND = {
    "smiles": "unimol-tools==0.1.4:unimolv1(molecule,remove_hs=False)",
    "sequence": "facebook/esm2_t33_650M_UR50D",
    "text": "cambridgeltl/SapBERT-from-PubMedBERT-fulltext",
}
REVISION_BY_KIND = {
    "sequence": "08e4846e537177426273712802403f7ba8261b6c",
    "text": "090663c3ae57bf35ffe4d0d468a2a88d03051a4d",
}
DIM_BY_KIND = {"smiles": 512, "sequence": 1280, "text": 768}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        "Invalid JSON at {}:{}: {}".format(
                            path, line_number, exc)) from exc
    return rows


def l2_normalize(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    nonzero = norms[:, 0] > 0
    vectors[nonzero] /= norms[nonzero]
    return vectors


def choose_device(requested):
    if requested != "auto":
        return requested
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class PartialMatrix:
    def __init__(self, work_dir, rows, dimension, manifest_sha256, model_name):
        os.makedirs(work_dir, exist_ok=True)
        self.vector_path = os.path.join(work_dir, "vectors.partial.npy")
        self.done_path = os.path.join(work_dir, "done.partial.npy")
        self.meta_path = os.path.join(work_dir, "partial_meta.json")
        expected = {
            "rows": int(rows),
            "dimension": int(dimension),
            "manifest_sha256": manifest_sha256,
            "model": model_name,
        }
        valid = False
        if all(os.path.isfile(path) for path in (
                self.vector_path, self.done_path, self.meta_path)):
            try:
                with open(self.meta_path, "r", encoding="utf-8") as handle:
                    valid = json.load(handle) == expected
            except (OSError, json.JSONDecodeError):
                valid = False
        mode = "r+" if valid else "w+"
        self.vectors = np.lib.format.open_memmap(
            self.vector_path, mode=mode, dtype=np.float32,
            shape=(rows, dimension))
        self.done = np.lib.format.open_memmap(
            self.done_path, mode=mode, dtype=np.bool_, shape=(rows,))
        if not valid:
            self.vectors[:] = 0
            self.done[:] = False
            self.flush()
            atomic_write_text(
                self.meta_path, json.dumps(expected, indent=2) + "\n")

    def flush(self):
        self.vectors.flush()
        self.done.flush()


class SapBertEncoder:
    def __init__(self, device, batch_size):
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Text encoding needs torch and transformers; install "
                "requirements-features.txt") from exc
        self.torch = torch
        self.device = device
        self.batch_size = batch_size
        revision = REVISION_BY_KIND["text"]
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_BY_KIND["text"], revision=revision)
        model_kwargs = {"revision": revision}
        if str(device).startswith("cuda"):
            model_kwargs["torch_dtype"] = torch.float16
        self.model = AutoModel.from_pretrained(
            MODEL_BY_KIND["text"], **model_kwargs)
        self.model.eval().to(device)

    def encode(self, values):
        output = []
        torch = self.torch
        for start in range(0, len(values), self.batch_size):
            batch = values[start:start + self.batch_size]
            tokens = self.tokenizer(
                batch, padding=True, truncation=True, max_length=512,
                return_tensors="pt")
            tokens = {key: value.to(self.device) for key, value in tokens.items()}
            with torch.inference_mode():
                hidden = self.model(**tokens).last_hidden_state[:, 0, :]
            output.append(hidden.float().cpu().numpy())
        return np.concatenate(output, axis=0).astype(np.float32, copy=False)


class Esm2Encoder:
    def __init__(self, device, batch_size):
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Sequence encoding needs torch and transformers; install "
                "requirements-features.txt") from exc
        self.torch = torch
        self.device = device
        self.batch_size = batch_size
        revision = REVISION_BY_KIND["sequence"]
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_BY_KIND["sequence"], revision=revision)
        model_kwargs = {"revision": revision}
        if str(device).startswith("cuda"):
            model_kwargs["torch_dtype"] = torch.float16
        self.model = AutoModel.from_pretrained(
            MODEL_BY_KIND["sequence"], **model_kwargs)
        self.model.eval().to(device)

    def _encode_chunks(self, chunks):
        torch = self.torch
        output = []
        for start in range(0, len(chunks), self.batch_size):
            batch = chunks[start:start + self.batch_size]
            tokens = self.tokenizer(
                batch, padding=True, truncation=False, return_tensors="pt")
            tokens = {key: value.to(self.device) for key, value in tokens.items()}
            with torch.inference_mode():
                hidden = self.model(**tokens).last_hidden_state
            attention = tokens["attention_mask"].bool()
            residue_mask = attention.clone()
            residue_mask[:, 0] = False
            lengths = attention.sum(dim=1)
            residue_mask[
                torch.arange(len(batch), device=self.device), lengths - 1] = False
            weights = residue_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)
            output.append(pooled.float().cpu().numpy())
        return np.concatenate(output, axis=0).astype(np.float32, copy=False)

    def encode(self, sequences):
        chunks = []
        owners = []
        weights = []
        for owner, sequence in enumerate(sequences):
            clean = "".join(sequence.split()).upper()
            parts = [clean[i:i + 1000] for i in range(0, len(clean), 1000)] or ["X"]
            for part in parts:
                chunks.append(part)
                owners.append(owner)
                weights.append(len(part))
        chunk_vectors = self._encode_chunks(chunks)
        output = np.zeros((len(sequences), chunk_vectors.shape[1]), dtype=np.float32)
        total_weights = np.zeros(len(sequences), dtype=np.float32)
        for vector, owner, weight in zip(chunk_vectors, owners, weights):
            output[owner] += vector * weight
            total_weights[owner] += weight
        output /= np.maximum(total_weights[:, None], 1.0)
        return output


class UniMolEncoder:
    def __init__(self, device, batch_size):
        try:
            from unimol_tools import UniMolRepr
        except ImportError as exc:
            raise RuntimeError(
                "Molecule encoding needs unimol-tools; install "
                "requirements-features.txt") from exc
        self.batch_size = batch_size
        use_gpu = str(device).startswith("cuda")
        self.model = UniMolRepr(
            data_type="molecule", batch_size=batch_size, remove_hs=False,
            model_name="unimolv1", use_cuda=use_gpu)

    def encode(self, smiles):
        output = []
        for start in range(0, len(smiles), self.batch_size):
            batch = smiles[start:start + self.batch_size]
            result = self.model.get_repr(batch, return_atomic_reprs=False)
            if isinstance(result, dict):
                vectors = result.get("cls_repr")
                if vectors is None:
                    vectors = result.get("cls_reprs")
            else:
                vectors = result
            array = np.asarray(vectors, dtype=np.float32)
            if array.ndim != 2 or array.shape[0] != len(batch):
                raise ValueError(
                    "Unexpected Uni-Mol representation shape: {}".format(
                        array.shape))
            output.append(array)
        return np.concatenate(output, axis=0)


def build_encoder(kind, device, args):
    if kind == "text":
        return SapBertEncoder(device, args.text_batch_size)
    if kind == "sequence":
        return Esm2Encoder(device, args.protein_batch_size)
    if kind == "smiles":
        return UniMolEncoder(device, args.drug_batch_size)
    raise ValueError("Unsupported input kind: {}".format(kind))


def validate_manifest(dataset, entity_type, data_dir, records):
    mapping_type = entity_type
    mapping_path = os.path.join(data_dir, "{}_to_idx.json".format(mapping_type))
    expected_ids = ordered_entities(mapping_path)
    if len(records) != len(expected_ids):
        raise ValueError(
            "{} {} manifest has {} rows, expected {}".format(
                dataset, entity_type, len(records), len(expected_ids)))
    for row_idx, (record, entity_id) in enumerate(zip(records, expected_ids)):
        if record.get("row_idx") != row_idx or record.get("entity_id") != entity_id:
            raise ValueError(
                "{} {} row {} is not aligned with its JSON mapping".format(
                    dataset, entity_type, row_idx))
        if bool(record.get("observed")) != bool(record.get("value")):
            raise ValueError(
                "{} {} row {} has inconsistent observed/value fields".format(
                    dataset, entity_type, row_idx))
    return expected_ids


def encode_type(dataset, entity_type, data_root, cache_root, device, args):
    data_dir = os.path.join(os.path.abspath(data_root), dataset)
    manifest_path = os.path.join(
        data_dir, "semantic_inputs", entity_type + ".jsonl")
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(
            "Missing {}; run --stage resolve first".format(manifest_path))
    records = read_jsonl(manifest_path)
    entity_ids = validate_manifest(dataset, entity_type, data_dir, records)
    observed_kinds = sorted({
        row["input_kind"] for row in records if row["observed"]})
    if len(observed_kinds) != 1:
        raise ValueError(
            "{} {} must have exactly one observed input kind, got {}".format(
                dataset, entity_type, observed_kinds))
    kind = observed_kinds[0]
    expected_kind = (
        "smiles" if entity_type == "drug"
        else "sequence" if entity_type == "gene"
        else "text")
    if kind != expected_kind:
        raise ValueError(
            "{} {} uses {}, expected {}".format(
                dataset, entity_type, kind, expected_kind))

    dimension = DIM_BY_KIND[kind]
    model_name = MODEL_BY_KIND[kind]
    if kind in REVISION_BY_KIND:
        model_name = "{}@{}".format(model_name, REVISION_BY_KIND[kind])
    manifest_sha256 = sha256_file(manifest_path)
    work_dir = os.path.join(
        os.path.abspath(cache_root), "encoded", dataset, entity_type)
    partial = PartialMatrix(
        work_dir, len(records), dimension, manifest_sha256, model_name)
    observed_mask = np.asarray(
        [bool(row["observed"]) for row in records], dtype=np.bool_)
    missing_indices = np.flatnonzero(~observed_mask & ~partial.done)
    if len(missing_indices):
        partial.vectors[missing_indices] = 0
        partial.done[missing_indices] = True
        partial.flush()

    pending = np.flatnonzero(observed_mask & ~partial.done)
    if len(pending):
        encoder = build_encoder(kind, device, args)
        outer_batch = {
            "text": args.text_batch_size,
            "sequence": max(1, args.protein_batch_size),
            "smiles": args.drug_batch_size,
        }[kind]
        for start in range(0, len(pending), outer_batch):
            indices = pending[start:start + outer_batch]
            values = [records[int(index)]["value"] for index in indices]
            vectors = encoder.encode(values)
            if vectors.shape != (len(indices), dimension):
                raise ValueError(
                    "{} returned {}, expected ({}, {})".format(
                        model_name, vectors.shape, len(indices), dimension))
            if not np.isfinite(vectors).all():
                raise ValueError("{} produced non-finite values".format(model_name))
            partial.vectors[indices] = l2_normalize(
                vectors.astype(np.float32, copy=False))
            partial.done[indices] = True
            partial.flush()
            print(
                "[{}:{}] encoded {}/{} observed rows".format(
                    dataset, entity_type,
                    int(np.count_nonzero(partial.done & observed_mask)),
                    int(np.count_nonzero(observed_mask))),
                flush=True)
        del encoder
        try:
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
    if not partial.done.all():
        raise RuntimeError("Incomplete partial matrix for {} {}".format(
            dataset, entity_type))
    vectors = np.asarray(partial.vectors, dtype=np.float32).copy()
    vectors[~observed_mask] = 0
    if np.any(np.linalg.norm(vectors[observed_mask], axis=1) == 0):
        raise ValueError("Observed rows contain zero vectors")

    feature_path = os.path.join(data_dir, entity_type + "_features.npz")
    temporary_feature_path = feature_path + ".tmp.npz"
    np.savez_compressed(
        temporary_feature_path,
        vectors=vectors,
        row_idx=np.arange(len(records), dtype=np.int64),
        entity_id=np.asarray(entity_ids, dtype=np.str_),
        observed_mask=observed_mask,
        input_sha256=np.asarray(
            [row.get("input_sha256", "") for row in records], dtype=np.str_),
        source_model=np.asarray(model_name, dtype=np.str_),
        source_manifest_sha256=np.asarray(manifest_sha256, dtype=np.str_))
    os.replace(temporary_feature_path, feature_path)
    return {
        "entity_type": entity_type,
        "input_kind": kind,
        "model": model_name,
        "dimension": dimension,
        "total": len(records),
        "observed": int(observed_mask.sum()),
        "missing": int((~observed_mask).sum()),
        "coverage": float(observed_mask.mean()),
        "feature_file": os.path.basename(feature_path),
        "feature_sha256": sha256_file(feature_path),
        "manifest_sha256": manifest_sha256,
    }


def validate_feature_file(dataset, entity_type, data_root):
    data_dir = os.path.join(os.path.abspath(data_root), dataset)
    mapping_path = os.path.join(data_dir, entity_type + "_to_idx.json")
    feature_path = os.path.join(data_dir, entity_type + "_features.npz")
    entity_ids = ordered_entities(mapping_path)
    with np.load(feature_path, allow_pickle=False) as archive:
        required = {"vectors", "row_idx", "entity_id", "observed_mask"}
        if not required.issubset(archive.files):
            raise ValueError(
                "{} lacks {}".format(feature_path, sorted(required - set(archive.files))))
        vectors = np.asarray(archive["vectors"], dtype=np.float32)
        rows = np.asarray(archive["row_idx"], dtype=np.int64)
        ids = np.asarray(archive["entity_id"]).astype(str)
        observed = np.asarray(archive["observed_mask"], dtype=np.bool_)
        source_model = (
            str(np.asarray(archive["source_model"]).item())
            if "source_model" in archive.files else "")
        source_manifest_sha256 = (
            str(np.asarray(archive["source_manifest_sha256"]).item())
            if "source_manifest_sha256" in archive.files else "")
    expected_rows = np.arange(len(entity_ids), dtype=np.int64)
    if vectors.ndim != 2 or vectors.shape[0] != len(entity_ids):
        raise ValueError("Incorrect vector shape in {}".format(feature_path))
    if not np.array_equal(rows, expected_rows) or not np.array_equal(
            ids, np.asarray(entity_ids, dtype=str)):
        raise ValueError("Feature alignment failure in {}".format(feature_path))
    if observed.shape != (len(entity_ids),):
        raise ValueError("Incorrect observed_mask in {}".format(feature_path))
    norms = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(vectors).all() or np.any(norms[observed] == 0):
        raise ValueError("Invalid observed features in {}".format(feature_path))
    if np.any(norms[~observed] != 0):
        raise ValueError("Missing feature rows are nonzero in {}".format(feature_path))
    kind = (
        "smiles" if entity_type == "drug"
        else "sequence" if entity_type == "gene"
        else "text")
    feature_sha256 = sha256_file(feature_path)
    return {
        "entity_type": entity_type,
        "input_kind": kind,
        "model": source_model,
        "dimension": int(vectors.shape[1]),
        "total": len(entity_ids),
        "shape": list(vectors.shape),
        "observed": int(observed.sum()),
        "missing": int((~observed).sum()),
        "coverage": float(observed.mean()),
        "feature_file": os.path.basename(feature_path),
        "feature_sha256": feature_sha256,
        "manifest_sha256": source_manifest_sha256,
        "sha256": feature_sha256,
    }


def dataset_types(dataset):
    return ("drug", "disease", "gene", MEDIATOR[dataset])


def selected_dataset_types(dataset, requested):
    available = dataset_types(dataset)
    if requested == "all":
        return available
    if requested not in available:
        raise ValueError(
            "{} has no '{}' entity type; available types are {}".format(
                dataset, requested, available))
    return (requested,)


def mediator_edge_coverage_audit(dataset, data_root):
    """Measure how many auxiliary edges point to real mediator semantics.

    This reads only drug/disease-to-mediator relation tables.  It never reads
    drug-disease.csv, so the audit cannot leak DDA labels into feature building.
    """
    data_dir = os.path.join(os.path.abspath(data_root), dataset)
    mediator = MEDIATOR[dataset]
    feature_path = os.path.join(data_dir, mediator + "_features.npz")
    with np.load(feature_path, allow_pickle=False) as archive:
        observed_mask = np.asarray(archive["observed_mask"], dtype=np.bool_)

    relation_tables = {}
    mediator_column = mediator + "_idx"
    for entity_type in ("drug", "disease"):
        filename = "{}-{}.csv".format(entity_type, mediator)
        path = os.path.join(data_dir, filename)
        total = 0
        observed = 0
        with open(path, "r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if mediator_column not in (reader.fieldnames or []):
                raise ValueError(
                    "{} is missing {}".format(path, mediator_column))
            for line_number, row in enumerate(reader, 2):
                mediator_idx = int(row[mediator_column])
                if not 0 <= mediator_idx < len(observed_mask):
                    raise ValueError(
                        "{}:{} has out-of-range {}={}".format(
                            path, line_number, mediator_column, mediator_idx))
                total += 1
                observed += int(observed_mask[mediator_idx])
        relation_tables[filename] = {
            "total_edges": total,
            "observed_semantic_edges": observed,
            "missing_semantic_edges": total - observed,
            "coverage": observed / total if total else 1.0,
        }
    return {
        "mediator_type": mediator,
        "drug_disease_labels_used": False,
        "relation_tables": relation_tables,
    }


def enforce_biokg_pathway_coverage(type_audits, edge_audit, args):
    if (args.allow_low_biokg_pathway_coverage
            or args.max_entities > 0):
        return
    by_type = {item["entity_type"]: item for item in type_audits}
    node_coverage = float(by_type["pathway"]["coverage"])
    disease_edge_coverage = float(
        edge_audit["relation_tables"]["disease-pathway.csv"]["coverage"])
    failures = []
    if node_coverage < args.minimum_biokg_pathway_node_coverage:
        failures.append(
            "pathway node coverage {:.2%} < {:.2%}".format(
                node_coverage, args.minimum_biokg_pathway_node_coverage))
    if disease_edge_coverage < args.minimum_biokg_disease_pathway_edge_coverage:
        failures.append(
            "disease-pathway edge coverage {:.2%} < {:.2%}".format(
                disease_edge_coverage,
                args.minimum_biokg_disease_pathway_edge_coverage))
    if failures:
        raise RuntimeError(
            "BioKG semantic coverage guard failed: {}. Do not train with "
            "fallback-dominated pathway features; inspect "
            "data/BioKG/semantic_inputs/RESOLUTION_AUDIT.json.".format(
                "; ".join(failures)))


def write_feature_audit(dataset, data_root, type_audits):
    data_dir = os.path.join(os.path.abspath(data_root), dataset)
    edge_audit = mediator_edge_coverage_audit(dataset, data_root)
    audit = {
        "schema_version": 2,
        "dataset": dataset,
        "generated_utc": utc_now(),
        "no_label_leakage": True,
        "drug_disease_labels_used": False,
        "raw_features_frozen_by_default": True,
        "missing_policy": "zero row + observed_mask + learned type fallback",
        "type_specific_projection": True,
        "types": {item["entity_type"]: item for item in type_audits},
        "mediator_relation_feature_coverage": edge_audit,
    }
    path = os.path.join(data_dir, "SEMANTIC_FEATURE_AUDIT.json")
    atomic_write_text(path, json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    return path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Resolve and encode real Paper3 biochemical semantic features")
    parser.add_argument(
        "--stage", choices=("resolve", "encode", "all", "validate"),
        default="all")
    parser.add_argument(
        "--dataset", choices=DATASETS + ("all",), default="all")
    parser.add_argument(
        "--entity_type",
        choices=("all", "drug", "disease", "gene", "phenotype", "pathway"),
        default="all",
        help="resolve/encode one type without rebuilding unaffected features")
    parser.add_argument("--data_root", default="../data")
    parser.add_argument("--cache_root", default="../feature_cache")
    parser.add_argument("--overrides", default=None,
                        help="optional audited TSV overrides")
    parser.add_argument("--offline", action="store_true",
                        help="use cached source responses only")
    parser.add_argument(
        "--max_entities", type=int, default=0,
        help="debug limit per entity type; 0 resolves every row")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--drug_batch_size", type=int, default=32)
    parser.add_argument("--text_batch_size", type=int, default=64)
    parser.add_argument("--protein_batch_size", type=int, default=2)
    parser.add_argument(
        "--minimum_biokg_pathway_node_coverage", type=float, default=0.95)
    parser.add_argument(
        "--minimum_biokg_disease_pathway_edge_coverage",
        type=float, default=0.95)
    parser.add_argument(
        "--allow_low_biokg_pathway_coverage", action="store_true",
        help="debug escape hatch; never use for a reported BioKG run")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    datasets = DATASETS if args.dataset == "all" else (args.dataset,)
    device = choose_device(args.device)
    for dataset in datasets:
        selected_types = selected_dataset_types(dataset, args.entity_type)
        if args.stage in ("resolve", "all"):
            print("[{}] resolving authoritative source inputs".format(dataset), flush=True)
            resolver = SemanticResolver(
                dataset=dataset,
                data_root=args.data_root,
                cache_root=args.cache_root,
                overrides=args.overrides,
                offline=args.offline,
                max_entities=args.max_entities)
            resolver.resolve(entity_types=selected_types)
        if args.stage in ("encode", "all"):
            print("[{}] encoding on {}".format(dataset, device), flush=True)
            audits = [
                (encode_type(
                    dataset, entity_type, args.data_root, args.cache_root,
                    device, args)
                 if entity_type in selected_types
                 else validate_feature_file(
                    dataset, entity_type, args.data_root))
                for entity_type in dataset_types(dataset)
            ]
            audit_path = write_feature_audit(dataset, args.data_root, audits)
            if dataset == "BioKG":
                enforce_biokg_pathway_coverage(
                    audits,
                    mediator_edge_coverage_audit(dataset, args.data_root),
                    args)
            print("[{}] wrote {}".format(dataset, audit_path), flush=True)
        if args.stage == "validate":
            audits = [
                validate_feature_file(dataset, entity_type, args.data_root)
                for entity_type in dataset_types(dataset)
            ]
            edge_audit = mediator_edge_coverage_audit(dataset, args.data_root)
            if dataset == "BioKG":
                enforce_biokg_pathway_coverage(audits, edge_audit, args)
            print(json.dumps({
                dataset: {
                    "types": audits,
                    "mediator_relation_feature_coverage": edge_audit,
                }
            }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
