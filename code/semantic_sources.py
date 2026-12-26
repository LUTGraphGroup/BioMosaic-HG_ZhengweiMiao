"""Resolve Paper3 entity IDs to auditable biochemical/biomedical inputs.

This module deliberately never reads drug-disease.csv or any other model edge
table.  It only uses entity mappings and independent public biomedical sources.
Missing mappings remain missing; callers must not invent semantic values.
"""

from __future__ import annotations

import csv
import hashlib
import html
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone


USER_AGENT = "ProGene-TraNce-Semantic/1.0 (academic feature preparation)"
PUBCHEM_PROPERTY = "ConnectivitySMILES,Title"
PUBCHEM_ROOT = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
UNIPROT_ROOT = "https://rest.uniprot.org"
DOID_OBO = "https://purl.obolibrary.org/obo/doid.obo"
HPO_OBO = "https://purl.obolibrary.org/obo/hp.obo"
MESH_ROOT = "https://id.nlm.nih.gov/mesh"
SMPDB_ROOT = "https://smpdb.ca/view"
KEGG_REST_ROOT = "https://rest.kegg.jp"
KEGG_ENTRY_ROOT = "https://www.kegg.jp/entry"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_text(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def atomic_write_text(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8", newline="") as handle:
        handle.write(text)
    os.replace(temporary, path)


def load_index_mapping(path):
    with open(path, "r", encoding="utf-8") as handle:
        mapping = json.load(handle)
    expected = list(range(len(mapping)))
    if sorted(mapping.values()) != expected:
        raise ValueError("Non-contiguous mapping: {}".format(path))
    return mapping


def ordered_entities(path):
    mapping = load_index_mapping(path)
    return [key for key, _ in sorted(mapping.items(), key=lambda item: item[1])]


def normalize_space(value):
    return re.sub(r"\s+", " ", value or "").strip()


def source_record(row_idx, entity_id, entity_type, input_kind="", value="",
                  source="", source_id="", source_url="", reason=""):
    value = normalize_space(value) if input_kind == "text" else (value or "").strip()
    observed = bool(value)
    return {
        "row_idx": int(row_idx),
        "entity_id": entity_id,
        "entity_type": entity_type,
        "input_kind": input_kind if observed else "",
        "value": value if observed else "",
        "source": source if observed else "",
        "source_id": source_id if observed else "",
        "source_url": source_url if observed else "",
        "observed": observed,
        "reason": "" if observed else (reason or "unresolved"),
        "input_sha256": sha256_text(value) if observed else "",
    }


class CachedHttp:
    """Small retrying HTTP client with an on-disk, content-addressed cache."""

    def __init__(self, cache_root, offline=False):
        self.cache_root = os.path.abspath(cache_root)
        self.offline = offline
        self.last_request = defaultdict(float)

    def get(self, url, namespace, key, delay=0.0, timeout=180,
            acceptable=(200,), max_attempts=5, fail_soft=False):
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        cache_path = os.path.join(self.cache_root, "raw", namespace, digest + ".txt")
        if os.path.isfile(cache_path):
            with open(cache_path, "r", encoding="utf-8") as handle:
                return handle.read()
        if self.offline:
            return None

        elapsed = time.monotonic() - self.last_request[namespace]
        if elapsed < delay:
            time.sleep(delay - elapsed)
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        last_error = None
        for attempt in range(max_attempts):
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    status = getattr(response, "status", 200)
                    if status not in acceptable:
                        raise RuntimeError("HTTP {} for {}".format(status, url))
                    raw = response.read()
                    charset = response.headers.get_content_charset() or "utf-8"
                    text = raw.decode(charset, errors="replace")
                self.last_request[namespace] = time.monotonic()
                atomic_write_text(cache_path, text)
                return text
            except urllib.error.HTTPError as exc:
                self.last_request[namespace] = time.monotonic()
                if exc.code in (400, 404):
                    atomic_write_text(cache_path, "")
                    return ""
                last_error = exc
            except (urllib.error.URLError, TimeoutError, RuntimeError, OSError) as exc:
                self.last_request[namespace] = time.monotonic()
                last_error = exc
            if attempt + 1 < max_attempts:
                time.sleep(min(30, 2 ** attempt))
        if fail_soft:
            print(
                "[semantic source warning] leaving {}:{} unresolved after "
                "{} attempts: {}".format(
                    namespace, key, max_attempts, last_error),
                flush=True)
            # Transient failures such as HTTP 5xx and timeouts must not be
            # cached as empty content. A later repair run can therefore retry
            # exactly the unresolved entries while reusing every success.
            return None
        raise RuntimeError("Unable to retrieve {}: {}".format(url, last_error))


def parse_obo(text):
    terms = {}
    block = None
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if line == "[Term]":
            if block and block.get("id") and not block.get("is_obsolete"):
                terms[block["id"]] = block
            block = {}
            continue
        if line.startswith("["):
            if block and block.get("id") and not block.get("is_obsolete"):
                terms[block["id"]] = block
            block = None
            continue
        if block is None or not line or line.startswith("!") or ": " not in line:
            continue
        key, value = line.split(": ", 1)
        if key in ("id", "name"):
            block[key] = value
        elif key == "def":
            matched = re.match(r'^"(.*)"\s+\[', value)
            block["definition"] = (matched.group(1) if matched else value).replace(
                r'\"', '"')
        elif key == "is_obsolete" and value.lower() == "true":
            block["is_obsolete"] = True
    if block and block.get("id") and not block.get("is_obsolete"):
        terms[block["id"]] = block
    return terms


def parse_uniprot_tsv(text):
    if not text or not text.strip():
        return []
    rows = []
    reader = csv.DictReader(text.splitlines(), delimiter="\t")
    for row in reader:
        accession = row.get("Entry") or row.get("Accessions") or ""
        sequence = (row.get("Sequence") or "").replace(" ", "").strip()
        if accession and sequence:
            rows.append({
                "accession": accession,
                "sequence": sequence,
                "gene_primary": row.get("Gene Names (primary)", "").strip(),
                "gene_synonyms": row.get("Gene Names (synonym)", "").strip(),
                "gene_ids": row.get("GeneID", "").strip(),
                "protein_name": row.get("Protein names", "").strip(),
                "organism_id": row.get("Organism (ID)", "").strip(),
            })
    return rows


def extract_rdf_value(value):
    if isinstance(value, dict):
        return value.get("@value", "")
    if isinstance(value, list):
        return " ".join(filter(None, (extract_rdf_value(item) for item in value)))
    return str(value or "")


def parse_smpdb_page(page):
    if not page:
        return ""
    heading = re.search(
        r'<h4\s+id="des_head"[^>]*>(.*?)</h4>', page,
        flags=re.IGNORECASE | re.DOTALL)
    description = re.search(
        r'<div\s+class="sidebar_small_text"[^>]*>(.*?)</div>', page,
        flags=re.IGNORECASE | re.DOTALL)
    parts = []
    for match in (heading, description):
        if match:
            clean = re.sub(r"<[^>]+>", " ", match.group(1))
            parts.append(normalize_space(html.unescape(clean)))
    return normalize_space(". ".join(filter(None, parts)))


def parse_kegg_pathway(entry):
    """Convert one KEGG flat-file PATHWAY entry into biomedical text.

    The feature text deliberately excludes the large GENE/DRUG/COMPOUND blocks.
    Those blocks can dominate a transformer's token budget and would duplicate
    graph relations already represented elsewhere in the model.  NAME,
    DESCRIPTION, CLASS and MODULE retain the pathway's biological meaning.
    """
    if not entry:
        return ""
    fields = defaultdict(list)
    current_key = ""
    for raw_line in entry.splitlines():
        if raw_line.strip() == "///":
            break
        key = raw_line[:12].strip()
        value = normalize_space(raw_line[12:])
        if key:
            current_key = key
        if current_key and value:
            fields[current_key].append(value)

    parts = []
    for key in ("NAME", "DESCRIPTION", "CLASS"):
        parts.extend(fields.get(key, []))
    for module in fields.get("MODULE", []):
        parts.append(re.sub(r"^\S+\s+", "", module))

    # Preserve source order while preventing repeated NAME/CLASS fragments.
    unique_parts = []
    seen = set()
    for part in parts:
        normalized = normalize_space(part).rstrip(";")
        marker = normalized.casefold()
        if normalized and marker not in seen:
            unique_parts.append(normalized)
            seen.add(marker)
    return normalize_space(". ".join(unique_parts))


def classify_biokg_pathway_id(entity_id):
    """Return the authoritative source and canonical ID for a BioKG pathway."""
    value = (entity_id or "").strip()
    if re.fullmatch(r"SMP\d+", value, flags=re.IGNORECASE):
        return "smpdb", value.upper()
    matched = re.fullmatch(r"(?:hsa|map)(\d{5})", value, flags=re.IGNORECASE)
    if matched:
        # hsaNNNNN and mapNNNNN describe the same pathway map at different
        # levels.  Resolving both through mapNNNNN gives them identical initial
        # semantics while leaving the original BioKG nodes and edges untouched.
        return "kegg", "map{}".format(matched.group(1))
    return "unsupported", value


class SemanticResolver:
    """Resolve one installed Paper3 dataset into row-aligned JSONL inputs."""

    MEDIATOR = {
        "OpenBioLink": "phenotype",
        "PrimeKG": "phenotype",
        "BioKG": "pathway",
    }

    def __init__(self, dataset, data_root, cache_root, overrides=None,
                 offline=False, max_entities=0):
        if dataset not in self.MEDIATOR:
            raise ValueError("Unsupported dataset: {}".format(dataset))
        self.dataset = dataset
        self.data_root = os.path.abspath(data_root)
        self.data_dir = os.path.join(self.data_root, dataset)
        self.cache_root = os.path.abspath(cache_root)
        self.http = CachedHttp(self.cache_root, offline=offline)
        self.offline = offline
        self.max_entities = int(max_entities)
        self.overrides = self._load_overrides(overrides)
        self.entities = {}
        for entity_type in ("drug", "disease", "gene", self.MEDIATOR[dataset]):
            mapping_path = os.path.join(
                self.data_dir, "{}_to_idx.json".format(entity_type))
            self.entities[entity_type] = ordered_entities(mapping_path)

    def _load_overrides(self, path):
        output = {}
        if not path:
            return output
        with open(path, "r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                if row.get("dataset") not in ("", self.dataset):
                    continue
                key = (row.get("entity_type", ""), row.get("entity_id", ""))
                if all(key) and row.get("value", "").strip():
                    output[key] = row
        return output

    def _is_limited(self, row_idx):
        return self.max_entities > 0 and row_idx >= self.max_entities

    def _progress(self, label, completed, total, every=100):
        if completed == total or completed % every == 0:
            print(
                "[{}:{}] resolved {}/{}".format(
                    self.dataset, label, completed, total),
                flush=True)

    def _override(self, row_idx, entity_type, entity_id):
        row = self.overrides.get((entity_type, entity_id))
        if not row:
            return None
        return source_record(
            row_idx, entity_id, entity_type,
            input_kind=row.get("input_kind", "text"),
            value=row.get("value", ""),
            source=row.get("source", "user-audited override"),
            source_id=row.get("source_id", entity_id),
            source_url=row.get("source_url", ""))

    def _empty(self, row_idx, entity_type, entity_id, reason="unresolved"):
        return source_record(
            row_idx, entity_id, entity_type, reason=reason)

    def resolve(self, entity_types=None):
        requested = tuple(entity_types or (
            "drug", "disease", "gene", self.MEDIATOR[self.dataset]))
        allowed = {"drug", "disease", "gene", self.MEDIATOR[self.dataset]}
        unknown = set(requested) - allowed
        if unknown:
            raise ValueError(
                "Unsupported {} entity types: {}".format(
                    self.dataset, sorted(unknown)))
        results = {}
        mediator = self.MEDIATOR[self.dataset]
        for entity_type in requested:
            if entity_type == "drug":
                results[entity_type] = self._resolve_drugs()
            elif entity_type == "gene":
                results[entity_type] = self._resolve_genes()
            elif entity_type == "disease":
                results[entity_type] = self._resolve_diseases()
            elif entity_type == mediator:
                results[entity_type] = self._resolve_mediator(mediator)
        self._write_results(results)
        return results

    def _resolve_drugs(self):
        entities = self.entities["drug"]
        records = [None] * len(entities)
        pending = []
        for row_idx, entity_id in enumerate(entities):
            override = self._override(row_idx, "drug", entity_id)
            if override:
                records[row_idx] = override
            elif self._is_limited(row_idx):
                records[row_idx] = self._empty(
                    row_idx, "drug", entity_id, "limited_by_max_entities")
            else:
                pending.append((row_idx, entity_id))

        if not pending:
            return records

        if self.dataset == "OpenBioLink":
            for start in range(0, len(pending), 100):
                group = pending[start:start + 100]
                cids = [entity_id.rsplit(":", 1)[-1] for _, entity_id in group]
                url = "{}/compound/cid/{}/property/{}/JSON".format(
                    PUBCHEM_ROOT, ",".join(cids), PUBCHEM_PROPERTY)
                payload = self.http.get(
                    url, "pubchem_cid", ",".join(cids), delay=0.23)
                properties = {}
                if payload:
                    try:
                        for item in json.loads(payload)["PropertyTable"]["Properties"]:
                            properties[str(item["CID"])] = item
                    except (KeyError, TypeError, json.JSONDecodeError):
                        properties = {}
                for row_idx, entity_id in group:
                    cid = entity_id.rsplit(":", 1)[-1]
                    item = properties.get(cid, {})
                    smiles = item.get("ConnectivitySMILES", "")
                    records[row_idx] = source_record(
                        row_idx, entity_id, "drug", "smiles", smiles,
                        "PubChem PUG REST", "CID:{}".format(cid),
                        "https://pubchem.ncbi.nlm.nih.gov/compound/{}".format(cid),
                        "pubchem_structure_not_found")
                self._progress(
                    "drug/PubChem", min(start + len(group), len(pending)),
                    len(pending), every=100)
        else:
            for position, (row_idx, entity_id) in enumerate(pending, 1):
                query = entity_id
                encoded = urllib.parse.quote(query, safe="")
                url = "{}/compound/name/{}/property/{}/JSON".format(
                    PUBCHEM_ROOT, encoded, PUBCHEM_PROPERTY)
                payload = self.http.get(
                    url, "pubchem_name", "{}:{}".format(self.dataset, query),
                    delay=0.23)
                item = {}
                if payload:
                    try:
                        item = json.loads(payload)["PropertyTable"]["Properties"][0]
                    except (KeyError, IndexError, TypeError, json.JSONDecodeError):
                        item = {}
                cid = str(item.get("CID", ""))
                records[row_idx] = source_record(
                    row_idx, entity_id, "drug", "smiles",
                    item.get("ConnectivitySMILES", ""), "PubChem PUG REST",
                    "CID:{}".format(cid) if cid else "",
                    "https://pubchem.ncbi.nlm.nih.gov/compound/{}".format(cid)
                    if cid else "", "pubchem_structure_not_found")
                if records[row_idx]["observed"]:
                    records[row_idx]["query"] = query
                    records[row_idx]["resolved_title"] = item.get("Title", "")
                self._progress(
                    "drug/PubChem", position, len(pending), every=50)
        return records

    def _human_uniprot_rows(self):
        fields = (
            "accession,gene_primary,gene_synonym,xref_geneid,sequence,"
            "protein_name,organism_id")
        query = urllib.parse.quote("(reviewed:true AND organism_id:9606)")
        url = (
            "{}/uniprotkb/stream?compressed=false&format=tsv&query={}"
            "&fields={}").format(UNIPROT_ROOT, query, fields)
        payload = self.http.get(
            url, "uniprot", "reviewed_human_9606_{}".format(fields),
            delay=0.1, timeout=600)
        return parse_uniprot_tsv(payload)

    def _biokg_uniprot_rows(self, accessions):
        output = {}
        fields = "accession,sequence,protein_name,organism_id"
        for start in range(0, len(accessions), 40):
            group = accessions[start:start + 40]
            query = " OR ".join("accession:{}".format(item) for item in group)
            encoded_query = urllib.parse.quote("({})".format(query))
            url = (
                "{}/uniprotkb/search?format=tsv&size=500&query={}"
                "&fields={}").format(UNIPROT_ROOT, encoded_query, fields)
            payload = self.http.get(
                url, "uniprot_accessions", ",".join(group),
                delay=0.1, timeout=300)
            for row in parse_uniprot_tsv(payload):
                output[row["accession"]] = row
            self._progress(
                "gene/UniProt", min(start + len(group), len(accessions)),
                len(accessions), every=200)
        return output

    @staticmethod
    def _prefer_longest(index, key, row):
        previous = index.get(key)
        if previous is None or len(row["sequence"]) > len(previous["sequence"]):
            index[key] = row

    def _resolve_genes(self):
        entities = self.entities["gene"]
        records = [None] * len(entities)
        pending = []
        for row_idx, entity_id in enumerate(entities):
            override = self._override(row_idx, "gene", entity_id)
            if override:
                records[row_idx] = override
            elif self._is_limited(row_idx):
                records[row_idx] = self._empty(
                    row_idx, "gene", entity_id, "limited_by_max_entities")
            else:
                pending.append((row_idx, entity_id))

        if not pending:
            return records

        if self.dataset == "BioKG":
            by_accession = self._biokg_uniprot_rows(
                [entity_id for _, entity_id in pending])
            for position, (row_idx, entity_id) in enumerate(pending, 1):
                row = by_accession.get(entity_id)
                records[row_idx] = source_record(
                    row_idx, entity_id, "gene", "sequence",
                    row["sequence"] if row else "", "UniProtKB REST",
                    row["accession"] if row else "",
                    "https://www.uniprot.org/uniprotkb/entry/{}".format(
                    row["accession"]) if row else "",
                    "uniprot_sequence_not_found")
                self._progress(
                    "gene/UniProt-map", position, len(pending), every=1000)
            return records

        rows = self._human_uniprot_rows()
        primary = {}
        synonym = {}
        gene_id = {}
        for row in rows:
            for item in filter(None, re.split(r"[;\s]+", row["gene_ids"])):
                self._prefer_longest(gene_id, item, row)
            for item in filter(None, row["gene_primary"].split()):
                self._prefer_longest(primary, item.upper(), row)
            for item in filter(None, row["gene_synonyms"].split()):
                self._prefer_longest(synonym, item.upper(), row)

        for position, (row_idx, entity_id) in enumerate(pending, 1):
            if self.dataset == "OpenBioLink":
                lookup = entity_id.rsplit(":", 1)[-1]
                row = gene_id.get(lookup)
                match_kind = "NCBI GeneID"
            else:
                lookup = entity_id.upper()
                row = primary.get(lookup) or synonym.get(lookup)
                match_kind = "primary gene symbol" if lookup in primary else "gene synonym"
            records[row_idx] = source_record(
                row_idx, entity_id, "gene", "sequence",
                row["sequence"] if row else "", "UniProtKB reviewed human proteome",
                row["accession"] if row else "",
                "https://www.uniprot.org/uniprotkb/entry/{}".format(
                    row["accession"]) if row else "",
                "uniprot_sequence_not_found")
            if row:
                records[row_idx]["match_kind"] = match_kind
            self._progress(
                "gene/UniProt-map", position, len(pending), every=1000)
        return records

    def _resolve_diseases(self):
        entities = self.entities["disease"]
        if self.dataset == "PrimeKG":
            return [
                self._override(i, "disease", entity_id) or source_record(
                    i, entity_id, "disease", "text", entity_id,
                    "PrimeKG entity label", entity_id,
                    "https://github.com/mims-harvard/PrimeKG")
                if not self._is_limited(i) else self._empty(
                    i, "disease", entity_id, "limited_by_max_entities")
                for i, entity_id in enumerate(entities)
            ]
        if self.dataset == "OpenBioLink":
            payload = self.http.get(
                DOID_OBO, "ontology", "doid.obo", delay=0.1, timeout=300)
            terms = parse_obo(payload)
            output = []
            for i, entity_id in enumerate(entities):
                override = self._override(i, "disease", entity_id)
                term = terms.get(entity_id)
                text = ""
                if term:
                    text = ". ".join(filter(None, (
                        term.get("name", ""), term.get("definition", ""))))
                output.append(override or (
                    self._empty(i, "disease", entity_id, "limited_by_max_entities")
                    if self._is_limited(i) else source_record(
                        i, entity_id, "disease", "text", text,
                        "Human Disease Ontology", entity_id, DOID_OBO,
                        "doid_term_not_found")))
            return output

        output = []
        for i, entity_id in enumerate(entities):
            override = self._override(i, "disease", entity_id)
            if override:
                output.append(override)
                continue
            if self._is_limited(i):
                output.append(self._empty(
                    i, "disease", entity_id, "limited_by_max_entities"))
                continue
            url = "{}/{}.json".format(MESH_ROOT, urllib.parse.quote(entity_id))
            payload = self.http.get(
                url, "mesh", entity_id, delay=0.1, timeout=60)
            item = {}
            if payload:
                try:
                    item = json.loads(payload)
                except json.JSONDecodeError:
                    item = {}
            label = extract_rdf_value(item.get("label", ""))
            note = extract_rdf_value(item.get("note", ""))
            text = ". ".join(filter(None, (label, note)))
            output.append(source_record(
                i, entity_id, "disease", "text", text,
                "NLM Medical Subject Headings", entity_id, url,
                "mesh_term_not_found"))
            self._progress(
                "disease/MeSH", i + 1, len(entities), every=100)
        return output

    def _resolve_mediator(self, mediator):
        entities = self.entities[mediator]
        if self.dataset == "PrimeKG":
            return [
                self._override(i, mediator, entity_id) or source_record(
                    i, entity_id, mediator, "text", entity_id,
                    "PrimeKG entity label", entity_id,
                    "https://github.com/mims-harvard/PrimeKG")
                if not self._is_limited(i) else self._empty(
                    i, mediator, entity_id, "limited_by_max_entities")
                for i, entity_id in enumerate(entities)
            ]
        if self.dataset == "OpenBioLink":
            payload = self.http.get(
                HPO_OBO, "ontology", "hp.obo", delay=0.1, timeout=300)
            terms = parse_obo(payload)
            output = []
            for i, entity_id in enumerate(entities):
                override = self._override(i, mediator, entity_id)
                term = terms.get(entity_id)
                text = ""
                if term:
                    text = ". ".join(filter(None, (
                        term.get("name", ""), term.get("definition", ""))))
                output.append(override or (
                    self._empty(i, mediator, entity_id, "limited_by_max_entities")
                    if self._is_limited(i) else source_record(
                        i, entity_id, mediator, "text", text,
                        "Human Phenotype Ontology", entity_id, HPO_OBO,
                        "hpo_term_not_found")))
            return output

        output = []
        for i, entity_id in enumerate(entities):
            override = self._override(i, mediator, entity_id)
            if override:
                output.append(override)
                continue
            if self._is_limited(i):
                output.append(self._empty(
                    i, mediator, entity_id, "limited_by_max_entities"))
                continue
            source_kind, canonical_id = classify_biokg_pathway_id(entity_id)
            if source_kind == "smpdb":
                url = "{}/{}".format(
                    SMPDB_ROOT, urllib.parse.quote(canonical_id))
                payload = self.http.get(
                    url, "smpdb", canonical_id, delay=0.5, timeout=60,
                    max_attempts=3, fail_soft=True)
                record = source_record(
                    i, entity_id, mediator, "text", parse_smpdb_page(payload),
                    "Small Molecule Pathway Database", canonical_id, url,
                    "smpdb_pathway_not_found")
            elif source_kind == "kegg":
                url = "{}/get/{}".format(
                    KEGG_REST_ROOT, urllib.parse.quote(canonical_id))
                payload = self.http.get(
                    url, "kegg_pathway", canonical_id,
                    delay=0.34, timeout=60,
                    max_attempts=3, fail_soft=True)
                resolved_id = canonical_id
                text = parse_kegg_pathway(payload)
                # A defensive fallback for an organism-specific entry whose
                # reference map is temporarily unavailable.
                if not text and entity_id.lower().startswith("hsa"):
                    resolved_id = entity_id.lower()
                    url = "{}/get/{}".format(
                        KEGG_REST_ROOT, urllib.parse.quote(resolved_id))
                    payload = self.http.get(
                        url, "kegg_pathway", resolved_id,
                        delay=0.34, timeout=60,
                        max_attempts=3, fail_soft=True)
                    text = parse_kegg_pathway(payload)
                record = source_record(
                    i, entity_id, mediator, "text", text,
                    "KEGG PATHWAY REST", resolved_id,
                    "{}/{}".format(KEGG_ENTRY_ROOT, resolved_id),
                    "kegg_pathway_not_found")
            else:
                record = self._empty(
                    i, mediator, entity_id,
                    "unsupported_biokg_pathway_identifier")

            record["original_pathway_id"] = entity_id
            record["canonical_pathway_id"] = canonical_id
            record["pathway_source_namespace"] = source_kind
            output.append(record)
            self._progress(
                "pathway/mixed", i + 1, len(entities), every=10)
        return output

    def _write_results(self, results):
        output_dir = os.path.join(self.data_dir, "semantic_inputs")
        os.makedirs(output_dir, exist_ok=True)
        audit_path = os.path.join(output_dir, "RESOLUTION_AUDIT.json")
        audit_types = {}
        if os.path.isfile(audit_path):
            try:
                with open(audit_path, "r", encoding="utf-8") as handle:
                    previous_audit = json.load(handle)
                if previous_audit.get("dataset") == self.dataset:
                    audit_types.update(previous_audit.get("types", {}))
            except (OSError, TypeError, json.JSONDecodeError):
                pass
        for entity_type, records in results.items():
            lines = [json.dumps(row, ensure_ascii=False) for row in records]
            manifest_path = os.path.join(output_dir, entity_type + ".jsonl")
            atomic_write_text(manifest_path, "\n".join(lines) + "\n")
            sources = Counter(row["source"] or row["reason"] for row in records)
            observed = sum(bool(row["observed"]) for row in records)
            audit_types[entity_type] = {
                "total": len(records),
                "observed": observed,
                "missing": len(records) - observed,
                "coverage": observed / len(records),
                "source_or_reason_counts": dict(sorted(sources.items())),
                "manifest": os.path.relpath(manifest_path, self.data_dir),
                "manifest_sha256": sha256_text("\n".join(lines) + "\n"),
            }
        audit = {
            "schema_version": 1,
            "dataset": self.dataset,
            "generated_utc": utc_now(),
            "no_label_leakage": True,
            "edge_tables_read": [],
            "entity_mapping_files_only": True,
            "offline": self.offline,
            "max_entities_per_type": self.max_entities,
            "resolved_entity_types_this_run": sorted(results),
            "types": audit_types,
            "source_endpoints": {
                "PubChem": PUBCHEM_ROOT,
                "UniProtKB": UNIPROT_ROOT,
                "DiseaseOntology": DOID_OBO,
                "HumanPhenotypeOntology": HPO_OBO,
                "MeSH": MESH_ROOT,
                "SMPDB": SMPDB_ROOT,
                "KEGG_PATHWAY_REST": KEGG_REST_ROOT,
            },
        }
        if self.dataset == "BioKG":
            audit["biokg_pathway_semantic_policy"] = {
                "routing": {
                    "SMP*": "SMPDB",
                    "hsaNNNNN": "KEGG PATHWAY REST via canonical mapNNNNN",
                    "mapNNNNN": "KEGG PATHWAY REST",
                },
                "canonicalization": (
                    "hsaNNNNN and mapNNNNN share canonical mapNNNNN text"),
                "graph_nodes_changed": False,
                "graph_edges_changed": False,
                "drug_disease_labels_used": False,
            }
        atomic_write_text(
            audit_path, json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
