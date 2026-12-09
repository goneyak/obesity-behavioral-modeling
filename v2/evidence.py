"""P3 evidence registry and legacy structural-corpus contract.

No candidate document can be ingested by this module. Only the exact
historical tracked text can produce engineering-only passages.
"""
from __future__ import annotations

from datetime import date
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from scripts.rag_retrieval import build_corpus
from scripts.generation_audit import digest

ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = ROOT / "v2/evidence/source_registry.json"
LEGACY_ID = "legacy-secondary"
LEGACY_PATH = "data/guidelines/obesity_management_guidelines.txt"
LEGACY_BLOB = "9d0a1ad5676446535540dcbd63f934837cceba29"
IDENTIFIER = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")
KINDS = {"secondary_unverified", "clinical_guideline", "public_health_guideline", "public_health_fact_sheet"}
RIGHTS = {"unverified", "permission_required_review", "license_conditions_review", "document_license_pending"}
KEYS = {"id", "title", "publisher", "kind", "version", "url", "publication_date", "last_updated", "scope", "rights", "status"}
CONTEXT_KEYS = ("age_scope", "comorbidities", "medications", "pregnancy",
                "eating_disorder_history", "activity_limitation", "preferences_specified")


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _url(value):
    if not _text(value):
        return False
    parsed = urlsplit(value)
    return parsed.scheme == "https" and bool(parsed.hostname) and not parsed.username and not parsed.password


def _date(value):
    if not isinstance(value, str):
        raise ValueError("Expected ISO date")
    parsed = date.fromisoformat(value)
    if parsed.isoformat() != value:
        raise ValueError("Noncanonical ISO date")
    return parsed


def validate_registry(registry):
    if not isinstance(registry, dict) or set(registry) != {"schema_version", "review_date", "sources"}:
        raise ValueError("Invalid registry envelope")
    if type(registry["schema_version"]) is not int or registry["schema_version"] != 1:
        raise ValueError("Invalid registry version")
    reviewed = _date(registry["review_date"])
    records = registry["sources"]
    if not isinstance(records, list) or not records:
        raise ValueError("Empty registry")
    ids = set()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Invalid source")
        key = record.get("id")
        if not isinstance(key, str) or not IDENTIFIER.fullmatch(key) or key in ids:
            raise ValueError("Invalid or duplicate source identity")
        ids.add(key)
        expected = KEYS | ({"local_path", "git_blob_sha1"} if key == LEGACY_ID else set())
        if set(record) != expected:
            raise ValueError("Unexpected source fields")
        if not _text(record["title"]) or not _text(record["publisher"]) or record["kind"] not in KINDS:
            raise ValueError("Invalid source description")
        for field in ("publication_date", "last_updated"):
            if record[field] is not None and _date(record[field]) > reviewed:
                raise ValueError("Source date after review date")
        if record["publication_date"] and record["last_updated"] and record["last_updated"] < record["publication_date"]:
            raise ValueError("Invalid source date order")
        if record["version"] is not None and not _text(record["version"]):
            raise ValueError("Invalid source version")
        scope = record["scope"]
        if not isinstance(scope, list) or not scope or any(not _text(s) for s in scope) or len(set(scope)) != len(scope):
            raise ValueError("Invalid scope")
        rights = record["rights"]
        if (not isinstance(rights, dict) or set(rights) != {"status", "license", "url", "restrictions"}
                or rights["status"] not in RIGHTS or not _text(rights["restrictions"])
                or (rights["license"] is not None and not _text(rights["license"]))
                or (rights["url"] is not None and not _url(rights["url"]))):
            raise ValueError("Invalid rights metadata")
        if key == LEGACY_ID:
            if (record["status"] != "engineering_only" or record["kind"] != "secondary_unverified"
                    or record["local_path"] != LEGACY_PATH or record["git_blob_sha1"] != LEGACY_BLOB
                    or rights["status"] != "unverified" or record["url"] is not None
                    or scope != ["engineering_fixture"]):
                raise ValueError("Legacy source policy mismatch")
        elif (record["status"] != "candidate" or record["kind"] == "secondary_unverified"
              or not _url(record["url"]) or rights["status"] == "unverified"):
            raise ValueError("Candidate source not approved for ingestion")
    if LEGACY_ID not in ids:
        raise ValueError("Missing historical source record")
    return registry


def load_registry(path=REGISTRY_PATH):
    return validate_registry(json.loads(Path(path).read_text(encoding="utf-8")))


def build_engineering_corpus(root, registry, sentence_spans):
    """Verify exact legacy bytes; annotate source and passage policy separately."""
    validate_registry(registry)
    path = Path(root) / LEGACY_PATH
    if not path.is_file() or path.is_symlink():
        raise ValueError("Missing regular historical source")
    raw = path.read_bytes()
    blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    if blob != LEGACY_BLOB:
        raise ValueError("Historical source bytes changed")
    # Reject additional eligible files rather than silently include unapproved text.
    directory = path.parent
    supported = sorted(p.name for p in directory.iterdir()
                       if p.is_file() and p.suffix.lower() in (".txt", ".pdf"))
    if supported != [path.name]:
        raise ValueError("Unexpected corpus files; candidate ingestion prohibited")
    corpus = build_corpus(directory, sentence_spans)
    if (len(corpus["sources"]) != 1 or corpus["sources"][0]["source_sha256"] != hashlib.sha256(raw).hexdigest()):
        raise ValueError("Historical corpus identity mismatch")
    annotations = [{
        "chunk_id": chunk["chunk_id"],
        "source_id": LEGACY_ID,
        "source_version": None,
        "source_authority": "secondary_unverified",
        "evidence_grade": None,
        "recommendation_strength": None,
        "recommendation_id": None,
        "applicability": {key: "not_assessed" for key in CONTEXT_KEYS},
        "qualification_status": "not_reviewed",
        "allowed_use": "engineering_only",
    } for chunk in corpus["chunks"]]
    return {
        "registry_sha256": digest(registry),
        "corpus_sha256": digest(corpus),
        "corpus": corpus,
        "annotations": annotations,
        "clinical_corpus_approved": False,
        "semantic_evaluation_approved": False,
    }
