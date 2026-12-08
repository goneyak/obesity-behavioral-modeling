"""Audited local retrieval with exact passage provenance; no provider calls."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
SCHEMA = 1
WINDOW, STRIDE = 3, 2
SOURCE_STATUS = "unverified_secondary_educational_text"
HEADING = re.compile(r"^\s*#{1,6}\s+|^\s*\*{1,2}.+\*{1,2}:?\s*$")
LIST_ITEM = re.compile(r"^\s*(?:[-*]\s+|\d+[.)]\s+)")
REVISION = re.compile(r"[0-9a-f]{40}")


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def require_revision(revision):
    if not isinstance(revision, str) or not REVISION.fullmatch(revision):
        raise ValueError("An explicit 40-hex local model revision is required")
    return revision


def local_sentence_spans():
    """Use the original English Punkt model; resources must already exist."""
    import nltk
    try:
        tokenizer = nltk.data.load("tokenizers/punkt/english.pickle")
    except LookupError as exc:
        raise RuntimeError("Install English Punkt resources explicitly before offline retrieval") from exc
    return tokenizer.span_tokenize


def load_local_embedder(revision):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_ID, revision=require_revision(revision),
                               local_files_only=True)


def trim_span(text, start, end):
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def section_units(text, sentence_spans):
    """Preserve bullets and short fragments; no crossing heading/page boundaries."""
    result, units = [], []
    section = "preamble"
    paragraph_start = paragraph_end = None

    def flush_paragraph():
        nonlocal paragraph_start, paragraph_end
        if paragraph_start is None:
            return
        p = text[paragraph_start:paragraph_end]
        spans = list(sentence_spans(p))
        # If tokenizer leaves any non-whitespace text uncovered, preserve it
        # as an additional unit rather than silently dropping a qualifier.
        cursor = 0
        for a, b in spans:
            if not (cursor <= a < b <= len(p)):
                raise ValueError("Invalid sentence span")
            for start, end in ((cursor, a), (a, b)):
                x, y = trim_span(text, paragraph_start + start, paragraph_start + end)
                if x < y:
                    units.append((x, y))
            cursor = b
        x, y = trim_span(text, paragraph_start + cursor, paragraph_end)
        if x < y:
            units.append((x, y))
        paragraph_start = paragraph_end = None

    def flush_section():
        flush_paragraph()
        if units:
            result.append((section, units.copy()))
            units.clear()

    pos = 0
    for line in text.splitlines(keepends=True):
        end = pos + len(line)
        stripped = line.strip()
        if not stripped:
            flush_paragraph()
        elif HEADING.match(stripped):
            flush_section()
            # Keep the heading itself as evidence text, including short labels.
            section = stripped
            units.append(trim_span(text, pos, end))
        elif LIST_ITEM.match(stripped):
            flush_paragraph()
            units.append(trim_span(text, pos, end))
        else:
            if paragraph_start is None:
                paragraph_start = pos
            paragraph_end = end
        pos = end
    flush_section()
    return result


def chunk_text(text, source, digest, page, sentence_spans, status=SOURCE_STATUS):
    passages = []
    for section, units in section_units(text, sentence_spans):
        for i in range(0, len(units), STRIDE):
            start, end = units[i][0], units[min(i + WINDOW, len(units)) - 1][1]
            passage = text[start:end]
            if not passage.strip():
                continue
            locator = {"source": source, "source_sha256": digest, "page": page,
                       "section": section, "start_char": start, "end_char": end,
                       "text_sha256": sha256(passage.encode("utf-8"))}
            identity = sha256(json.dumps(locator, sort_keys=True, ensure_ascii=False).encode("utf-8"))
            passages.append({**locator, "chunk_id": identity, "chunk": passage,
                             "source_status": status,
                             "offset_basis": "decoded_utf8_text" if page is None else "extracted_page_text"})
    return passages


def build_corpus(directory, sentence_spans):
    directory = Path(directory)
    files = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in (".txt", ".pdf"))
    if not files:
        raise ValueError("No supported guideline files")
    sources, chunks = [], []
    for path in files:
        if path.is_symlink():
            raise ValueError("Symlink source not supported")
        raw = path.read_bytes()
        digest = sha256(raw)
        count = len(chunks)
        if path.suffix.lower() == ".txt":
            chunks.extend(chunk_text(raw.decode("utf-8"), path.name, digest, None, sentence_spans))
        else:
            import io
            from PyPDF2 import PdfReader
            reader = PdfReader(io.BytesIO(raw))
            for n, page in enumerate(reader.pages, 1):
                text = page.extract_text() or ""
                if text.strip():
                    chunks.extend(chunk_text(text, path.name, digest, n, sentence_spans,
                                             "unverified_pdf_source"))
        if len(chunks) == count:
            raise ValueError(f"No usable text in {path.name}")
        sources.append({"source": path.name, "source_sha256": digest,
                        "chunk_count": len(chunks) - count,
                        "source_status": SOURCE_STATUS if path.suffix.lower() == ".txt" else "unverified_pdf_source"})
    if len({c["chunk_id"] for c in chunks}) != len(chunks):
        raise ValueError("Duplicate chunk identity")
    return {"schema_version": SCHEMA, "window": WINDOW, "stride": STRIDE,
            "sources": sources, "chunks": chunks}


def matrix(values, rows, dimension=None):
    a = np.asarray(values)
    if a.dtype.kind not in "fiu" or a.ndim != 2 or a.shape[0] != rows or a.shape[1] == 0:
        raise ValueError("Invalid embedding matrix shape or dtype")
    if dimension is not None and a.shape[1] != dimension:
        raise ValueError("Embedding dimension mismatch")
    a = a.astype(np.float64)
    if not np.isfinite(a).all() or not np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-5, rtol=1e-5):
        raise ValueError("Embeddings must be finite and unit-normalized")
    return a


def build_index(corpus, embedder, revision, output, *, mode="local_semantic"):
    if mode not in ("local_semantic", "structural_fixture"):
        raise ValueError("Invalid embedding mode")
    revision = require_revision(revision)
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    chunks = corpus["chunks"]
    if not chunks:
        raise ValueError("Empty corpus")
    vectors = matrix(embedder.encode([c["chunk"] for c in chunks], batch_size=64,
                                     normalize_embeddings=True), len(chunks))
    manifest = {**corpus, "embedding_model": MODEL_ID if mode == "local_semantic" else "hash-vector-fixture",
                "embedding_mode": mode, "embedding_revision": revision,
                "dimension": vectors.shape[1]}
    output.mkdir(parents=True, exist_ok=False)
    with (output / "vectors.npy").open("xb") as f:
        np.save(f, vectors, allow_pickle=False)
    manifest["vectors_sha256"] = sha256((output / "vectors.npy").read_bytes())
    with (output / "manifest.json").open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False, allow_nan=False)
    return manifest, vectors


def load_index(output, expected_corpus, revision, *, mode="local_semantic"):
    if mode not in ("local_semantic", "structural_fixture"):
        raise ValueError("Invalid embedding mode")
    import io
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    for key in ("schema_version", "window", "stride", "sources", "chunks"):
        if manifest.get(key) != expected_corpus.get(key):
            raise ValueError("Corpus or chunk manifest changed; rebuild into a new directory")
    expected_model = MODEL_ID if mode == "local_semantic" else "hash-vector-fixture"
    if (manifest.get("embedding_model") != expected_model or manifest.get("embedding_mode") != mode
            or manifest.get("embedding_revision") != require_revision(revision)):
        raise ValueError("Embedding model identity mismatch")
    raw = (output / "vectors.npy").read_bytes()
    if sha256(raw) != manifest.get("vectors_sha256"):
        raise ValueError("Embedding file checksum mismatch")
    dimension = manifest.get("dimension")
    if type(dimension) is not int or dimension <= 0:
        raise ValueError("Invalid manifest dimension")
    vectors = matrix(np.load(io.BytesIO(raw), allow_pickle=False), len(manifest["chunks"]), dimension)
    return manifest, vectors


def retrieve(query, top_k, manifest, vectors, embedder):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Nonempty query required")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    chunks = manifest["chunks"]
    if not chunks:
        raise ValueError("Empty index")
    vectors = matrix(vectors, len(chunks), manifest["dimension"])
    query_vec = matrix(embedder.encode([query], normalize_embeddings=True), 1, vectors.shape[1])[0]
    scores = vectors @ query_vec
    # Deterministic tie handling; ranking only, not clinical confidence.
    order = np.argsort(-scores, kind="stable")[:min(top_k, len(chunks))]
    return [{**chunks[int(i)], "score": float(np.clip(scores[i], -1, 1)), "rank": rank}
            for rank, i in enumerate(order, 1)]
