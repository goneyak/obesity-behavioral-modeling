"""Deterministic offline structural fixture; NOT a semantic embedding model."""
import hashlib
import numpy as np
from nltk.tokenize import PunktSentenceTokenizer

FIXTURE_REVISION = hashlib.sha1(b"obesity-fixture-hash-vector-v1").hexdigest()


class FixtureEmbedder:
    def encode(self, texts, **kwargs):
        rows = []
        for text in texts:
            raw = hashlib.sha256(text.encode("utf-8")).digest()
            v = np.frombuffer(raw, dtype=np.uint8).astype(float) + 1
            rows.append(v / np.linalg.norm(v))
        return np.asarray(rows)


def fixture_spans():
    return PunktSentenceTokenizer().span_tokenize
