import hashlib
import re

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from connectors.gdrive import GoogleDriveConnector
from core import config as C
from embedding import embedder
from search.base import keywords
from search.faiss_index import FaissIndex
from tests.fake_drive import FakeDrive


def fake_embed(texts):
    """Bag-of-words vectors: fast, offline and deterministic. scripts/run_samples.py uses the real model."""
    out = []
    for t in texts:
        v = np.full(C.EMBED_DIM, 1e-6, dtype="float32")
        for w in keywords(t.removeprefix(embedder.QUERY_PREFIX)):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % C.EMBED_DIM] += 1
        out.append(v / np.linalg.norm(v))
    return np.array(out)


class FakeLLM:
    """Repeats the passage line that shares the most words with the question."""

    def __init__(self):
        self.prompts, self.reply = [], None

    def __call__(self, system, user):
        self.prompts.append(user)
        if self.reply:
            return self.reply
        context, question = re.match(r"CONTEXT:\n(.*)\n\nQUESTION: (.*)\n\nANSWER:", user, re.S).groups()
        lines = [ln for ln in context.split("\n") if ln and not ln.startswith("[")]
        return max(lines, key=lambda ln: len(keywords(ln) & keywords(question)))


@pytest.fixture
def drive():
    return FakeDrive.nimbus()


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def client(drive, llm, tmp_path, monkeypatch):
    monkeypatch.setattr(embedder, "embed", fake_embed)
    monkeypatch.setattr(C, "MIN_SCORE", 0.2)  # word-count vectors score lower than the real model
    embedder.embed_query.cache_clear()
    connector = GoogleDriveConnector("root", session_factory=lambda: drive)
    with TestClient(create_app(connector, FaissIndex(tmp_path / "f.db"), llm, tmp_path)) as c:
        yield c
    embedder.embed_query.cache_clear()
