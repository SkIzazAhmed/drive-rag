"""The same checks run on both backends. OpenSearch uses an in-memory stand-in for its client, unless
OPENSEARCH_TEST_URL points at a real server."""

import os

import numpy as np
import pytest

from search.base import Filters, keywords
from search.faiss_index import FaissIndex
from search.opensearch_index import OpenSearchIndex


class FakeOpenSearch:
    def __init__(self):
        self.docs, self.exists_ = {}, False
        self.indices = self

    def exists(self, index):
        return self.exists_

    def create(self, index, body):
        assert body["settings"]["index"]["knn"] and body["mappings"]["properties"]["embedding"]["dimension"] == 384
        self.exists_ = True

    def delete(self, index):
        self.__init__()

    def count(self, index):
        return {"count": len(self.docs)}

    def bulk(self, body, params):
        for head, doc in zip(body[::2], body[1::2]):
            (op, meta), = head.items()
            if op == "index":
                self.docs[meta["_id"]] = dict(doc)
            else:
                self.docs[meta["_id"]].update(doc["doc"])
        return {"errors": False}

    def delete_by_query(self, index, body, params):
        self.docs = {i: d for i, d in self.docs.items() if not self._ok(d, body["query"])}

    def _ok(self, d, q):
        (kind, v), = q.items()
        if kind == "match_all":
            return True
        if kind == "term":
            (k, want), = v.items()
            return want in d[k] if isinstance(d[k], list) else d[k] == want
        if kind == "range":
            (k, r), = v.items()
            return d[k] >= r["gte"]
        if kind == "bool":
            return all(self._ok(d, c) for c in v.get("must", []) + v.get("filter", [])) and (
                "should" not in v or any(self._ok(d, c) for c in v["should"]))
        return self._ok(d, v["embedding"]["filter"])

    def search(self, index, body):
        if "aggs" in body:
            f = body["aggs"]["df"]["filters"]["filters"]
            return {"hits": {"total": {"value": len(self.docs)}}, "aggregations": {"df": {"buckets": {
                k: {"doc_count": sum(self._ok(d, q) for d in self.docs.values())} for k, q in f.items()}}}}
        q = body["query"]
        found = [(i, d) for i, d in self.docs.items() if self._ok(d, q)]
        if "knn" in q:
            found.sort(key=lambda x: -np.dot(x[1]["embedding"], q["knn"]["embedding"]["vector"]))
        return {"hits": {"hits": [{"_id": i, "_source": dict(d)} for i, d in found[: body["size"]]]}}


@pytest.fixture(params=["faiss", "opensearch"])
def index(request, tmp_path):
    if request.param == "faiss":
        yield FaissIndex(tmp_path / "f.db")
        return
    if url := os.getenv("OPENSEARCH_TEST_URL"):
        from opensearchpy import OpenSearch

        ix = OpenSearchIndex(OpenSearch(url), "drive-rag-test")
    else:
        ix = OpenSearchIndex(FakeOpenSearch())
    ix.clear()
    yield ix
    ix.clear()


def vec(i):
    v = np.zeros(384, dtype="float32")
    v[i] = 1
    return v


def add(index, doc_id, text, i, **over):
    c = {"chunk_id": f"{doc_id}:0", "chunk_text": text, "title": "", "section": "", "pages": [1], "doc_id": doc_id,
         "file_name": f"{doc_id}.pdf", "source": "gdrive", "file_type": "pdf", "folders": ["hr"],
         "modified": "2026-12-01T00:00:00.000Z", "archived": False, "url": "", **over}
    index.replace_doc(doc_id, [c], vec(i)[None])


def names(index, v, words="", **f):
    return [h.chunk["file_name"] for h in index.search(vec(v), keywords(words), Filters(**f), 1)]


def test_backend(index):
    add(index, "a", "Refund rules", 0)
    add(index, "b", "Covers SOP-SEC-014", 1, folders=["sops"], file_type="txt", modified="2026-12-20T00:00:00.000Z")
    add(index, "old", "Refund rules of 2024", 2, archived=True)
    assert index.count() == 3
    hits = index.search(vec(0), set(), Filters(), 1)
    assert hits[0].chunk["doc_id"] == "a" and hits[0].cosine == pytest.approx(1, abs=1e-3)
    assert "embedding" not in hits[0].chunk and "words" not in hits[0].chunk
    # found by keyword although its vector is not the closest
    assert set(names(index, 0, "SOP-SEC-014")) == {"a.pdf", "b.pdf"}
    assert names(index, 0, folder="SOPs") == names(index, 0, file_type="txt") == names(index, 0, file_name="B.PDF") == ["b.pdf"]
    assert names(index, 0, modified_after="2026-12-10T00:00:00.000Z") == ["b.pdf"]
    assert names(index, 2, include_archived=True) == ["old.pdf"] and names(index, 2) != ["old.pdf"]
    assert index.doc_freq({"refund", "zzz"}) == (3, {"refund": 2, "zzz": 0})
    index.update_doc("b", {"file_name": "Laptop.txt"})
    assert names(index, 1, "laptop") == ["Laptop.txt"] and index.doc_freq({"laptop"})[1] == {"laptop": 1}
    add(index, "a", "New text", 3)
    assert index.count() == 3
    index.delete_doc("a")
    assert index.count() == 2


def test_faiss_survives_a_restart(tmp_path):
    ix = FaissIndex(tmp_path / "f.db")
    add(ix, "a", "Refund rules", 0)
    add(ix, "b", "Other", 1)
    ix.delete_doc("b")
    again = FaissIndex(tmp_path / "f.db")
    assert again.count() == 1 and names(again, 0, "refund") == ["a.pdf"]
