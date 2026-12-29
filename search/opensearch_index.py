"""OpenSearch: k-NN for meaning and BM25 for keywords, in one index."""

import numpy as np

from core import config as C

from .base import Filters, Hit, SearchError, chunk_words

MAPPING = {
    "settings": {"index": {"knn": True, "number_of_shards": 1, "number_of_replicas": 0}},
    "mappings": {
        "dynamic": False,
        "properties": {
            "embedding": {
                "type": "knn_vector",
                "dimension": C.EMBED_DIM,
                "method": {"name": "hnsw", "engine": "lucene", "space_type": "cosinesimil"},
            },
            "chunk_text": {"type": "text"},
            # The stems our own tokenizer produces, so both backends agree on what a keyword is
            "words": {"type": "keyword"},
            "doc_id": {"type": "keyword"},
            "file_name": {"type": "keyword"},
            "file_name_lower": {"type": "keyword"},
            "file_type": {"type": "keyword"},
            "folders": {"type": "keyword"},
            "source": {"type": "keyword"},
            "modified": {"type": "date"},
            "archived": {"type": "boolean"},
        },
    },
}


class OpenSearchIndex:
    name = "opensearch"

    def __init__(self, client=None, index: str = ""):
        self.index = index or C.OPENSEARCH_INDEX
        if client is None:
            from opensearchpy import OpenSearch

            client = OpenSearch(C.OPENSEARCH_URL, timeout=30, max_retries=3, retry_on_timeout=True)
        self.client = client

    def _call(self, fn, *args, **kwargs):
        from opensearchpy.exceptions import OpenSearchException

        try:
            return fn(*args, **kwargs)
        except OpenSearchException as e:
            raise SearchError(f"OpenSearch at {C.OPENSEARCH_URL} did not accept the request ({type(e).__name__}). "
                              "Is it running? Or set SEARCH_BACKEND=faiss.") from e

    def _ready(self) -> None:
        if not self._call(self.client.indices.exists, index=self.index):
            self._call(self.client.indices.create, index=self.index, body=MAPPING)

    def _bulk(self, lines: list[dict]) -> None:
        result = self._call(self.client.bulk, body=lines, params={"refresh": "true"})
        if result.get("errors"):
            raise SearchError("OpenSearch rejected some chunks.")

    @staticmethod
    def _searchable(chunk: dict) -> dict:
        return {"words": sorted(chunk_words(chunk)), "file_name_lower": chunk["file_name"].lower()}

    def replace_doc(self, doc_id: str, chunks: list[dict], vectors: np.ndarray) -> None:
        self.delete_doc(doc_id)
        lines = []
        for c, v in zip(chunks, vectors):
            lines.append({"index": {"_index": self.index, "_id": c["chunk_id"]}})
            lines.append({**c, **self._searchable(c), "embedding": v.tolist()})
        if lines:
            self._bulk(lines)

    def _of_doc(self, doc_id: str) -> list[dict]:
        body = {"size": 10000, "query": {"term": {"doc_id": doc_id}}, "_source": {"excludes": ["embedding"]}}
        return self._call(self.client.search, index=self.index, body=body)["hits"]["hits"]

    def update_doc(self, doc_id: str, fields: dict) -> None:
        self._ready()
        lines = []
        for h in self._of_doc(doc_id):
            lines.append({"update": {"_index": self.index, "_id": h["_id"]}})
            lines.append({"doc": {**fields, **self._searchable({**h["_source"], **fields})}})
        if lines:
            self._bulk(lines)

    def delete_doc(self, doc_id: str) -> None:
        self._ready()
        self._call(self.client.delete_by_query, index=self.index, body={"query": {"term": {"doc_id": doc_id}}},
                   params={"refresh": "true", "conflicts": "proceed"})

    def search(self, vector: np.ndarray, words: set[str], filters: Filters, n: int) -> list[Hit]:
        self._ready()
        clauses = filter_clauses(filters) or [{"match_all": {}}]
        queries = [{"knn": {"embedding": {"vector": vector.tolist(), "k": n, "filter": {"bool": {"must": clauses}}}}}]
        if words:
            queries.append({"bool": {"filter": clauses, "minimum_should_match": 1,
                                     "should": [{"term": {"words": w}} for w in sorted(words)]}})
        hits = {}
        for q in queries:
            found = self._call(self.client.search, index=self.index, body={"size": n, "query": q})["hits"]["hits"]
            for h in found:
                src = dict(h["_source"])
                # Computed here because OpenSearch rescales cosine scores
                cosine = float(np.array(src.pop("embedding"), dtype="float32") @ vector)
                src.pop("words", None)
                src.pop("file_name_lower", None)
                hits.setdefault(h["_id"], Hit(src, cosine))
        return list(hits.values())

    def doc_freq(self, words: set[str]) -> tuple[int, dict[str, int]]:
        if not words:
            return self.count(), {}
        self._ready()
        body = {"size": 0, "track_total_hits": True,
                "aggs": {"df": {"filters": {"filters": {w: {"term": {"words": w}} for w in words}}}}}
        r = self._call(self.client.search, index=self.index, body=body)
        return r["hits"]["total"]["value"], {w: b["doc_count"] for w, b in r["aggregations"]["df"]["buckets"].items()}

    def count(self) -> int:
        self._ready()
        return self._call(self.client.count, index=self.index)["count"]

    def clear(self) -> None:
        if self._call(self.client.indices.exists, index=self.index):
            self._call(self.client.indices.delete, index=self.index)


def filter_clauses(f: Filters) -> list[dict]:
    out = []
    if not f.include_archived:
        out.append({"term": {"archived": False}})
    if f.folder:
        out.append({"term": {"folders": f.folder.lower()}})
    if f.file_type:
        out.append({"term": {"file_type": f.file_type}})
    if f.file_name:
        out.append({"term": {"file_name_lower": f.file_name.lower()}})
    if f.doc_id:
        out.append({"term": {"doc_id": f.doc_id}})
    if f.modified_after:
        out.append({"range": {"modified": {"gte": f.modified_after}}})
    return out
