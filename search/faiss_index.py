"""FAISS for meaning, BM25 for keywords, SQLite to survive a restart."""

import json
import math
import sqlite3
import threading
from collections import Counter
from pathlib import Path

import faiss
import numpy as np

from core import config as C

from .base import Filters, Hit, chunk_words


class FaissIndex:
    name = "faiss"

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        with self._db:
            self._db.execute("CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY AUTOINCREMENT, "
                             "doc_id TEXT NOT NULL, data TEXT NOT NULL, vec BLOB NOT NULL)")
        self._load()

    def _load(self) -> None:
        # Exact search: every vector is compared. Fast enough far beyond the size of a company Drive folder.
        self._index = faiss.IndexIDMap2(faiss.IndexFlatIP(C.EMBED_DIM))
        self._chunks: dict[int, dict] = {}
        self._words: dict[int, set[str]] = {}
        self._df: Counter = Counter()
        rows = self._db.execute("SELECT id, data, vec FROM chunks").fetchall()
        if rows:
            self._add([r[0] for r in rows], [json.loads(r[1]) for r in rows],
                      np.stack([np.frombuffer(r[2], dtype="float32") for r in rows]))

    def _add(self, ids: list[int], chunks: list[dict], vectors: np.ndarray) -> None:
        self._index.add_with_ids(vectors, np.array(ids, dtype="int64"))
        for i, c in zip(ids, chunks):
            self._chunks[i], self._words[i] = c, chunk_words(c)
            self._df.update(self._words[i])

    def _ids(self, doc_id: str) -> list[int]:
        return [i for i, c in self._chunks.items() if c["doc_id"] == doc_id]

    def _forget(self, doc_id: str) -> None:
        ids = self._ids(doc_id)
        if ids:
            self._index.remove_ids(np.array(ids, dtype="int64"))
            for i in ids:
                self._df.subtract(self._words.pop(i))
                del self._chunks[i]

    def replace_doc(self, doc_id: str, chunks: list[dict], vectors: np.ndarray) -> None:
        with self._lock:
            with self._db:  # one transaction: a crash never leaves half a document
                self._db.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
                ids = [self._db.execute("INSERT INTO chunks(doc_id, data, vec) VALUES(?, ?, ?)",
                                        (doc_id, json.dumps(c), v.astype("float32").tobytes())).lastrowid
                       for c, v in zip(chunks, vectors)]
            self._forget(doc_id)
            if ids:
                self._add(ids, chunks, vectors.astype("float32"))

    def update_doc(self, doc_id: str, fields: dict) -> None:
        with self._lock, self._db:
            for i in self._ids(doc_id):
                self._chunks[i] = {**self._chunks[i], **fields}
                self._df.subtract(self._words[i])
                self._words[i] = chunk_words(self._chunks[i])
                self._df.update(self._words[i])
                self._db.execute("UPDATE chunks SET data = ? WHERE id = ?", (json.dumps(self._chunks[i]), i))

    def delete_doc(self, doc_id: str) -> None:
        with self._lock:
            with self._db:
                self._db.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            self._forget(doc_id)

    def search(self, vector: np.ndarray, words: set[str], filters: Filters, n: int) -> list[Hit]:
        with self._lock:
            allowed = [i for i, c in self._chunks.items() if matches(c, filters)]
            if not allowed:
                return []
            params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(np.array(allowed, dtype="int64")))
            sims, ids = self._index.search(vector[None].astype("float32"), min(n, len(allowed)), params=params)
            hits = {int(i): Hit(self._chunks[int(i)], float(s)) for s, i in zip(sims[0], ids[0]) if i != -1}
            for i in self._bm25(words, allowed)[:n]:
                if i not in hits:
                    hits[i] = Hit(self._chunks[i], float(self._index.reconstruct(i) @ vector))
            return list(hits.values())

    def _bm25(self, words: set[str], allowed: list[int]) -> list[int]:
        """BM25 on word sets (term frequency is 1): rare words count more, long chunks count less."""
        total = len(self._chunks)
        mean = sum(len(w) for w in self._words.values()) / total
        scores = {}
        for i in allowed:
            own = self._words[i]
            norm = 2.5 / (1 + 1.5 * (0.25 + 0.75 * len(own) / mean))
            s = sum(math.log(1 + (total - self._df[w] + 0.5) / (self._df[w] + 0.5)) * norm for w in words & own)
            if s > 0:
                scores[i] = s
        return sorted(scores, key=scores.get, reverse=True)

    def doc_freq(self, words: set[str]) -> tuple[int, dict[str, int]]:
        with self._lock:
            return len(self._chunks), {w: self._df[w] for w in words}

    def count(self) -> int:
        return len(self._chunks)

    def clear(self) -> None:
        with self._lock:
            with self._db:
                self._db.execute("DELETE FROM chunks")
            self._load()


def matches(c: dict, f: Filters) -> bool:
    return (
        (f.include_archived or not c["archived"])
        and (not f.folder or f.folder.lower() in c["folders"])
        and (not f.file_type or f.file_type == c["file_type"])
        and (not f.file_name or f.file_name.lower() == c["file_name"].lower())
        and (not f.doc_id or f.doc_id == c["doc_id"])
        and (not f.modified_after or c["modified"] >= f.modified_after)
    )
