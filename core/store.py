"""SQLite: what was synced, plus the embedding cache and the answer cache."""

import json
import sqlite3
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass
class Doc:
    doc_id: str
    file_name: str
    folders: list[str]
    file_type: str
    modified: str
    url: str
    fingerprint: str
    status: str  # indexed | duplicate | skipped | failed
    reason: str = ""
    retry: bool = False
    text_hash: str = ""
    archived: bool = False
    chunks: int = 0

    @property
    def path(self) -> str:
        return "/".join([*self.folders, self.file_name])


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.RLock()
        self.generation = 0  # goes up whenever cached answers are thrown away
        with self._lock, self._db:
            self._db.executescript("""
                CREATE TABLE IF NOT EXISTS docs(doc_id TEXT PRIMARY KEY, data TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS vectors(key TEXT PRIMARY KEY, vec BLOB NOT NULL);
                CREATE TABLE IF NOT EXISTS answers(key TEXT PRIMARY KEY, data TEXT NOT NULL);
            """)

    def docs(self) -> dict[str, Doc]:
        with self._lock:
            return {i: Doc(**json.loads(d)) for i, d in self._db.execute("SELECT doc_id, data FROM docs")}

    def put_doc(self, doc: Doc) -> None:
        with self._lock, self._db:
            self._db.execute("INSERT OR REPLACE INTO docs VALUES(?, ?)", (doc.doc_id, json.dumps(asdict(doc))))

    def delete_doc(self, doc_id: str) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM docs WHERE doc_id = ?", (doc_id,))

    def clear_docs(self) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM docs")

    def get_vectors(self, keys: list[str]) -> dict[str, np.ndarray]:
        out = {}
        with self._lock:
            for i in range(0, len(keys), 500):
                part = keys[i : i + 500]
                q = f"SELECT key, vec FROM vectors WHERE key IN ({','.join('?' * len(part))})"
                out |= {k: np.frombuffer(v, dtype="float32") for k, v in self._db.execute(q, part)}
        return out

    def put_vectors(self, vectors: dict[str, np.ndarray]) -> None:
        with self._lock, self._db:
            self._db.executemany("INSERT OR REPLACE INTO vectors VALUES(?, ?)",
                                 [(k, v.astype("float32").tobytes()) for k, v in vectors.items()])

    def get_answer(self, key: str) -> dict | None:
        with self._lock:
            row = self._db.execute("SELECT data FROM answers WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put_answer(self, key: str, answer: dict, generation: int) -> None:
        with self._lock, self._db:
            if generation != self.generation:
                return  # a sync changed the documents while this answer was being written
            self._db.execute("INSERT OR REPLACE INTO answers VALUES(?, ?)", (key, json.dumps(answer)))

    def clear_answers(self) -> None:
        with self._lock, self._db:
            self.generation += 1
            self._db.execute("DELETE FROM answers")
