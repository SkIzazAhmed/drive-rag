"""Incremental sync: compare Drive with what is stored, and process only the difference."""

import asyncio
import hashlib
import logging
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path

from connectors.base import Connector, ConnectorError, RemoteFile
from core import config as C
from core.store import Doc, Store
from embedding import embedder
from processing.chunk import Chunk, chunk_blocks
from processing.extract import FILE_TYPES, Unreadable, extract
from search.base import SearchError, SearchIndex

log = logging.getLogger("sync")


@dataclass
class Job:
    job_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    status: str = "running"  # running | done | failed
    error: str = ""
    seconds: float = 0
    found: int = 0
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    renamed: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    unchanged: int = 0
    duplicates: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    embeddings_computed: int = 0
    embeddings_reused: int = 0


@dataclass
class _Parsed:
    chunks: list[Chunk]
    text_hash: str
    flagged: bool


class SyncService:
    def __init__(self, connector: Connector, store: Store, index: SearchIndex, raw_dir: Path):
        self.connector, self.store, self.index, self.raw = connector, store, index, raw_dir
        self.raw.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, Job] = {}
        self._current: tuple[Job, asyncio.Task] | None = None

    def start(self, force: bool = False) -> tuple[Job, asyncio.Task]:
        """Start a sync in the background. If one is already running, return that one."""
        if self._current and not self._current[1].done():
            return self._current
        job = Job()
        self.jobs = dict(list(self.jobs.items())[-19:]) | {job.job_id: job}
        self._current = (job, asyncio.create_task(self._guard(job, force)))
        return self._current

    async def _guard(self, job: Job, force: bool) -> None:
        began = time.perf_counter()
        try:
            await self._run(job, force)
            job.status = "done"
        except Exception as e:
            job.status = "failed"
            expected = isinstance(e, (ConnectorError, embedder.ModelError, SearchError))
            job.error = str(e) if expected else "Unexpected error. See the server log."
            log.exception("sync %s failed", job.job_id)
        job.seconds = round(time.perf_counter() - began, 2)

    async def _run(self, job: Job, force: bool) -> None:
        remote = {f.id: f for f in await asyncio.to_thread(self.connector.list_files)}
        job.found = len(remote)
        known = self.store.docs()
        lost = any(d.status == "indexed" for d in known.values()) and await asyncio.to_thread(self.index.count) == 0
        if force or lost:  # e.g. the OpenSearch volume was deleted
            await asyncio.to_thread(self.index.clear)
            self.store.clear_docs()
            self.store.clear_answers()
            known = {}

        docs: dict[str, Doc] = {}
        parsed: dict[str, _Parsed] = {}
        work: list[RemoteFile] = []
        for f in remote.values():
            old, new = known.get(f.id), self._describe(f)
            if new.status == "skipped":
                docs[f.id] = new
                job.skipped.append(f"{new.path}: {new.reason}")
            elif old and old.status != "skipped" and old.fingerprint == new.fingerprint and not old.retry:
                docs[f.id] = replace(new, status=old.status, reason=old.reason, text_hash=old.text_hash, chunks=old.chunks)
                if old.path != new.path:
                    job.renamed.append(f"{old.path} -> {new.path}")
                elif old.status == "failed":
                    job.failed.append(f"{new.path}: {old.reason}")
                else:
                    job.unchanged += 1
            else:
                work.append(f)

        # Download and read files side by side. One bad file never stops the others.
        gate = asyncio.Semaphore(C.SYNC_WORKERS)

        async def process(f: RemoteFile):
            async with gate:
                return await asyncio.to_thread(self._fetch, f)

        for f, result in zip(work, await asyncio.gather(*(process(f) for f in work))):
            old, new = known.get(f.id), self._describe(f)
            if isinstance(result, _Parsed):
                parsed[f.id] = result
                docs[f.id] = replace(new, text_hash=result.text_hash, chunks=len(result.chunks))
                (job.updated if old else job.added).append(new.path)
                if result.flagged:
                    job.warnings.append(f"{new.path}: removed text that gives instructions to an AI")
                continue
            job.failed.append(f"{new.path}: {result.reason}")
            if isinstance(result, _DownloadFailed) and old:
                docs[f.id] = replace(old)  # keep answering from the last good copy; the old fingerprint makes it retry
            else:
                docs[f.id] = replace(new, status="failed", reason=result.reason, retry=result.retry)

        self._mark_duplicates(docs, job)
        await asyncio.to_thread(self._apply, docs, known, parsed, job)

    # --- steps ---------------------------------------------------------------------
    def _describe(self, f: RemoteFile) -> Doc:
        folders = [x.lower() for x in f.folders]
        doc = Doc(
            doc_id=f.id, file_name=f.name, folders=list(f.folders), file_type=FILE_TYPES.get(f.mime, "other"),
            modified=f.modified, url=f.url, status="indexed", archived=bool(C.ARCHIVE_FOLDERS & set(folders)),
            fingerprint=f"{f.checksum}|{C.PIPELINE_VERSION}|{C.CHUNK_WORDS}|{C.OVERLAP_WORDS}",
        )
        if C.RESTRICTED_FOLDERS & set(folders) and not C.ALLOW_RESTRICTED:
            return replace(doc, status="skipped", reason="restricted folder, not downloaded")
        if f.mime not in FILE_TYPES:
            return replace(doc, status="skipped", reason=f"unsupported type {f.mime}")
        if f.size is not None and f.size > C.MAX_FILE_MB * 1024 * 1024:
            return replace(doc, status="skipped", reason=f"larger than {C.MAX_FILE_MB} MB")
        return doc

    def _raw_path(self, doc_id: str) -> Path:
        return self.raw / hashlib.sha256(doc_id.encode()).hexdigest()[:24]

    def _fetch(self, f: RemoteFile):
        try:
            data = self.connector.download(f)
        except ConnectorError as e:
            return _DownloadFailed(str(e), retry=True)
        self._raw_path(f.id).write_bytes(data)
        return self._parse(data, f.mime)

    @staticmethod
    def _parse(data: bytes, mime: str):
        try:
            chunks, flagged = chunk_blocks(extract(data, mime), C.CHUNK_WORDS, C.OVERLAP_WORDS)
            if not chunks:
                raise Unreadable("no usable text was found in the file")
        except Unreadable as e:
            return e
        except Exception:
            log.exception("could not read a file")
            return Unreadable("the file could not be read")
        text = "\n".join(c.embed_text for c in chunks)
        return _Parsed(chunks, hashlib.sha256(text.encode()).hexdigest(), flagged)

    @staticmethod
    def _mark_duplicates(docs: dict[str, Doc], job: Job) -> None:
        """Files with the same text are indexed once. Live folders win over the archive."""
        groups: dict[str, list[Doc]] = {}
        for d in docs.values():
            if d.status in {"indexed", "duplicate"}:
                groups.setdefault(d.text_hash, []).append(d)
        for group in groups.values():
            group.sort(key=lambda d: (d.archived, d.path))
            group[0].status, group[0].reason = "indexed", ""
            for d in group[1:]:
                d.status, d.reason = "duplicate", f"same text as {group[0].path}"
                job.duplicates.append(f"{d.path}: {d.reason}")
                job.added = [p for p in job.added if p != d.path]

    def _apply(self, docs: dict[str, Doc], known: dict[str, Doc], parsed: dict[str, _Parsed], job: Job) -> None:
        to_index, changed = [], False
        for i, d in docs.items():
            old = known.get(i)
            if d.status == "indexed" and (not old or old.status != "indexed" or old.text_hash != d.text_hash):
                if i not in parsed:  # was a duplicate, and its original is gone: read the stored copy
                    mime = next(m for m, t in FILE_TYPES.items() if t == d.file_type)
                    parsed[i] = self._parse(self._raw_path(i).read_bytes(), mime)
                to_index.append(d)

        # One batch across all files is much faster than one batch per file
        texts = [c.embed_text for d in to_index for c in parsed[d.doc_id].chunks]
        vectors, job.embeddings_computed = embedder.embed_chunks(texts, self.store)
        job.embeddings_reused = len(texts) - job.embeddings_computed

        if to_index:
            self.store.clear_answers()
        at = 0
        for d in to_index:
            chunks = parsed[d.doc_id].chunks
            self.index.replace_doc(d.doc_id, [self._record(d, n, c) for n, c in enumerate(chunks)],
                                   vectors[at : at + len(chunks)])
            at += len(chunks)
            self.store.put_doc(d)  # saved one by one, so an interrupted sync continues where it stopped
            changed = True

        done = {d.doc_id for d in to_index}
        for i, d in docs.items():
            old = known.get(i)
            if i in done or d == old:
                continue
            if d.status == "indexed":  # same text, new name, folder or date
                self.index.update_doc(i, self._meta(d))
                changed = True
            elif old and old.status == "indexed":  # now a duplicate, unreadable or restricted
                self.index.delete_doc(i)
                changed = True
            if d.status == "skipped":
                self._raw_path(i).unlink(missing_ok=True)
            self.store.put_doc(d)

        for i, old in known.items():
            if i not in docs:
                if old.status == "indexed":
                    self.index.delete_doc(i)
                    changed = True
                self._raw_path(i).unlink(missing_ok=True)
                self.store.delete_doc(i)
                job.deleted.append(old.path)
        if changed:
            self.store.clear_answers()

    def _meta(self, d: Doc) -> dict:
        return {
            "doc_id": d.doc_id, "file_name": d.file_name, "source": self.connector.source, "file_type": d.file_type,
            "folders": [x.lower() for x in d.folders], "modified": d.modified, "archived": d.archived, "url": d.url,
        }

    def _record(self, d: Doc, n: int, c: Chunk) -> dict:
        return {"chunk_id": f"{d.doc_id}:{n}", "chunk_text": c.text, "title": c.title, "section": c.section,
                "pages": c.pages, **self._meta(d)}


class _DownloadFailed(Unreadable):
    pass
