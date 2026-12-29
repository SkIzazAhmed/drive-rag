"""HTTP layer only: validation and error codes. The work happens in pipeline/."""

from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from connectors.gdrive import GoogleDriveConnector
from core import config as C
from core.store import Store
from embedding.embedder import ModelError
from pipeline.ask import AskService
from pipeline.sync import SyncService
from search.base import Filters, SearchError


class AskFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")
    folder: str | None = Field(None, examples=["Policies"])
    file_type: Literal["pdf", "gdoc", "docx", "txt"] | None = None
    file_name: str | None = None
    doc_id: str | None = None
    modified_after: AwareDatetime | None = None
    include_archived: bool = False


class AskRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    query: str = Field(min_length=2, max_length=1000, examples=["What is our refund policy?"])
    filters: AskFilters = AskFilters()
    top_k: int = Field(C.TOP_K, ge=1, le=10)


class Citation(BaseModel):
    doc_id: str
    file_name: str
    section: str
    pages: list[int]
    url: str
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    citations: list[Citation]
    found: bool
    reason: str
    score: float | None
    cached: bool


def make_index():
    if C.SEARCH_BACKEND == "opensearch":
        from search.opensearch_index import OpenSearchIndex

        return OpenSearchIndex()
    from search.faiss_index import FaissIndex

    return FaissIndex(C.DATA_DIR / "faiss.db")


def create_app(connector=None, index=None, chat=None, data_dir: Path | None = None) -> FastAPI:
    data = Path(data_dir or C.DATA_DIR)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        idx = index or make_index()
        store = Store(data / f"state-{idx.name}.db")  # one per backend, so switching never mixes them up
        app.state.index, app.state.store = idx, store
        app.state.sync = SyncService(connector or GoogleDriveConnector(), store, idx, data / "raw")
        app.state.ask = AskService(store, idx, chat)
        yield

    app = FastAPI(title="Drive RAG", description="Ask questions about the documents in a Google Drive folder.",
                  version="1.0.0", lifespan=lifespan)

    @app.exception_handler(ModelError)
    @app.exception_handler(SearchError)
    async def unavailable(_: Request, e: Exception):
        return JSONResponse({"detail": str(e)}, status_code=503)

    @app.post("/sync-drive", status_code=202)
    async def sync_drive(request: Request, response: Response,
                         wait: bool = Query(False, description="Answer only when the sync has finished"),
                         force: bool = Query(False, description="Rebuild the index from scratch")):
        """Fetch new and changed files. Runs in the background; poll GET /sync-drive/{job_id}."""
        job, task = request.app.state.sync.start(force)
        if wait:
            await task
            response.status_code = 502 if job.status == "failed" else 200
        return asdict(job)

    @app.get("/sync-drive/{job_id}")
    async def sync_status(job_id: str, request: Request):
        job = request.app.state.sync.jobs.get(job_id)
        if not job:
            raise HTTPException(404, "Unknown sync job. Jobs are forgotten when the server restarts.")
        return asdict(job)

    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest, request: Request):
        """Answer from the synced documents, or say that the answer is not there."""
        if request.app.state.index.count() == 0:
            raise HTTPException(409, "No documents yet. Call POST /sync-drive first.")
        f = body.filters.model_dump()
        if body.filters.modified_after:
            from datetime import UTC

            f["modified_after"] = body.filters.modified_after.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.000Z")
        return request.app.state.ask.ask(body.query, Filters(**f), body.top_k)

    @app.get("/documents")
    def documents(request: Request):
        """Every file in the folder and what happened to it."""
        docs = sorted(request.app.state.store.docs().values(), key=lambda d: d.path)
        return [{"doc_id": d.doc_id, "path": d.path, "file_name": d.file_name, "source": "gdrive",
                 "file_type": d.file_type, "status": d.status, "reason": d.reason, "archived": d.archived,
                 "chunks": d.chunks if d.status == "indexed" else 0, "modified": d.modified, "url": d.url} for d in docs]

    @app.get("/health")
    def health(request: Request):
        return {"status": "ok", "search_backend": request.app.state.index.name,
                "chunks": request.app.state.index.count(), "llm": f"{C.LLM_PROVIDER}/{C.CHAT_MODEL}"}

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    return app


app = create_app()
