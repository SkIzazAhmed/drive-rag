"""All settings in one place. Override any of them in .env."""

import os
import re
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _flag(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def folder_id(value: str) -> str:
    """Accept a folder ID or the full link copied from the browser."""
    m = re.search(r"/folders/([\w-]+)", value)
    return m.group(1) if m else value.strip()


# --- Google Drive -------------------------------------------------------------
DRIVE_FOLDER_ID = folder_id(os.getenv("DRIVE_FOLDER_ID", ""))
SERVICE_ACCOUNT_FILE = os.getenv("GOOGLE_SERVICE_ACCOUNT_FILE", "service-account.json")
RESTRICTED_FOLDERS = {f.strip().lower() for f in os.getenv("RESTRICTED_FOLDERS", "Restricted").split(",") if f.strip()}
ALLOW_RESTRICTED = _flag("ALLOW_RESTRICTED")
ARCHIVE_FOLDERS = {f.strip().lower() for f in os.getenv("ARCHIVE_FOLDERS", "Archive").split(",") if f.strip()}
MAX_FILE_MB = int(os.getenv("MAX_FILE_MB", "25"))
SYNC_WORKERS = int(os.getenv("SYNC_WORKERS", "4"))

# --- storage --------------------------------------------------------------------
DATA_DIR = Path(os.getenv("DATA_DIR") or ROOT / "data")
SEARCH_BACKEND = os.getenv("SEARCH_BACKEND", "faiss").lower()
if SEARCH_BACKEND not in {"faiss", "opensearch"}:
    raise RuntimeError("SEARCH_BACKEND must be faiss or opensearch")
OPENSEARCH_URL = os.getenv("OPENSEARCH_URL", "http://localhost:9200")
OPENSEARCH_INDEX = os.getenv("OPENSEARCH_INDEX", "drive-chunks")

# --- models ---------------------------------------------------------------------
EMBED_MODEL = "Xenova/bge-small-en-v1.5"  # runs inside this process (ONNX, CPU), 384 numbers per text
EMBED_DIM = 384
EMBED_MODEL_PATH = os.getenv("EMBED_MODEL_PATH")  # optional: folder with an already downloaded copy

# Ollama, Groq and Gemini all speak the OpenAI chat format, so one function serves all three.
PROVIDERS = {
    "ollama": (os.getenv("OLLAMA_URL", "http://localhost:11434") + "/v1", "llama3.2:3b", None),
    "groq": ("https://api.groq.com/openai/v1", "openai/gpt-oss-20b", "GROQ_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-3.8-flash", "GEMINI_API_KEY"),
}
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
if LLM_PROVIDER not in PROVIDERS:
    raise RuntimeError(f"LLM_PROVIDER must be one of {', '.join(PROVIDERS)}")
_url, _model, LLM_KEY_NAME = PROVIDERS[LLM_PROVIDER]
LLM_BASE_URL = os.getenv("LLM_BASE_URL") or _url
CHAT_MODEL = os.getenv("CHAT_MODEL") or _model
LLM_API_KEY = os.getenv(LLM_KEY_NAME, "") if LLM_KEY_NAME else ""

# --- chunking and retrieval -------------------------------------------------------
CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "140"))
OVERLAP_WORDS = int(os.getenv("OVERLAP_WORDS", "30"))
TOP_K = int(os.getenv("TOP_K", "4"))
KEYWORD_WEIGHT = float(os.getenv("KEYWORD_WEIGHT", "0.25"))
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.65"))
SCORE_WINDOW = float(os.getenv("SCORE_WINDOW", "0.15"))

# Bump when extraction or chunking changes, so the next sync reprocesses every file.
PIPELINE_VERSION = "1"
