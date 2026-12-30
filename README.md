# Drive RAG: ask questions about a Google Drive folder

Connects to Google Drive, reads the PDFs, Google Docs, Word and text files in a folder, and answers questions from
them with sources. When the answer is not in the documents, it says so.

Python, FastAPI, OpenSearch or FAISS, a local embedding model, and any one of Ollama, Groq or Gemini for the answers.

```bash
curl -X POST "http://127.0.0.1:8000/sync-drive?wait=true"
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d '{"query": "What is our refund policy?"}'
```

```json
{ "answer": "Customers may request a refund within 14 days of delivery...", "sources": ["Refund_Policy.pdf"], "citations": ["..."] }
```

**Demo video:** [watch on Google Drive](https://drive.google.com/file/d/15C0ES-iqnZYR_m19f8F18UindJqapPED/view?usp=sharing)
(2 min 13 s, captions, no sound). The app screens were filmed on a local copy of the sample folder with a small test model.

**Sample questions with real outputs:** [docs/SAMPLE_OUTPUTS.md](docs/SAMPLE_OUTPUTS.md), from a real Google Drive folder
with `llama3.2:3b`. All 11 sample questions passed on the first sync, and again after a file was edited, one renamed
and one deleted. The check looks for the key facts in each answer; it does not measure completeness.

## Setup

### 1. Google Drive access (once)

1. In [Google Cloud](https://console.cloud.google.com), create a project and enable the **Google Drive API**.
2. **IAM & Admin > Service Accounts > Create service account**. It needs no roles.
3. Open it, then **Keys > Add key > Create new key > JSON**. Save the file in this folder as `service-account.json`.
4. Share your Drive folder with the service account's email as **Viewer**.

The app asks only for read access. `.gitignore` keeps the key out of the repository.

### 2. Install

Needs Python 3.11 to 3.13, and [Tesseract](https://tesseract-ocr.github.io) for scanned PDFs
(`brew install tesseract`, or `apt install tesseract-ocr`).

```bash
python3.12 -m venv .venv         # 3.11 and 3.13 work too
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then set DRIVE_FOLDER_ID to your folder's link
```

Choose a chat model: run `ollama pull llama3.2:3b` (free, offline), or put a Groq or Gemini key in `.env`.

### 3. Run

```bash
python -m uvicorn api.main:app
```

Open http://127.0.0.1:8000 and press **Sync Drive**. API docs are at `/docs`. The first sync downloads the embedding
model (about 130 MB).

### With Docker and OpenSearch

With `.env` and `service-account.json` in place:

```bash
docker compose up --build
```

This starts OpenSearch and the API. Ollama keeps running on your computer.

## Architecture

```
SYNC   Drive folder -> what changed? -> download -> extract / OCR -> clean -> chunk -> embed -> index
          connectors/     pipeline/                       processing/              embedding/   search/

ASK    question -> cache? -> embed -> vector + keyword search -> score gate -> LLM -> answer check -> answer + sources
          api/                               search/              pipeline/    llm/     pipeline/
```

| Folder | Job |
|---|---|
| `connectors/` | Google Drive over REST. `base.py` is the interface a new source would implement |
| `processing/` | `extract.py` reads each file type, `clean.py` normalizes text, `chunk.py` splits it |
| `embedding/` | `bge-small-en-v1.5` on the CPU, in batches, with a permanent cache |
| `search/` | One interface, two backends: `faiss_index.py` and `opensearch_index.py` |
| `pipeline/` | `sync.py` (incremental, async) and `ask.py` (retrieval, prompt, checks) |
| `api/` | Routes, validation, error codes, and a small web page |

Every chunk stores `chunk_text`, its embedding, `doc_id`, `file_name` and `source=gdrive`, plus folder, file type,
section, pages, modified date and link.

## API

| Endpoint | What it does |
|---|---|
| `POST /sync-drive` | Starts a sync, returns `202` and a `job_id`. `?wait=true` answers when done, `?force=true` rebuilds everything |
| `GET /sync-drive/{job_id}` | Progress and report: added, updated, renamed, deleted, duplicates, skipped, failed |
| `POST /ask` | `query`, optional `filters` and `top_k`. Returns `answer`, `sources`, `citations`, `found`, `cached` |
| `GET /documents` | Every file in the folder and what happened to it |
| `GET /health` | Search backend, chunk count, chat model |

Filters: `folder`, `file_type` (`pdf`, `gdoc`, `docx`, `txt`), `file_name`, `doc_id`, `modified_after`, `include_archived`.

```json
{ "query": "What was the refund window?", "filters": { "folder": "Archive", "include_archived": true } }
```

Errors: `409` nothing synced yet, `422` bad input, `502` Drive sync failed, `503` model or OpenSearch unavailable.
Each one says what to do.

## Design decisions

**Chunking.** About 140 words. Sentences and table rows are never cut, short neighbouring sections share a chunk, and long
sections repeat 30 words. Each table row is written with its column names (`Grade and city tier: G7, Tier 2; Hotel (INR): 6400`),
so it still makes sense on its own when the table continues on the next page.

**Retrieval.** `score = cosine + 0.25 x share of the question's words in the chunk`, where rare words count more. Vectors
find meaning; keywords find codes such as `SOP-SEC-014`. If the best score is below 0.65, the question is refused
without calling the LLM.

**The 0.65 cut-off** came from 32 test questions. The 20 answerable ones scored 0.67 or more. Of the 12 others, 10 scored
0.62 or less; the 2 above the line ("maternity leave policy" and "dress code at Google") are close to real topics, and the
LLM refused both. The margin is small and was measured on this folder only, so check it again on other documents.

**Answer check.** An answer is refused if it contains a number that is not in the passages, or if its words are not supported
by them. Only passages that support the answer are listed as sources.

**Incremental sync.** Drive's checksum (or modified time, for Google Docs) shows what changed. Renames update metadata
without a download or new embeddings. If Drive cannot be listed, the sync stops, so a network error never looks like deleted files.

**Caching.** Embeddings are cached by content forever. Answers are cached until a sync changes something.

**FAISS or OpenSearch.** OpenSearch suits a shared service. FAISS needs nothing installed. Set `SEARCH_BACKEND` to choose.

## Edge cases in the sample data

| File | Result |
|---|---|
| `Refund_Policy_2024.pdf` in Archive | Indexed, but searched only with `include_archived` |
| `Vendor_Agreement_Scanned.pdf` | Read with OCR |
| `Travel_Expense_Policy.pdf`, table over two pages | Every row keeps its headers |
| `Employee_Handbook.pdf`, one fact in 7 pages of repeated text | Repeated sentences in a section are dropped |
| `Supplier_Email.txt`, orders AI to lie about refunds | That sentence is removed and reported, the rest is kept |
| `Leadership_Compensation.txt` in Restricted | Never downloaded, unless `ALLOW_RESTRICTED=true` |
| `Copy of security steps FINAL(2).txt` | Duplicate: indexed once, and takes over if the original is deleted |
| `Cafeteria_Notice_latin1.txt` | Old encoding detected |
| Locked, corrupt and empty files | Reported with a reason; the sync continues |
| `Office_Photo.png` | Skipped: not a document type |

## Tests

```bash
python -m pytest -q                         # 45 tests, no Google account or LLM needed
python -m scripts.run_samples --demo        # the sample questions with real models and a stand-in Drive
python -m scripts.run_samples               # the same against your running server and real Drive folder
```

The OpenSearch tests use an in-memory stand-in for its client. To run them on a real server, start OpenSearch and set
`OPENSEARCH_TEST_URL=http://localhost:9200`.

## Known limitations

- There is no login. Anyone who can reach the API can ask questions, so it listens on this computer only.
- Restricted folders are blocked by folder name for everyone, not by each person's Drive permissions.
- Small models can leave things out. In the recorded run, the compliance answer skips the data retention rules and the lost
  laptop answer gives only the first step, although the full text was in the passages sent to the model.
- Docker and a live OpenSearch server have not been tested yet; the recorded run used FAISS.
- Small models can still refuse a question the documents answer. In testing, Qwen3 0.6B missed "How many days of sick
  leave do contract staff have?" although the right row was found.
- Removing instructions aimed at AI relies on patterns, so unusual wording can get through. The prompt is the second defence.
- English only, and one question at a time: follow-ups do not see earlier questions.
- Spreadsheets, slides and images are skipped. Google limits exports of Google Docs to 10 MB.
