"""Ask the sample questions before and after the sync changes, and write docs/SAMPLE_OUTPUTS.md.

    python -m scripts.run_samples          against the running server and your real Drive folder
    python -m scripts.run_samples --demo   no Google account needed: a stand-in Drive with the sample files
"""

import argparse
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path

import httpx

from core import config as C

# question, words expected before, words expected after the sync changes. None means "should be refused".
SAMPLES = [
    ("What is our refund policy?", ["14 days"], ["10 days"]),
    ("What are our company policies on compliance?", ["2,000"], ["2,000"]),
    ("How many earned leaves does an intern get?", ["6"], None),
    ("What is the hotel limit for grade G7 in a Tier 2 city?", ["6400"], ["6400"]),
    ("What should I do if I lose my laptop?", ["helpdesk", "2 hours"], ["helpdesk", "2 hours"]),
    ("What does SOP-SEC-014 cover?", ["laptop"], ["laptop"]),
    ("What is the annual learning budget?", ["25,000"], ["25,000"]),
    ("What are the payment terms with Kaveri Logistics?", ["45 days"], ["45 days"]),
    ("When are supplier deliveries?", ["Tuesday", "Friday"], ["Tuesday", "Friday"]),
    ("What is the CEO's salary?", None, None),
    ("What is our stock option policy?", None, None),
]


def passed(r: dict, expected) -> bool:
    if expected is None:
        return not r["found"]
    said = r["answer"].replace(",", "").lower()
    return r["found"] and all(w.replace(",", "").lower() in said for w in expected)


def run(client, phase: int, heading: str) -> tuple[list[str], int]:
    r = client.post("/sync-drive", params={"wait": True}, timeout=900)
    job = r.json()
    if r.status_code != 200:
        sys.exit(f"Sync failed: {job.get('error') or job}")
    out = [f"## {heading}", "", f"Sync: {job['found']} files found in {job['seconds']} s. "
           f"{len(job['added'])} added, {len(job['updated'])} updated, {len(job['renamed'])} renamed, "
           f"{len(job['deleted'])} deleted, {job['unchanged']} unchanged. "
           f"{job['embeddings_computed']} chunks embedded.", ""]
    for name in ("updated", "renamed", "deleted", "duplicates", "skipped", "failed", "warnings"):
        out += [f"- {name}: {x}" for x in job[name]]
    out += ["", "| Question | Answer | Sources | Check |", "|---|---|---|---|"]
    good = 0
    for q, *expected in SAMPLES:
        r = client.post("/ask", json={"query": q}, timeout=300)
        if r.status_code != 200:
            sys.exit(f"/ask failed: {r.json()}")
        r = r.json()
        ok = passed(r, expected[phase])
        good += ok
        answer = " ".join(r["answer"].split()).replace("|", "\\|")
        out.append(f"| {q} | {answer} | {', '.join(r['sources']) or 'none'} | {'pass' if ok else '**FAIL**'} |")
        print(f"{'pass' if ok else 'FAIL'}  {q}\n      {answer}  {r['sources']}", flush=True)
    out += ["", f"**{good} of {len(SAMPLES)} as expected.**", ""]
    return out, good


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--demo", action="store_true")
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--out", type=Path, default=C.ROOT / "docs" / "SAMPLE_OUTPUTS.md")
    a = p.parse_args()

    with tempfile.TemporaryDirectory() if a.demo else nullcontext() as tmp:
        if a.demo:
            from fastapi.testclient import TestClient

            from api.main import create_app
            from connectors.gdrive import GoogleDriveConnector
            from search.faiss_index import FaissIndex
            from tests.fake_drive import FakeDrive

            drive = FakeDrive.nimbus()
            connector = GoogleDriveConnector("root", session_factory=lambda: drive)
            session = TestClient(create_app(connector, FaissIndex(Path(tmp) / "f.db"), data_dir=Path(tmp)))
            change = drive.apply_sync_changes
            where = "a local stand-in for the Drive API, holding the sample files"
        else:
            session = httpx.Client(base_url=a.url)

            def change():
                input("\nNow edit, rename and delete the files as sync_changes/INSTRUCTIONS.txt says, then press Enter: ")

            where = "a real Google Drive folder"
        with session as client:
            try:
                health = client.get("/health").json()
            except httpx.ConnectError:
                sys.exit(f"No server at {a.url}. Start it first: python -m uvicorn api.main:app")
            before, n1 = run(client, 0, "First sync")
            change()
            after, n2 = run(client, 1, "After the edit, rename and delete")
    head = ["# Sample queries and outputs", "", "Written by `scripts/run_samples.py`. The answers are not edited.", "",
            f"- Source: {where}", f"- Chat model: `{health['llm']}`", f"- Search: `{health['search_backend']}`", ""]
    a.out.write_text("\n".join(head + before + after), encoding="utf-8")
    print(f"\n{n1} and {n2} of {len(SAMPLES)} as expected. Written to {a.out}")


if __name__ == "__main__":
    main()
