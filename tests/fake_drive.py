"""A stand-in for the Google Drive API, so the real connector code runs without an account.

It answers the same three REST calls (list, download, export) from the sample files, with small pages to
exercise paging. File IDs stay the same when a file is edited or renamed, as they do in Drive."""

import hashlib
import json
import re
from dataclasses import dataclass, field
from itertools import count
from pathlib import Path

from connectors.gdrive import DOCX, FOLDER, GOOGLE_DOC

DATA = Path(__file__).parent / "data"
MIMES = {".pdf": "application/pdf", ".txt": "text/plain", ".png": "image/png", ".docx": DOCX}


@dataclass
class Item:
    id: str
    name: str
    parent: str
    mime: str
    data: bytes = b""
    modified: str = "2026-12-28T11:32:28.000Z"


@dataclass
class Reply:
    status_code: int = 200
    content: bytes = b""

    def json(self):
        return json.loads(self.content)


@dataclass
class FakeDrive:
    items: dict[str, Item] = field(default_factory=dict)
    downloads: list[str] = field(default_factory=list)
    broken: set[str] = field(default_factory=set)
    page_size: int = 3

    def __post_init__(self):
        self._n = count(1)

    @classmethod
    def nimbus(cls):
        """drive_upload/ with the two Word files as Google Docs, as the sample README asks."""
        drive = cls()
        drive.items["root"] = Item("root", "Nimbus_RAG_Test", "", FOLDER)
        base = DATA / "nimbus" / "drive_upload"
        parents = {base: "root"}
        for p in sorted(base.rglob("*")):
            if p.name.startswith("."):
                continue
            if p.is_dir():
                parents[p] = drive.add(p.name, parents[p.parent], FOLDER)
            elif p.suffix == ".docx":  # the real files Google Drive exported for these two documents
                drive.add(p.stem, parents[p.parent], GOOGLE_DOC, (DATA / "gdoc_exports" / p.name).read_bytes())
            else:
                drive.add(p.name, parents[p.parent], MIMES[p.suffix], p.read_bytes())
        return drive

    def add(self, name, parent, mime, data=b"") -> str:
        i = f"id{next(self._n)}"
        self.items[i] = Item(i, name, parent, mime, data)
        return i

    def find(self, name) -> Item:
        return next(i for i in self.items.values() if i.name == name)

    def apply_sync_changes(self):
        """The three steps in sync_changes/INSTRUCTIONS.txt."""
        refund = self.find("Refund_Policy.pdf")
        refund.data = (DATA / "nimbus" / "sync_changes" / "Refund_Policy.pdf").read_bytes()
        refund.modified = "2026-12-29T10:00:00.000Z"
        self.find("IT_Security_SOP.txt").name = "SOP-SEC-014.txt"
        del self.items[self.find("Leave_Policy").id]

    # --- the part of requests.Session the connector uses ---
    def get(self, url, params=None, timeout=None):
        path = url.split("/drive/v3/files")[1].strip("/")
        if not path:
            parent = re.match(r"'(.+?)' in parents and trashed = false", params["q"]).group(1)
            kids = [i for i in self.items.values() if i.parent == parent]
            start = int(params.get("pageToken", 0))
            page = {"files": [self._meta(i) for i in kids[start : start + self.page_size]]}
            if start + self.page_size < len(kids):
                page["nextPageToken"] = str(start + self.page_size)
            return Reply(content=json.dumps(page).encode())
        file_id, _, action = path.partition("/")
        item = self.items.get(file_id)
        if not item:
            return Reply(404)
        if action == "export" or params.get("alt") == "media":
            if item.name in self.broken:
                return Reply(500)
            assert (action == "export") == (item.mime == GOOGLE_DOC), "Google Docs must be exported, others downloaded"
            self.downloads.append(item.name)
            return Reply(content=item.data)
        return Reply(content=json.dumps({"id": item.id}).encode())

    def _meta(self, i: Item) -> dict:
        m = {"id": i.id, "name": i.name, "mimeType": i.mime, "modifiedTime": i.modified,
             "webViewLink": f"https://drive.google.com/file/d/{i.id}/view"}
        if i.mime not in (FOLDER, GOOGLE_DOC):
            m |= {"md5Checksum": hashlib.md5(i.data).hexdigest(), "size": str(len(i.data))}
        return m
