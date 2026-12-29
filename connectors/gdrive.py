"""Google Drive connector: read-only, service account, plain Drive v3 REST calls."""

import threading
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from core import config as C

from .base import ConnectorError, RemoteFile

API = "https://www.googleapis.com/drive/v3/files"
SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
FOLDER = "application/vnd.google-apps.folder"
GOOGLE_DOC = "application/vnd.google-apps.document"
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
FIELDS = "nextPageToken, files(id, name, mimeType, modifiedTime, md5Checksum, size, webViewLink)"


class GoogleDriveConnector:
    source = "gdrive"

    def __init__(self, folder_id: str = "", key_file: str = "", session_factory=None):
        self.folder_id = folder_id or C.DRIVE_FOLDER_ID
        self.key_file = Path(key_file or C.SERVICE_ACCOUNT_FILE)
        self._factory = session_factory or self._authorized_session
        self._local = threading.local()  # requests sessions are not thread-safe, downloads run in threads

    def _authorized_session(self):
        from google.auth.transport.requests import AuthorizedSession
        from google.oauth2 import service_account

        if not self.key_file.is_absolute():
            self.key_file = C.ROOT / self.key_file
        if not self.key_file.is_file():
            raise ConnectorError(f"Service account key not found at {self.key_file}. See the README, step 1.")
        try:
            creds = service_account.Credentials.from_service_account_file(str(self.key_file), scopes=SCOPES)
        except ValueError as e:
            raise ConnectorError(f"{self.key_file.name} is not a valid service account key.") from e
        session = AuthorizedSession(creds)
        retry = Retry(total=4, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504), allowed_methods={"GET"})
        session.mount("https://", HTTPAdapter(max_retries=retry))
        return session

    def _get(self, url: str, **params):
        if not hasattr(self._local, "session"):
            self._local.session = self._factory()
        from google.auth.exceptions import GoogleAuthError

        try:
            r = self._local.session.get(url, params=params, timeout=60)
        except GoogleAuthError as e:
            raise ConnectorError("Google rejected the service account key. Was it deleted?") from e
        except requests.RequestException as e:
            raise ConnectorError("Could not reach Google Drive. Check your internet connection.") from e
        if r.status_code != 200:
            hint = {
                401: "the key was rejected",
                403: "access denied. Is the Google Drive API enabled in this project?",
                404: "not found. Is the folder shared with the service account's email?",
            }.get(r.status_code, f"error {r.status_code}")
            raise ConnectorError(f"Google Drive: {hint}")
        return r

    def list_files(self) -> list[RemoteFile]:
        """Every file below the folder, subfolders included. Raises instead of returning a partial list,
        because the sync treats a missing file as deleted."""
        if not self.folder_id:
            raise ConnectorError("DRIVE_FOLDER_ID is not set. Add it to the .env file.")
        # A folder that is not shared lists as empty, which would look like "everything was deleted".
        self._get(f"{API}/{self.folder_id}", fields="id", supportsAllDrives="true")

        files, queue, seen = [], [(self.folder_id, ())], {self.folder_id}
        while queue:
            parent, path = queue.pop(0)
            token = None
            while True:
                params = {"q": f"'{parent}' in parents and trashed = false", "fields": FIELDS, "pageSize": 1000,
                          "supportsAllDrives": "true", "includeItemsFromAllDrives": "true"}
                if token:
                    params["pageToken"] = token
                page = self._get(API, **params).json()
                for f in page.get("files", []):
                    if f["mimeType"] == FOLDER:
                        if f["id"] not in seen:
                            seen.add(f["id"])
                            queue.append((f["id"], (*path, f["name"])))
                        continue
                    files.append(RemoteFile(
                        id=f["id"], name=f["name"], mime=f["mimeType"], folders=path,
                        modified=f["modifiedTime"],
                        # Google Docs have no checksum. Their modified time is the best change signal.
                        checksum=f.get("md5Checksum") or f["modifiedTime"],
                        size=int(f["size"]) if "size" in f and f["mimeType"] != GOOGLE_DOC else None,
                        url=f.get("webViewLink", ""),
                    ))
                token = page.get("nextPageToken")
                if not token:
                    break
        return files

    def download(self, file: RemoteFile) -> bytes:
        if file.mime == GOOGLE_DOC:  # exported as Word because plain text loses headings and tables
            return self._get(f"{API}/{file.id}/export", mimeType=DOCX).content
        return self._get(f"{API}/{file.id}", alt="media", supportsAllDrives="true").content
