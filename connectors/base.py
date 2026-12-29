"""What every connector must provide. A new source (OneDrive, Notion...) only needs these two methods."""

from dataclasses import dataclass
from typing import Protocol


class ConnectorError(RuntimeError):
    """The source could not be read. The message is safe to show to the user."""


@dataclass(frozen=True)
class RemoteFile:
    id: str
    name: str
    mime: str
    folders: tuple[str, ...]  # path below the synced folder, e.g. ("HR",)
    modified: str  # RFC 3339
    checksum: str  # changes when the content changes
    size: int | None  # None for Google Docs, which have no byte size
    url: str = ""


class Connector(Protocol):
    source: str

    def list_files(self) -> list[RemoteFile]: ...

    def download(self, file: RemoteFile) -> bytes: ...
