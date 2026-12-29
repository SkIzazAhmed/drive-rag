import json

import pytest

from connectors.base import ConnectorError
from connectors.gdrive import GoogleDriveConnector
from core.config import folder_id
from tests.fake_drive import Reply


def test_lists_all_pages_and_subfolders(drive):
    files = GoogleDriveConnector("root", session_factory=lambda: drive).list_files()
    assert len(files) == 16
    leave = next(f for f in files if f.name == "Leave_Policy")
    assert leave.folders == ("HR",) and leave.size is None and leave.checksum == leave.modified


@pytest.mark.parametrize("code, hint", [(403, "API enabled"), (404, "shared"), (401, "key was rejected")])
def test_errors_say_what_to_do(code, hint):
    class Session:
        def get(self, *a, **k):
            return Reply(code, json.dumps({}).encode())

    with pytest.raises(ConnectorError, match=hint):
        GoogleDriveConnector("root", session_factory=Session).list_files()


def test_missing_key_file(tmp_path):
    with pytest.raises(ConnectorError, match="key not found"):
        GoogleDriveConnector("root", str(tmp_path / "none.json")).list_files()


def test_folder_link_is_accepted():
    assert folder_id("https://drive.google.com/drive/u/0/folders/1AbC-_9?usp=sharing") == "1AbC-_9"
