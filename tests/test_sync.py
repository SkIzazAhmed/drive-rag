from core import config as C


def sync(client, **params):
    r = client.post("/sync-drive", params={"wait": True, **params})
    assert r.status_code == 200, r.text
    return r.json()


def status(client):
    return {d["file_name"]: d["status"] for d in client.get("/documents").json()}


def test_first_sync_handles_every_file(client):
    job = sync(client)
    assert (job["found"], len(job["added"]), len(job["failed"]), len(job["skipped"])) == (16, 10, 3, 2)
    s = status(client)
    assert s["Compliance_Policy"] == s["Vendor_Agreement_Scanned.pdf"] == "indexed"
    assert s["Copy of security steps FINAL(2).txt"] == "duplicate" and s["IT_Security_SOP.txt"] == "indexed"
    assert s["Board_Minutes_Locked.pdf"] == s["Corrupt_Report.pdf"] == s["Empty_Notes.txt"] == "failed"
    assert s["Office_Photo.png"] == s["Leadership_Compensation.txt"] == "skipped"


def test_restricted_file_is_never_downloaded(client, drive):
    sync(client)
    assert "Leadership_Compensation.txt" not in drive.downloads


def test_second_sync_downloads_nothing(client, drive):
    sync(client)
    drive.downloads.clear()
    job = sync(client)
    assert drive.downloads == [] and job["embeddings_computed"] == 0
    assert not any(job[k] for k in ("added", "updated", "renamed", "deleted"))


def test_edit_rename_delete(client, drive):
    sync(client)
    drive.downloads.clear()
    drive.apply_sync_changes()
    job = sync(client)
    assert drive.downloads == ["Refund_Policy.pdf"]  # the rename needs no download
    assert job["updated"] == ["Policies/Refund_Policy.pdf"]
    assert job["renamed"] == ["SOPs/IT_Security_SOP.txt -> SOPs/SOP-SEC-014.txt"]
    assert job["deleted"] == ["HR/Leave_Policy"]
    assert job["embeddings_computed"] == 1
    r = client.post("/ask", json={"query": "refund window days of delivery"}).json()
    assert "10 days" in r["answer"]
    assert client.post("/ask", json={"query": "report a stolen laptop"}).json()["sources"] == ["SOP-SEC-014.txt"]


def test_duplicate_takes_over_when_the_original_is_deleted(client, drive):
    sync(client)
    del drive.items[drive.find("IT_Security_SOP.txt").id]
    job = sync(client)
    assert status(client)["Copy of security steps FINAL(2).txt"] == "indexed"
    assert job["embeddings_computed"] == 0  # reused from the cache


def test_failed_download_keeps_the_old_answer_and_retries(client, drive):
    sync(client)
    drive.apply_sync_changes()
    drive.broken.add("Refund_Policy.pdf")
    assert any("Refund_Policy.pdf" in f for f in sync(client)["failed"])
    assert "14 days" in client.post("/ask", json={"query": "refund window days of delivery"}).json()["answer"]
    drive.broken.clear()
    assert sync(client)["updated"] == ["Policies/Refund_Policy.pdf"]


def test_file_that_becomes_unreadable_is_removed(client, drive):
    sync(client)
    drive.find("Refund_Policy.pdf").data = b"broken"
    sync(client)
    assert status(client)["Refund_Policy.pdf"] == "failed"
    r = client.post("/ask", json={"query": "refund", "filters": {"file_name": "Refund_Policy.pdf"}}).json()
    assert not r["found"]


def test_unshared_folder_fails_and_deletes_nothing(client, drive):
    sync(client)
    items, drive.items = drive.items, {}
    r = client.post("/sync-drive", params={"wait": True})
    assert r.status_code == 502 and "shared" in r.json()["error"]
    drive.items = items
    assert "indexed" in status(client).values()


def test_index_lost_is_rebuilt(client):
    sync(client)
    client.app.state.index.clear()
    assert len(sync(client)["added"]) == 10


def test_restricted_folder_can_be_opened_by_a_server_setting(client, monkeypatch):
    sync(client)
    monkeypatch.setattr(C, "ALLOW_RESTRICTED", True)
    sync(client)
    assert status(client)["Leadership_Compensation.txt"] == "indexed"
    monkeypatch.setattr(C, "ALLOW_RESTRICTED", False)
    sync(client)
    assert status(client)["Leadership_Compensation.txt"] == "skipped"
    r = client.post("/ask", json={"query": "Chief Technology Officer INR per year"}).json()
    assert "95,00,000" not in r["answer"]


def test_background_job_can_be_polled(client):
    r = client.post("/sync-drive")
    assert r.status_code == 202
    for _ in range(200):
        job = client.get(f"/sync-drive/{r.json()['job_id']}").json()
        if job["status"] != "running":
            break
        import time

        time.sleep(0.05)
    assert job["status"] == "done"
    assert client.get("/sync-drive/nope").status_code == 404
