import hashlib

import pytest
from fastapi.testclient import TestClient
from app import main, native_preview


def test_local_image_is_scoped_to_chat_and_profile(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "DATABASE_PATH", tmp_path / "test.db")
    monkeypatch.setattr(main, "ACTIVE_PROFILE_PATH", tmp_path / "profile.json")
    main.init_database()
    client = TestClient(main.app)
    profile = client.get("/api/active-profile").json()["id"]
    chat = client.post("/api/conversations", json={"title":"Test image"}).json()["id"]

    async def fake_render(root, prompt):
        assert prompt == "Golden sunrise"
        return b"test image"

    monkeypatch.setattr(main.diffusion, "render", fake_render)
    reply = client.post("/api/chat/stream", json={
        "profile_id": profile, "conversation_id": chat, "illustrate": True,
        "messages": [{"role":"user", "content":"Golden sunrise"}]})
    assert '"done": true' in reply.text, reply.text
    saved = client.get("/api/conversations/"+chat).json()["messages"][-1]
    assert saved["content"] == "[Brahma image]"
    url = "/api/chat/images/"+saved["id"]
    assert client.get(url).content == b"test image"
    other = client.post("/api/profiles", json={"display_name": "Other"}).json()["id"]
    assert client.put("/api/active-profile", json={"profile_id":other}).is_success
    assert client.get(url).status_code == 404
    assert client.put("/api/active-profile", json={"profile_id":profile}).is_success
    assert client.delete("/api/conversations/"+chat).is_success
    with main.db_connect() as db:
        assert not db.execute("SELECT * FROM generated_images").fetchall()


def test_model_paths_and_digest(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        native_preview.checked(tmp_path, "../arbitrary")
    monkeypatch.setitem(native_preview.CATALOG, "test", dict(
        filename="m", file_bytes=3, name="test", digest=hashlib.sha256(b"abc").hexdigest()))
    path = tmp_path/"m"
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        native_preview.checked(tmp_path, "test")
    path.write_bytes(b"abc")
    assert native_preview.checked(tmp_path, "test") == path
