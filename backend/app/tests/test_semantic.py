from types import SimpleNamespace
import pytest
from fastapi.testclient import TestClient
from app import main, semantic


@pytest.fixture
def setup(tmp_path, monkeypatch):
    if not semantic.status()["ready"]:
        pytest.skip("MiniLM files required")
    monkeypatch.setattr(main, "DATABASE_PATH", tmp_path / "semantic.db")
    main.init_database()
    client = TestClient(main.app)
    pid = client.get("/api/active-profile").json()["id"]
    return client, pid


def test_import(setup):
    client, pid = setup
    path = "/api/memory-files"
    args = {"profile_id": pid, "name": "guide.md"}
    text = b"Automobiles are stored in the underground garage on level B2."
    assert client.post(path, params=args, content=text).is_success
    assert client.post(path, params=args, content=text).status_code == 409
    assert client.post(path, params=dict(args,name="x.exe"), content=text).status_code == 422
    query = "Where should I park my car?"
    hits = semantic.run(main.db_connect, pid, query)["hits"]
    assert not semantic.run(main.db_connect, pid, "How do I make pasta?")["hits"]
    assert hits and "B2" in hits[0][3]
    other = client.post("/api/profiles", json={"display_name":"Other"}).json()["id"]
    assert not semantic.run(main.db_connect, other, query)["hits"]
    file_id = client.get("/api/memories").json()["files"][0]["id"]
    assert client.delete(path+"/"+file_id, params={"profile_id":other}).status_code == 409
    assert client.delete(path+"/"+file_id, params={"profile_id":pid}).is_success
    assert not semantic.run(main.db_connect, pid, query)["hits"]


def test_summary(setup, monkeypatch):
    client, pid = setup
    prompts = []

    async def generate(req):
        prompts.append(str(req.messages))
        yield SimpleNamespace(text="Understood.", finished=True)

    monkeypatch.setattr(main, "ENGINE_V1_ENABLED", True)
    monkeypatch.setattr(main, "engine_v1_supervisor", SimpleNamespace(generate=generate))
    monkeypatch.setattr(main, "GenerationRequest", SimpleNamespace)

    def send(messages, cid=None):
        result = client.post("/api/chat/stream", json={"messages": messages, "conversation_id":cid})
        assert '"done": true' in result.text, result.text

    url = f"/api/profiles/{pid}/settings"
    client.put(url,json={"settings":{"history": True, "semantic":True}})
    cid = client.post("/api/conversations", json={}).json()["id"]
    messages = []
    for text in ("The launch deadline is April 20.", "The team agreed on a blue logo.",
                 "Our next step is quality testing.", "The veterinarian appointment for my dog is on Monday."):
        messages.append({"role":"user","content":text})
        send(messages,cid)
        messages.append({"role":"assistant","content":"Understood."})
    main.init_database()
    result = client.get("/api/memories").json()["summaries"][0]
    assert result["turns"] == 4 and "April" in result["content"]
    query = [{"role":"user","content":"When is the puppy going to the vet?"}]
    send(query)
    assert "Monday" in prompts[-1]
    client.put(url,json={"settings":{"history":True, "semantic":False}})
    send(query)
    assert "Monday" not in prompts[-1]
    assert client.delete("/api/semantic-memory", params={"profile_id":pid,"chat_id":cid}).is_success
    with main.db_connect() as db:
        assert not list(semantic.records(db,pid,cid))


def test_office_files(setup):
    import io
    import zipfile
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, NameObject, DictionaryObject

    word = io.BytesIO()
    with zipfile.ZipFile(word, "w") as archive:
        archive.writestr("word/document.xml", '<document xmlns="urn:word"><p><r><t>Orchid</t></r></p></document>')
    assert "Orchid" in semantic.prepare_file("notes.docx", word.getvalue())[0]

    pdf = io.BytesIO()
    writer = PdfWriter()
    page = writer.add_blank_page(width=600, height=800)
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                             NameObject("/Subtype"): NameObject("/Type1"),
                             NameObject("/BaseFont"): NameObject("/Helvetica")})
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"):font})})
    data = DecodedStreamObject()
    data.set_data(b"BT /F1 12 Tf 50 700 Td (Orchid) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(data)
    writer.write(pdf)
    assert "Orchid" in semantic.prepare_file("notes.pdf", pdf.getvalue())[0]


def test_transient_attachment(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATABASE_PATH", tmp_path / "attachment.db")
    main.init_database()
    client = TestClient(main.app)
    pid = client.get("/api/active-profile").json()["id"]
    url = "/api/chat/attachment"
    params = {"profile_id":pid, "name":"report.txt"}
    text = "Other content. " * 500 + "The vault color is orange."
    result = client.post(url, params=params, content=text)
    assert result.status_code == 200
    file = main.ChatFile(**result.json())
    question = main.Message(role="user", content="What color is the vault?")
    assert "orange" in str(main.build_context_messages([question], pid, None, recall=False, attachment=file))
    assert "orange" not in str(main.build_context_messages([question], pid, None))
    assert client.get("/api/memories").json()["files"] == []
    assert client.post(url, params=dict(params,profile_id="wrong"), content=text).status_code == 409
    assert client.post(url, params=dict(params,name="test.exe"), content=text).status_code == 422
    assert client.post(url, params=params, content=b"x"*5000001).status_code == 413
