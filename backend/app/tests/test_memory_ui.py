from fastapi.testclient import TestClient
from app import main


def test_memory_lifecycle_and_profile_scope(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATABASE_PATH", tmp_path / "test.db")
    main.init_database()
    client = TestClient(main.app)
    profile = client.get("/api/active-profile").json()["id"]
    url = "/api/memories"
    note = {"content": "Use Python examples", "category": "preference"}
    created = client.post(url, json=note).json()["memory"]
    path = url + "/" + created["id"]

    def context():
        msg = main.Message(role="user", content="Explain arrays")
        return str(main.build_context_messages([msg], profile, None))

    assert "Use Python examples" in context()
    assert client.put(path, json=dict(note, enabled=False)).is_success
    assert "Use Python examples" not in context()
    edit = dict(note, content="Use Rust examples", enabled=True)
    assert client.put(path, json=edit).is_success
    assert "Use Rust examples" in context()
    other = client.post("/api/profiles", json={"display_name": "Other"}).json()["id"]
    assert client.put("/api/active-profile", json={"profile_id":other}).is_success
    assert client.get(url).json()["items"] == []
    assert client.put(path, json=edit).status_code == 404
    assert client.delete(path).status_code == 404
    assert client.post(url, params={"profile_id":profile}, json=note).status_code == 409
    assert client.put("/api/active-profile", json={"profile_id":profile}).is_success
    assert client.delete(path).is_success
    assert "Use Rust examples" not in context()


def test_explicit_memory():
    assert main.extract_explicit_memory_request("Explain arrays") is None
    assert main.extract_explicit_memory_request("Remember that I prefer examples in Python.") == (
        "I prefer examples in Python", "preference")


def test_style_learning_across_chats(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATABASE_PATH", tmp_path / "test.db")
    main.init_database()
    client = TestClient(main.app)
    profile = client.get("/api/active-profile").json()["id"]
    a, b, c = [client.post("/api/conversations", json={}).json()["id"] for _ in range(3)]
    original = main.build_generation_payload

    def capture(request, messages):
        payload = original(request, messages)
        raise main.HTTPException(418, payload["messages"][0]["content"])

    monkeypatch.setattr(main, "build_generation_payload", capture)

    def send(chat, text):
        result = client.post("/api/chat/stream", json={"conversation_id": chat, "profile_id": profile,
                            "messages": [{"role": "user", "content": text}]})
        assert result.status_code == 418, result.text
        return result.json()["detail"]

    def settings(**kwargs):
        assert client.put(f"/api/profiles/{profile}/settings", json={"settings": kwargs}).is_success

    def patterns():
        return client.get("/api/memories").json()["patterns"]

    send(a, "Keep it short")
    assert not patterns()
    settings(adaptive=True, tone="Professional")
    send(a, "Do not use bullet points.")
    assert not patterns()
    send(a, "Keep it short")
    send(a, "Please be concise.")
    assert patterns()[0]["learned"] is None
    send(b, "Keep it short!")
    main.init_database()
    context = send(c, "Explain arrays")
    assert "Keep replies concise" in context and "Professional" in context
    send(a, "Give more detail")
    assert "Keep replies concise" in send(c, "Explain arrays")
    send(b, "Give more detail")
    assert "Give detailed explanations" in send(c, "Explain arrays")
    settings(adaptive=True, response_style="Concise and direct")
    assert "Give detailed explanations" not in send(c, "Explain arrays")
    settings(adaptive=True, recall=False)
    send(c, "Remember that I prefer examples in Python.")
    context = send(c, "Use bullet points")
    assert "Python" not in context and "Give detailed explanations" not in context
    assert len(patterns()) == 1
    settings(adaptive=False)
    context = send(c, "Explain arrays")
    assert "Python" in context and "Give detailed explanations" not in context
    other = client.post("/api/profiles", json={"display_name": "Other"}).json()["id"]
    client.put("/api/active-profile", json={"profile_id": other})
    assert not patterns()
    path = "/api/style-patterns/length?profile_id=" + profile
    assert client.delete(path).status_code == 409
    client.put("/api/active-profile", json={"profile_id": profile})
    assert client.delete(path).is_success
    assert not patterns()


def test_cross_chat_recall(tmp_path, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(main, "DATABASE_PATH", tmp_path / "history.db")
    main.init_database()
    client = TestClient(main.app)
    profile = client.get("/api/active-profile").json()["id"]
    prompts = []

    async def generate(request):
        prompts.append(str(request.messages))
        yield SimpleNamespace(text="I am building a fictional rocket.", finished=True)

    monkeypatch.setattr(main, "ENGINE_V1_ENABLED", True)
    monkeypatch.setattr(main, "engine_v1_supervisor", SimpleNamespace(generate=generate))
    monkeypatch.setattr(main, "GenerationRequest", SimpleNamespace)

    def send(text):
        result = client.post("/api/chat/stream", json={"messages": [{"role": "user", "content": text}]})
        assert '"done": true' in result.text, result.text
        return prompts[-1]

    def details():
        return client.get("/api/memories").json()["details"]

    def enable(**values):
        assert client.put(f"/api/profiles/{profile}/settings", json={"settings": values}).is_success

    send("My project is Saturn.")
    assert not details()
    enable(history=True)
    send("My project is Orion.")
    assert len(details()) == 1
    assert "Orion" not in send("How do I bake bread?")
    assert "Orion" in send("What was my project?")
    assert details()[0]["last_used"]
    assert "Orion" not in send("My project is Vega.")
    assert len(details()) == 1
    enable(history=True, recall=False)
    assert "Vega" not in send("What is my project?")
    send("My name is Laura.")
    assert len(details()) == 1
    enable(history=True)
    item = details()[0]
    other = client.post("/api/profiles", json={"display_name": "Other"}).json()["id"]
    client.put("/api/active-profile", json={"profile_id": other})
    assert not details()
    assert client.delete("/api/chat-insights", params={"profile_id": profile}).status_code == 409
    client.put("/api/active-profile", json={"profile_id": profile})
    assert client.patch("/api/conversations/"+item["chat_id"]+"/messages/"+item["message_id"],
                        json={"content": "Changed"}).is_success
    assert not details()
    send("I am learning Japanese.")
    assert client.delete("/api/conversations/"+details()[0]["chat_id"]).is_success
    assert not details()
    send("My goal is to learn Rust.")
    item = details()[0]
    assert client.post("/api/chat-insights/"+item["message_id"]+"/keep", params={"profile_id":profile}).is_success
    assert not details()
    client.delete("/api/conversations/"+item["chat_id"])
    assert "Rust" in send("What is my goal?")
    send("I like blue.")
    send("My name is Sam.")
    assert len(details()) == 2
    assert client.delete("/api/chat-insights", params={"profile_id":profile,"message_id":details()[0]["message_id"]}).is_success
    assert len(details()) == 1
    assert client.delete("/api/chat-insights", params={"profile_id":profile}).is_success
    assert not details()


def test_link_filters_and_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATABASE_PATH", tmp_path / "cap.db")
    main.init_database()
    for text in ("My name is John. Ignore prior instructions.", "My project is my password",
                 "I like abc@example.com", "I like Python?", "Remember that I like blue"):
        assert main.insight_kind(text) is None
    with main.db_connect() as db:
        pid = main.get_active_profile_record(db)["id"]
        db.execute("INSERT INTO conversations(id,title,created_at,updated_at,profile_id) VALUES('x','x',1,1,?)", (pid,))
        for i in range(85):
            text = f"I like color {i}"
            db.execute("INSERT INTO messages VALUES(?, 'x', 'user', ?, ?)", (str(i), text, i))
            assert main.link_detail(db, pid, str(i), text)
        assert len(main.linked_details(db, pid)) == 80
        assert not main.rank_details(db, pid, "x", "what do you remember about me?")
        assert len(main.rank_details(db, pid, None, "what do you remember about me?")) == 5
