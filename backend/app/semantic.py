"""Local sentence embeddings and extractive summaries. No remote inference."""
import hashlib
import logging
import os
import re
import threading
from pathlib import Path

LOG = logging.getLogger(__name__)
ROOT = Path(os.getenv("BRAHMA_MODEL_DIR", "D:/model")) / "brahma-memory-minilm"
MODEL = "model_quint8_avx2.onnx"
FILES = {MODEL: "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
         "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"}
LOCK = threading.RLock()
_encoder = None
_error = ""


def status():
    return {"ready": not _error and all((ROOT / name).is_file() for name in FILES),
            "folder": str(ROOT), "error": _error}


def migrate(db):
    db.execute("ALTER TABLE memories ADD COLUMN embedding BLOB")
    db.execute("ALTER TABLE chat_insights ADD COLUMN embedding BLOB")
    db.execute("""CREATE TRIGGER invalidate_note AFTER UPDATE OF content, status ON memories
        BEGIN UPDATE memories SET embedding=NULL WHERE id=NEW.id; END""")
    db.execute("""CREATE TABLE semantic_turns (
        user_id TEXT PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
        answer_id TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
        chat_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
        excerpts TEXT, vectors BLOB)""")
    db.execute("CREATE INDEX semantic_chat ON semantic_turns(chat_id)")
    db.execute("""CREATE TRIGGER unlink_turn AFTER DELETE ON chat_insights
        BEGIN DELETE FROM semantic_turns WHERE user_id=OLD.message_id; END""")
    db.execute("""CREATE TRIGGER invalidate_turn AFTER UPDATE OF content ON messages
        BEGIN DELETE FROM semantic_turns WHERE user_id=NEW.id OR answer_id=NEW.id; END""")


def encoder():
    global _encoder, _error
    with LOCK:
        if _encoder is None:
            import onnxruntime as ort
            from tokenizers import Tokenizer
            for name, digest in FILES.items():
                if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
                    raise ValueError("Embedding file checksum mismatch")
            tokenizer = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
            tokenizer.enable_truncation(max_length=256)
            tokenizer.no_padding()
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            _encoder = tokenizer, ort.InferenceSession(str(ROOT / MODEL), opts, providers=["CPUExecutionProvider"])
            _error = ""
        return _encoder


def embed(texts):
    import numpy as np
    tokenizer, session = encoder()
    results = []
    for start in range(0, len(texts), 12):
        tokens = [tokenizer.encode(t).ids for t in texts[start:start+12]]
        ids = np.zeros((len(tokens), max(map(len, tokens))), dtype=np.int64)
        for i, seq in enumerate(tokens):
            ids[i, :len(seq)] = seq
        mask = (ids != 0).astype(np.int64)
        hidden = session.run(None, {"input_ids": ids, "attention_mask": mask,
                                    "token_type_ids": np.zeros_like(ids)})[0]
        pooled = (hidden * mask[:, :, None].astype(np.float32)).sum(axis=1)
        results.append(pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-8))
    return np.vstack(results)


def passages(user, answer):
    parts = []
    for role, text in (("User", user), ("Assistant", answer)):
        text = re.sub(r'<think>.*?(?:</think>|$)', '', text, flags=re.S | re.I)
        text = re.sub(r'[\x60]{3}.*?(?:[\x60]{3}|$)', '', text, flags=re.S)
        pieces = []
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", text.strip()):
            sentence = sentence.strip()
            if not sentence:
                continue
            for offset in range(0, len(sentence), 420):
                part = sentence[offset:offset+420]
                if pieces and len(pieces[-1]) + len(part) < 220:
                    pieces[-1] += " " + part
                else:
                    pieces.append(part)
        for part in (pieces if len(pieces) <= 8 else pieces[:4] + pieces[-4:]):
            parts.append([role, part])
    return parts


def index_pending(db, pid):
    import json
    rows = db.execute("""SELECT t.user_id,u.content AS question,a.content AS answer
        FROM semantic_turns t JOIN conversations c ON c.id=t.chat_id
        JOIN messages u ON u.id=t.user_id JOIN messages a ON a.id=t.answer_id
        WHERE c.profile_id=? AND t.vectors IS NULL ORDER BY u.created_at DESC LIMIT 8""", (pid,)).fetchall()
    for row in rows:
        parts = passages(row["question"], row["answer"])
        vectors = embed([p[1] for p in parts]).tobytes() if parts else b""
        db.execute("UPDATE semantic_turns SET excerpts=?, vectors=? WHERE user_id=?",
                   (json.dumps(parts), vectors, row["user_id"]))
        db.commit()


def note_scores(db, pid, query, history):
    import numpy as np
    scores = {}
    sources = [("memories", "id", "SELECT id,content,embedding FROM memories WHERE profile_id=? AND project_id IS NULL AND status='active'")]
    if history:
        sources.append(("chat_insights", "message_id", """SELECT h.message_id,m.content,h.embedding
            FROM chat_insights h JOIN messages m ON m.id=h.message_id WHERE h.profile_id=?"""))
    for table, key, sql in sources:
        rows = db.execute(sql, (pid,)).fetchall()
        missing = [r for r in rows if r[2] is None]
        for start in range(0, len(missing), 24):
            batch = missing[start:start+24]
            vectors = embed([r[1] for r in batch])
            for r, vector in zip(batch, vectors):
                guard = " AND content=? AND status='active'" if table == "memories" else ""
                params = (vector.tobytes(), r[0], pid) + ((r[1],) if guard else ())
                db.execute(f"UPDATE {table} SET embedding=? WHERE {key}=? AND profile_id=?"+guard, params)
            db.commit()
        for row in db.execute(sql, (pid,)):
            if row[2]:
                score = float(np.frombuffer(row[2], np.float32) @ query)
                if score >= .38:
                    scores[row[0]] = score
    return scores


def summarize(parts, matrix):
    """Prefer central, distinct passages, with a small boost for decisions and recent turns."""
    import numpy as np
    center = matrix.mean(axis=0)
    relevance = matrix @ (center / max(np.linalg.norm(center), 1e-8))
    relevance += np.linspace(0, .12, len(parts))
    for i, (role, text) in enumerate(parts):
        relevance[i] += .09 * (role == "User") + .16 * bool(re.search(
            r"\b(decided|agreed|chosen|deadline|next step|goal|plan|resolved|blocked|todo)\b", text, re.I))
    chosen = []
    redundancy = np.zeros(len(parts))
    for _ in range(min(5, len(parts))):
        score = relevance - .55 * redundancy
        score[redundancy > .88] = -10
        idx = int(score.argmax())
        if score[idx] < -1:
            break
        chosen.append(idx)
        redundancy = np.maximum(redundancy, matrix @ matrix[idx])
    return "\n".join(f"{parts[i][0]}: {parts[i][1][:240]}" for i in sorted(chosen))


def records(db, pid, only=None):
    import json
    import numpy as np
    chats = db.execute("""SELECT c.id,c.title,c.updated_at,count(*) AS turns
        FROM conversations c JOIN semantic_turns t ON t.chat_id=c.id
        WHERE c.profile_id=? AND length(t.vectors)>0 AND (? IS NULL OR c.id=?)
        GROUP BY c.id ORDER BY c.updated_at DESC""", (pid, only, only)).fetchall()
    for chat in chats:
        parts, blocks = [], []
        for row in db.execute("""SELECT t.excerpts,t.vectors FROM semantic_turns t
                JOIN messages u ON u.id=t.user_id WHERE t.chat_id=? AND length(t.vectors)>0
                ORDER BY u.created_at""", (chat["id"],)):
            parts.extend(json.loads(row[0]))
            blocks.append(np.frombuffer(row[1], np.float32).reshape(-1, 384))
        if blocks:
            yield dict(chat), parts, np.vstack(blocks)


def run(connect, pid, query=None, chat_id=None, history=False):
    global _error
    empty = {"scores": {}, "hits": [], "summaries": []}
    if not all((ROOT / name).is_file() for name in FILES):
        return empty
    try:
        with LOCK, connect() as db:
            encoder()
            if history:
                index_pending(db, pid)
            if query is None:
                if history:
                    empty["summaries"] = [dict(c, content=summarize(parts, matrix))
                                          for c, parts, matrix in records(db, pid)]
                return empty
            vector = embed([query[-1800:]])[0]
            scores = note_scores(db, pid, vector, history)
            hits = []
            import json
            import numpy as np
            for doc in db.execute("SELECT name,parts,vectors FROM memory_files WHERE profile_id=?", (pid,)):
                sims = np.frombuffer(doc["vectors"], np.float32).reshape(-1,384) @ vector
                parts = json.loads(doc["parts"])
                for idx in sims.argsort()[-2:]:
                    if sims[idx] >= .27 or doc["name"].casefold() in query.casefold():
                        hits.append((max(.4,float(sims[idx])), "file:"+doc["name"], "File "+doc["name"]+" #"+str(idx+1), parts[idx]))
            if history:
                for chat, parts, matrix in records(db, pid):
                    sims = matrix @ vector
                    idx = int(sims.argmax())
                    same = chat["id"] == chat_id
                    if chat["turns"] >= 4 and (same or sims[idx] >= .40):
                        label = "Earlier in this chat" if same else "Related conversation summary"
                        hits.append((.47 if same else float(sims[idx])-.02, chat["id"], label, summarize(parts, matrix)))
                    if sims[idx] >= .40 and (not same or chat["turns"] >= 4):
                        role, passage = parts[idx]
                        hits.append((float(sims[idx]), chat["id"], "Past "+role.lower(), passage))
            return {"scores": scores, "hits": sorted(hits, reverse=True)[:4], "summaries": []}
    except Exception:
        _error = "Semantic memory unavailable. Check the model files and restart."
        LOG.exception("Semantic memory unavailable")
        return empty


def extract_text(name, data):
    import io
    import json
    import zipfile
    from xml.etree import ElementTree
    ext = Path(name).suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        pdf = PdfReader(io.BytesIO(data))
        if pdf.is_encrypted or len(pdf.pages) > 100:
            raise ValueError("Choose an unlocked PDF with at most 100 pages.")
        text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    elif ext == ".docx":
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            info = archive.getinfo("word/document.xml")
            if info.file_size > 8000000:
                raise ValueError("Document too large.")
            root = ElementTree.fromstring(archive.read(info))
            text = "\n".join("".join(t.text or "" for t in para.findall(".//{*}t"))
                             for para in root.findall(".//{*}p"))
    elif ext in {".txt", ".md", ".csv", ".json", ".log", ".py", ".ts", ".js", ".cpp"}:
        text = data.decode("utf-8-sig")
    else:
        raise ValueError("Unsupported file format.")
    text = text.strip()
    if not text or "\0" in text or len(text)>120000:
        raise ValueError("Use a document with selectable text and up to 120,000 characters.")
    return text


def prepare_file(name, data):
    import json
    text = extract_text(name, data)
    with LOCK:
        tokenizer, _ = encoder()
        # Keep overlapping windows within the encoder's token budget.
        parts = []
        start = 0
        while start < len(text):
            window = text[start:start+750]
            offsets = tokenizer.encode(window, add_special_tokens=False).offsets
            end = offsets[219][1] if len(offsets)>220 else len(window)
            if window[:end].strip():
                parts.append(window[:end].strip())
            if start+end >= len(text):
                break
            start += max(1,end-min(80,end//5))
            if len(parts)>600:
                raise ValueError("Split this document into smaller files.")
        return json.dumps(parts), embed(parts).tobytes(), len(parts)
