# Local semantic memory in Brahma Desk 1.0.4

Open Memory → Personalization → Memory. Enable Use saved memories and Semantic memory. Enable Reference other chats for future conversation indexing. Each profile has its own settings and library.

The configured model folder needs a brahma-memory-minilm subfolder. This computer uses D:\model\brahma-memory-minilm. The installer leaves these weights separate. The CPU encoder checks the SHA-256 values in backend/app/semantic.py before loading tokenizer.json and model_quint8_avx2.onnx. Missing or invalid files leave ordinary keyword recall available.

## Memory sources

- Saved notes are searchable by meaning. Pausing or editing a note invalidates its vector.
- From chats contains linked personal details. Summaries uses a separate index of completed exchanges collected while enabled. It can include sensitive content and inaccurate assistant statements. Summary passages are selected by topic similarity, diversity, recency and decision cues. Code fences and thinking blocks are skipped. Very long turns are sampled. No older chat archive is silently indexed.
- Files imports one trusted file at a time. Text extraction supports UTF-8 text, Markdown, CSV, JSON, logs, common source files, DOCX body paragraphs and unlocked PDFs with selectable text. Limits are 5 MB, 120,000 extracted characters, 100 PDF pages and 600 passages. Scans need OCR elsewhere. Use a descriptive filename and mention it in a question to target that document.

Turning off recall pauses use. To remove data, clear summaries, forget linked details, remove files and delete saved notes separately. Deleting a chat removes its linked summary data. Removing an import leaves the original file and any quotes in existing chats intact. Profiles share a local SQLite database and are intended for organization within one trusted desktop account.

The encoder uses 384-dimensional normalized vectors and exact cosine comparisons. Retrieval is approximate in meaning and may miss matches. Search time grows with indexed material. Replies depend on the selected chat model and available context.
