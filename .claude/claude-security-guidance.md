# Project security guidance

<!--
Read by the Security Guidance plugin's AI reviews, together with the user-wide
~/.claude/claude-security-guidance.md. Describe this project's threat model in
plain language. Never put secrets here: the file is sent with every review.
-->

## Assets and trust boundaries

- The platform processes documents for defense and military use cases. Uploaded
  documents, the knowledge graph built from them, and their classification
  labels are sensitive.
- Untrusted inputs: uploaded files of every supported type, directory-watcher
  files, HTTP requests, and LLM output (extraction, summaries, translations).
- Services are expected to run without internet access.

## Rules for this repository

- ArcadeDB queries take parameters. Where the query language cannot (type and
  property names), validate the identifier against an allow list.
- Changes must not weaken curator approval of patches. The graph ingest routes
  currently write without it.
- Never log document content, credentials, or tokens at info level.
- Secrets come from the environment, never from code or images.
- Database access goes through parameterized queries or the ORM.
