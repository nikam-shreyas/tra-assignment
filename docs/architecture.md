# Architecture Overview

This document describes the **current** starter architecture. Candidates are expected to evolve it.

## System context

```text
┌─────────────┐     HTTP/JSON      ┌──────────────┐
│  Next.js UI │ ─────────────────► │   FastAPI    │
│  (browser)  │ ◄───────────────── │   backend    │
└─────────────┘                    └──────┬───────┘
                                          │
                          ┌───────────────┼───────────────┐
                          v               v               v
                   Retrieval stub    LLM stub      Markdown KB
                   (local files)     (mock/real)   (app/data)
```

## Frontend

- `app/page.tsx` — landing shell (branding, disclaimer)
- `components/Chat.tsx` — conversation state, loading/error, clear
- `lib/api.ts` — `POST /api/chat` client

No streaming is implemented. Streaming is a natural follow-on improvement.

## Backend

| Path | Role |
| --- | --- |
| `app/main.py` | FastAPI app, CORS, `/health` |
| `app/api/chat.py` | `POST /api/chat` (placeholder answer today) |
| `app/models/chat.py` | Request/response models |
| `app/services/retrieval.py` | Document loading + `Retriever.retrieve()` |
| `app/services/llm.py` | `LLMClient` abstraction + mock client |
| `app/config.py` | Settings via environment variables |
| `app/data/documents/` | Local knowledge base |

## Design notes intentionally left open

- How documents should be selected for a question
- How prompts should be constructed
- How sources should be chosen and displayed
- Whether the API contract should grow (confidence, warnings, escalation flags, etc.)
- How failures (LLM timeout, empty retrieval) should be handled

## Non-goals of the starter

The starter deliberately omits databases, queues, vector infrastructure, auth providers, and heavy AI frameworks so the problem stays approachable in a short interview window.
