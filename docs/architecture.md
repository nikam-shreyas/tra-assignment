# Architecture Overview

This document describes the **current** state of the system: what is built, why it is built that way, and what is still missing. The retrieval stack is complete and measured. The generation path is not — `api/chat.py` is still the original starter placeholder.

## System context

```text
┌─────────────┐     HTTP/JSON      ┌──────────────┐
│  Next.js UI │ ─────────────────► │   FastAPI    │
│  (browser)  │ ◄───────────────── │   backend    │
└─────────────┘                    └──────┬───────┘
                                          │
                          ┌───────────────┼────────────────┐
                          v               v                v
                    Dense retrieval    LLM client     Markdown KB
                    (embeddings +      (mock; real     (app/data,
                     in-proc index)     one is TODO)    6 files)
```

## Backend service graph

How the modules actually call each other today. Boxes marked `TODO` do not exist yet or raise `NotImplementedError`.

```text
                        ┌──────────────────────────┐
                        │ app/main.py              │
                        │ FastAPI app, CORS,       │
                        │ GET /health              │
                        └────────────┬─────────────┘
                                     │ include_router
                                     v
                        ┌──────────────────────────┐
       ┌────────────────┤ app/api/chat.py          ├──────────────────┐
       │                │ POST /api/chat           │                  │
       │                │ PLACEHOLDER — see below  │                  │
       │                └──────────────────────────┘                  │
       │ get_retriever()                              get_llm_client()│
       v                                                              v
┌─────────────────────────────────────────┐    ┌────────────────────────────┐
│ services/retrieval.py                   │    │ services/llm.py            │
│  KnowledgeBase — load + chunk corpus    │    │  LLMClient (ABC)           │
│  Retriever.ensure_ready()               │    │  MockLLMClient      built  │
│  Retriever.retrieve(query, k)           │    │  OpenAICompatible   TODO   │
└───┬───────────────┬───────────────────┬─┘    └────────────────────────────┘
    │               │                   │
    │               │                   │ add_many() / search(qvec, k)
    │               │                   v
    │               │   ┌───────────────────────────────────┐
    │               │   │ services/vectorstore.py           │
    │               │   │  InMemoryVectorStore — flat cosine│
    │               │   │  fingerprint / load_cache / save  │
    │               │   └───────────────┬───────────────────┘
    │               │                   │ JSON, write-then-rename
    │               │                   v
    │               │            backend/.cache/embeddings.json
    │               │
    │               │ embed(chunks) at startup, embed_one(query) per request
    │               v
    │   ┌───────────────────────────────────┐
    │   │ services/embeddings.py            │
    │   │  Embedder (ABC)                   │
    │   │  OpenAIEmbedder   → HTTPS /v1     │
    │   │  HashingEmbedder  → tests only    │
    │   └───────────────────────────────────┘
    │
    │ load_document() / chunk_document()
    v
┌───────────────────────────────────┐
│ services/chunking.py              │──uses──►┌──────────────────────────┐
│  front-matter parse               │         │ services/text.py         │
│  strip H1 + disclaimer blockquote │         │  sanitize_user_text      │
│  split on `##`, merge < 12 tokens │         │  tokenize / slugify      │
└───────────────┬───────────────────┘         └──────────────────────────┘
                │ reads *.md
                v
        app/data/documents/   6 documents → 45 chunks
```

Not on this graph because they do not exist yet: `services/sessions.py`, `services/prompt.py`, `services/citations.py`.

## Retrieval: why dense, not keyword

A TF-IDF keyword retriever was implemented first, measured against the calibration set in `backend/tests/fixtures/scope_queries.py`, and then **deleted**. It could not tell an in-scope question from a junk one:

| Retriever | Junk query `"what time is it"` | Real query `"I got a notice from the IRS"` | Separation |
| --- | --- | --- | --- |
| TF-IDF | 0.884 | 0.127 | **-0.757** (inverted) |
| `text-embedding-3-small` | max out-of-scope **0.200** | min in-scope **0.332** | **+0.132** |

Embedding top-1 document accuracy on the calibration set: **11/12**.

That measured margin is the entire justification for the thresholds in `config.py`. `tests/test_retrieval.py` re-asserts the separation, so editing a document or swapping models fails a test instead of silently loosening the scope gate.

## Ingestion pipeline

```text
app/data/documents/*.md
   → parse_front_matter()        id, title, category, source, last_updated
   → strip_boilerplate()         drop the H1 and the shared disclaimer blockquote
                                 (identical in every file; leaving them in pulls
                                  every preamble chunk toward the same score)
   → split on `##` headings      one section = one self-contained answer
   → merge sections < 12 tokens  into the previous section (or the next, if first)
   → Chunk(id = "<doc-id>#<slug>", doc_title, heading, text)
   → embed "<doc_title>\n<heading>\n\n<text>"
```

Result: **45 chunks from 6 documents**.

## Embeddings

- Provider: OpenAI `text-embedding-3-small` (`OpenAIEmbedder`), batched, with one retry on 5xx/429 and no retry on other 4xx.
- `Embedder` is an ABC, mirroring the existing `LLMClient` ABC.
- `HashingEmbedder` is a **test double only, never a production fallback**. It is semantically blind — it cannot match "settle" to "compromise" — so standing it in at runtime would produce confident answers grounded in near-random chunks.
- `get_embedder()` raises `EmbeddingProviderNotConfiguredError` when nothing is configured. This is deliberate: retrieval is the only thing grounding the assistant, and a silently degraded retriever yields confident, ungrounded answers. Fail loudly beats degrade quietly.
- Vectors are L2-normalised at the provider boundary, so cosine similarity reduces to a dot product everywhere downstream.

## Vector store and cache

`InMemoryVectorStore` — a flat cosine index over pre-normalised vectors. Pure Python, no numpy.

| Property | Value |
| --- | --- |
| Scan cost per query | 45 × 1536 ≈ **69k multiply-adds** — well under a millisecond |
| Similarity | dot product (vectors already unit length) |
| Tie-break | on chunk id, so results are stable across runs and processes |
| Cache file | `backend/.cache/embeddings.json` |
| Cache key | SHA-256 fingerprint of `model_id` + every chunk id and text |
| Write strategy | write to `.tmp`, then `replace()` — an interrupted write can't leave a half-valid file |
| Corrupt cache | logged and ignored; re-embedding is recoverable, a startup crash is not |

Any document edit, added/removed chunk, or model change changes the fingerprint and auto-invalidates the cache. A vector database would add infrastructure without buying anything at this size; the interface is narrow enough that swapping one in touches only `vectorstore.py`.

## Scope gate

Cosine score of the top chunk drives a three-band decision. The thresholds are `retrieval_grounded_score = 0.30` and `retrieval_refuse_score = 0.25`, both sitting inside the measured 0.200 / 0.332 gap.

```text
                    retrieve(message, top_k = 4)
                              │
                    top score = results[0].score
                              │
        ┌─────────────────────┼─────────────────────┐
        │                     │                     │
   score >= 0.30       0.25 <= score < 0.30    score < 0.25
        │                     │                     │
        v                     v                     v
 answer from context   general tax knowledge   refuse immediately
 grounded = true       grounded = false        NO LLM CALL
 cite sources          no citations            (cost control)
        │                     │                     │
        └──────────┬──────────┘                     │
                   v                                v
            LLM.generate()                    canned refusal
              [TODO]                             [TODO]
```

The bottom band refusing **before** the LLM call is the point: out-of-scope traffic costs nothing and cannot produce a hallucinated tax answer.

## Backend layout

| Path | Role | State |
| --- | --- | --- |
| `app/main.py` | FastAPI app, CORS, `GET /health` | built |
| `app/api/chat.py` | `POST /api/chat` | **placeholder** — returns `"The AI assistant has not been implemented yet."` |
| `app/models/chat.py` | `ChatRequest`, `ChatResponse`, `Source` | starter shape, unchanged |
| `app/config.py` | Settings, absolute path resolution, calibrated thresholds | built |
| `app/services/text.py` | sanitisation, tokenisation, slugs | built |
| `app/services/chunking.py` | `Document`, `Chunk`, front matter, `##` splitting | built |
| `app/services/embeddings.py` | `Embedder` ABC, `OpenAIEmbedder`, `HashingEmbedder` | built |
| `app/services/vectorstore.py` | `InMemoryVectorStore`, fingerprint, disk cache | built |
| `app/services/retrieval.py` | `KnowledgeBase`, `Retriever` | built |
| `app/services/llm.py` | `LLMClient` ABC, `MockLLMClient` | `OpenAICompatibleLLMClient.generate()` raises `NotImplementedError` |
| `app/services/sessions.py` | conversation memory | **not built** |
| `app/services/prompt.py` | prompt construction | **not built** |
| `app/services/citations.py` | chunk → `Source` mapping | **not built** |
| `app/data/documents/` | 6 Markdown knowledge-base files | built |

`tokenize()` is no longer a scoring function. It survives as the "does this query carry any signal at all?" guard that rejects empty and stopword-only input *before* the vector search — an empty query would still return a nearest neighbour with a plausible-looking score.

## Not yet built

Stated plainly so nothing here reads as implemented:

- **`api/chat.py`** is the untouched starter placeholder. It instantiates the retriever and LLM client, uses neither, and returns a hardcoded string with no sources.
- **`OpenAICompatibleLLMClient.generate()`** raises `NotImplementedError`. Only `MockLLMClient` produces text.
- **Sessions**, **prompt builder**, and **citation mapper** modules do not exist.
- Retrieval is never warmed at startup — `Retriever.ensure_ready()` runs lazily on first use.

## Planned session design (NOT IMPLEMENTED)

Design settled, code not written. `config.py` already carries the settings (`session_ttl_seconds`, `session_absolute_max_seconds`, `session_store_max`, `session_lock_timeout_seconds`, `max_turns`).

| Concern | Planned approach |
| --- | --- |
| Identity | `X-Session-Id` + `X-Session-Key` request headers |
| Key storage | only the SHA-256 hash is stored; compared with `secrets.compare_digest` |
| Failure mode | uniform `401` for unknown id / wrong key / expired, so session ids cannot be enumerated |
| Expiry | 1h sliding idle window, 8h absolute cap regardless of activity |
| Concurrency | one `asyncio.Lock` per session — the LLM call sits between "read history" and "append turn", so two in-flight requests would otherwise interleave and lose a turn |

## Known limitations

- **Single-worker only.** The vector store and the planned session store are process-local. `uvicorn --workers 2` gives each worker its own copy and breaks session continuity.
- **A network call on every request.** The corpus is embedded once and cached, but the *query* embedding is a live API call, so provider latency and outages are on the request path.
- **Restart to reload.** The knowledge base is loaded and chunked once at startup; editing a document has no effect until the process restarts (the embedding cache does invalidate itself correctly on that restart).
- **No conversational retrieval.** Only the latest user message is embedded. A follow-up like "what about that?" retrieves nothing and falls straight into the refuse band.
- **Citation mapping will be structural, not semantic.** It can only report which chunks were *supplied* to the model, not which ones the answer actually used — it cannot detect a model citing a chunk it ignored.

## Frontend

- `app/page.tsx` — landing shell (branding, disclaimer)
- `components/Chat.tsx` — conversation state, loading/error, clear
- `lib/api.ts` — `POST /api/chat` client

No streaming. Streaming remains a natural follow-on once generation exists.
