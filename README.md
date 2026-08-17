# TRA Tax Resolution Assistant

Informational AI chatbot for **Tax Relief Advocates (TRA)**.

Users ask common tax-resolution questions and receive answers grounded in a local
Markdown knowledge base, with citations pointing at the passages used. The
product is explicitly **not** a substitute for professional tax or legal advice.

---

## Project Overview

| Layer | Stack |
| --- | --- |
| Frontend | Next.js, React, TypeScript |
| Backend | Python, FastAPI, Pydantic |
| Knowledge base | Local Markdown documents, chunked on `##` headings |
| Retrieval | Dense — OpenAI embeddings, in-memory cosine index, disk-cached |
| AI | Provider-agnostic `LLMClient` / `Embedder` abstractions |

No vector database, no new dependencies beyond what the starter shipped with.
At 45 chunks a flat in-memory index answers a query in well under a millisecond.

**Working**

- Grounded answers with real citations, drawn from the knowledge base
- Three-band relevance gate that refuses off-topic questions **without calling the model**
- Multi-turn conversations, isolated per session
- Session identification with hashed keys, sliding expiry and uniform failures
- Rate limiting on session creation and a lifetime turn cap per session
- 397 tests, including a live calibration guard on the relevance thresholds

**Not built**

- Streaming responses
- Query rewriting from history (a bare follow-up like "what about that?" retrieves nothing)
- Persistent storage — sessions and vectors are process-local
- Auth, observability, evaluation harness

---

## Requirements

- Python 3.11+ (3.12 recommended)
- Node.js 20+ (22 recommended)
- **An embedding provider API key.** This is not optional. Retrieval is the only
  thing grounding an answer, so the app refuses to start without one rather than
  degrading into something that produces confident, unsourced answers about
  someone's taxes.

---

## Running Locally

### 1. Configure

```bash
cp .env.example backend/.env
# then edit backend/.env and set OPENAI_API_KEY
```

`LLM_PROVIDER=openai` must be set explicitly. A key alone will not switch the
app on — otherwise an `OPENAI_API_KEY` sitting in someone's shell would start
billing them the moment they ran the demo.

### 2. Backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

> **Run single-worker.** Sessions and rate-limit counters live in process
> memory. Under `--workers 2` a request lands on whichever worker the balancer
> picks, so sessions fail roughly half the time and the effective rate limit
> doubles. The `SessionStore` protocol exists so a Redis-backed implementation
> is a one-file swap.

- Health: <http://localhost:8000/health>
- OpenAPI docs: <http://localhost:8000/docs>

Tests:

```bash
cd backend && source .venv/bin/activate && pytest
```

Most of the suite runs offline with no key. The calibration tests in
`tests/test_retrieval.py` call the real embedding provider and skip themselves
when no credentials are configured.

### 3. Frontend

```bash
cd frontend
npm install
npm run dev
```

<http://localhost:3000>

---

## How a request works

```text
sanitize → authenticate session → turn cap → session lock → load history
   → retrieve top-k chunks → SCOPE GATE → build prompt → LLM → map citations
   → append turn → respond
```

The scope gate sits **before** the model, and that ordering is the point: an
off-topic question returns a deterministic refusal without spending a token.

Retrieval scores are cosine similarities, normalised to a 0–1 band:

| Score | Behaviour |
| --- | --- |
| `>= 0.30` | Answer from the retrieved passages and cite them. `grounded: true` |
| `>= 0.25` | Weak match — answer from general public tax knowledge, **no context to cite**. `grounded: false` |
| `< 0.25` | Out of scope — refuse, suggest a representative, never call the model |

Those thresholds were calibrated, not guessed. A TF-IDF keyword retriever was
built first and measured against the same query set; it could not separate the
two sets at all (junk query `"what time is it"` scored **0.884** while a genuine
`"I got a notice from the IRS"` scored **0.127**). Embeddings separate them with
a margin of **+0.132**, which is what makes the gate a real control. The
calibration set lives in `backend/tests/fixtures/scope_queries.py` and a test
asserts the separation still holds, so editing a document or swapping models
fails loudly instead of silently loosening the gate.

More detail: [`docs/architecture.md`](docs/architecture.md).

---

## API

### `POST /api/session`

Mints a conversation. Rate limited to 5 per minute per client address.

```json
{
  "session_id": "…",
  "session_key": "…",
  "expires_at": "2026-08-16T12:00:00Z"
}
```

`session_key` is returned **once**. Only a SHA-256 hash of it is stored.

### `POST /api/chat`

Headers: `X-Session-Id`, `X-Session-Key`.

```json
{ "message": "What is an IRS payment plan?" }
```

```json
{
  "answer": "An IRS payment plan … over time instead of all at once [1].",
  "sources": [
    {
      "id": "payment-plans#irs-payment-plans",
      "doc_id": "payment-plans",
      "title": "IRS Payment Plans",
      "heading": "IRS Payment Plans",
      "snippet": "An IRS payment plan (also called an installment agreement)…"
    }
  ],
  "grounded": true
}
```

`sources` lists only passages the answer actually **cited** — retrieved but
uncited chunks are dropped, and the surviving `[n]` markers are renumbered so
they index this list. `grounded: false` means the answer came from general
knowledge or was a refusal, and carries no citations.

| Status | Meaning |
| --- | --- |
| `401` | Session missing, unknown, wrong key, or expired — **all identical by design** |
| `422` | Message empty or over `MAX_MESSAGE_CHARS` |
| `429` | Session rate limit, session turn cap, or a concurrent request on the same session |
| `503` | Retrieval or the model provider is unavailable |

---

## Security notes

- **Sessions are not authentication.** They separate one conversation from
  another; they do not identify a person. TLS is assumed in transit.
- **401s are deliberately undifferentiated.** Unknown id, wrong key and expired
  session return byte-identical bodies and do the same work, so live session ids
  cannot be enumerated or timed out.
- **Rate limiting keys on IP, which is weak.** Users behind one NAT share a
  bucket; an attacker with an address pool gets one each. This raises the cost of
  abuse, it does not prevent it — per-IP limiting at the edge is the real
  control. `X-Forwarded-For` is only trusted when `TRUST_FORWARDED_FOR=true`,
  because when the app is exposed directly that header is caller-controlled.
- **Prompt injection.** Retrieved context lives in the server-owned system
  message and the user's text stays in its own message, so a question containing
  `</context>` has no delimiter to break out of. The system prompt is a module
  constant and nothing a client sends can reach it.
- **Citations are structural, not semantic.** The mapper verifies that a cited
  passage was in the prompt. It cannot verify that the passage supports the
  sentence attached to it.

---

## Knowledge base

Six Markdown documents in `backend/app/data/documents/`, split into 45 chunks:
payment plans, offer in compromise, tax debt collection, required documents,
penalties and interest, and escalation to a human representative.

These are **mock demo content**, not authoritative guidance. The corpus is
loaded once at startup; editing a document requires a restart, and doing so
invalidates the embedding cache automatically.

---

## Disclaimer

For interview / demonstration purposes only. Does not provide tax, legal, or
financial advice.
