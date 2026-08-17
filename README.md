# TRA Tax Resolution Assistant

Informational AI chatbot starter for **Tax Relief Advocates (TRA)**.

Users can ask common tax-resolution questions and (once implemented) receive answers grounded in a small local knowledge base. The product is explicitly **not** a substitute for professional tax or legal advice.

This repository is intentionally incomplete. It is meant to feel like an internal project you inherited mid-build.

> **Note for interview organizers:** `docs/INTERVIEWER_NOTES.md` is for interviewers only. Remove it (or keep it in a private pack) before sharing the repo with candidates.

---

## Project Overview

| Layer | Stack |
| --- | --- |
| Frontend | Next.js, React, TypeScript |
| Backend | Python, FastAPI, Pydantic |
| Data | Local Markdown documents (no external database required) |
| AI | Provider-agnostic LLM abstraction + mock mode |

**Working today**

- Chat UI that calls the backend
- `GET /health`
- `POST /api/chat` (placeholder response)
- Knowledge-base documents on disk
- Retrieval + LLM service stubs
- A small pytest suite

**Not finished (by design)**

- Real answer generation grounded in documents
- Source selection / citation logic
- Production LLM provider integration
- Escalation to a human representative
- Auth, rate limiting, observability, evaluation, streaming, etc.

---

## Running Locally

### Prerequisites

- Python 3.11+ (3.12 recommended)
- Node.js 20+ (22 recommended)
- npm

### 1. Backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Backend URL: [http://localhost:8000](http://localhost:8000)

- Health: [http://localhost:8000/health](http://localhost:8000/health)
- OpenAPI docs: [http://localhost:8000/docs](http://localhost:8000/docs)

Run tests:

```bash
cd backend
source .venv/bin/activate
pytest
```

### 2. Frontend

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Frontend URL: [http://localhost:3000](http://localhost:3000)

### Optional: Docker Compose

```bash
docker compose up --build
```

Compose is provided for convenience. Separate local processes (above) are the primary workflow.

---

## Environment Variables

Copy `.env.example` and adjust as needed.

| Variable | Purpose |
| --- | --- |
| `LLM_PROVIDER` | `mock` (default) or an OpenAI-compatible provider key such as `openai` |
| `LLM_API_KEY` | API key for a real provider (leave empty for mock/demo mode) |
| `LLM_MODEL` | Model name |
| `LLM_BASE_URL` | Optional base URL for OpenAI-compatible APIs |
| `LLM_TIMEOUT_SECONDS` | Request timeout for LLM calls |
| `NEXT_PUBLIC_API_BASE_URL` | Frontend → backend base URL (default `http://localhost:8000`) |

The app is designed to run **without an API key** using mock mode.

Do not commit real credentials.

---

## Current Architecture

```text
Browser
   |
   v
Next.js (Chat UI)
   |
   v
FastAPI
   |
   +----> Retrieval Service  (loads local Markdown docs; ranking TODO)
   |
   +----> LLM Service        (mock works; real provider TODO)
   |
   v
Response { answer, sources[] }
```

More detail: [`docs/architecture.md`](docs/architecture.md)

---

## Knowledge Base

Sample documents live in `backend/app/data/documents/`:

- Payment plans
- Offer in Compromise
- Tax debt collection
- Required documents
- Penalties and interest
- Escalation to a human representative

These files are **mock training/demo content**, not authoritative guidance.

---

## API Contract (starting point)

`POST /api/chat`

Request:

```json
{
  "message": "What is an IRS payment plan?"
}
```

Response:

```json
{
  "answer": "...",
  "sources": [
    {
      "id": "payment-plans",
      "title": "IRS Payment Plans"
    }
  ]
}
```

You may change this contract if you believe a better design is appropriate—be ready to explain why.

---

## Interview Task

### Your Task

You are joining the engineering team responsible for an AI-powered tax-resolution assistant.

The current repository contains a partially implemented chatbot application.

Your task is to improve the application so that a user can ask a question and receive a useful answer grounded in the provided knowledge base.

You are free to modify the architecture and implementation.

You may use internet resources and AI coding assistants.

We are primarily interested in:

- How you approach the problem
- How you reason about tradeoffs
- How you use available tools
- How you structure the application
- How you debug problems
- How you think about production readiness

You do not need to implement every possible feature.

Prioritize the most important functionality and explain your decisions.

---

## Disclaimer

This application is for interview / demonstration purposes only. It does not provide tax, legal, or financial advice.
