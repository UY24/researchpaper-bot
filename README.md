## Researcher Bot (Two-Page+ Paper Generator)

A small, reliable **RAG** pipeline that turns a topic into a structured research paper (2+ pages) with **exact sentence-level citations** from **open-access PDFs**.
Stack: **FastAPI** backend, **Streamlit** UI, **OpenAI** (embeddings + generation), optional **GROBID** (Docker) for high-quality PDF parsing.
No database required; embeddings live **in memory** per request.

### What it does (flow)

1. **Discover** OA PDFs (OpenAlex first; OA-only direct links, recency filter).
2. **Download** with retries & denylist; return a **download report**.
3. **Parse** full text (GROBID if available → PyMuPDF/pdfminer fallback).
4. **Split** into citation-ready sentences (title + page + doi metadata).
5. **Embed & Retrieve** best evidence per section (cosine over normalized vectors).
6. **Compose** a structured paper (Title → Abstract → Intro → Lit Review → Methods → Results → Discussion → Conclusion → References) using **verbatim quotes** `[Title, p.X]`.

---

## Requirements

* Python **3.10+** (3.11/3.12 OK)
* pip, venv
* (Optional) **Docker** to run GROBID locally
* An **OpenAI API key**

---

## Quickstart

```bash
# 1) Clone & enter
git clone
cd researchpaper-bot

# 2) Create & activate venv
python3 -m venv .venv
source .venv/bin/activate

# 3) Install requirements
pip install -r requirements.txt

# 4) Create .env (copy the template below) and set your OPENAI_API_KEY
cp .env.example .env
nano .env

---

## Running the services


### Needs (Three terminals)

**Terminal 1 – Backend (FastAPI):**

```bash
source .venv/bin/activate
uvicorn app.api:api --host 0.0.0.0 --port 8000 --reload --env-file .env
# Health check: http://localhost:8000/health
# Swagger:      http://localhost:8000/docs
```

**(Optional) Terminal 2 - Start GROBID (Docker) in another terminal:**

```bash
docker run -it --rm -p 8070:8070 lfoppiano/grobid:0.7.3
# API: http://localhost:8070/api/isalive (the backend checks this automatically)
```
use below code to check if GROBID is working
```bash
curl -s http://localhost:8070/api/isalive
```

**Terminal 3 – Streamlit UI:**

```bash
source .venv/bin/activate
streamlit run app/streamlit_app.py
# UI: http://localhost:8501
```

---

## Using the app

1. Open **[http://localhost:8501](http://localhost:8501)**
2. Enter a topic (e.g., “NVIDIA stock rise in the last 2 years”).
3. The UI calls `POST /generate` → you’ll see the paper, **papers used**, and the **download report**.
4. Use the “Download Markdown” button if shown.

---

## Key files (2–3 line tour)

* `app/api.py` – FastAPI routes: `/health`, `/generate`. Orchestrates: discover → download → parse → preprocess+embed → retrieve per section → compose → return paper + reports.
* `app/discovery.py` – Queries OpenAlex (and optionally S2), **OA-only direct PDFs**, recency filter, host denylist. Returns `DocMeta`.
* `app/downloader.py` – Robust PDF downloads (retry, timeout, UA), saves to `data/pdfs/`, returns **download\_report**.
* `app/parse_pdf.py` – Parse via **GROBID** (if up) → PyMuPDF → pdfminer; sentence splitter; outputs `SentenceRow` with title/page/doi.
* `app/llm.py` – OpenAI wrapper: **batched embeddings** with token budgeting (+ retries/timeouts) and **chat** for generation.
* `app/formatter.py` – Normalizes headings/order; preserves citations.
* `app/models.py` – `DocMeta`, `SentenceRow` dataclasses / Pydantic models shared across stages.
* `app/streamlit_app.py` – Minimal UI to submit topic, view paper & reports, export Markdown.
* `requirements.txt` – Pinned dependencies.
* `data/pdfs/` – Downloaded PDFs (for audit & re-runs).

---

## Common knobs

* **Length**: `TARGET_WORDS` (raise to 1400–1700 for longer drafts).
* **Evidence breadth**: `K_PER_SECTION` (e.g., 8–12).
* **Recency**: `RECENCY_YEARS` (e.g., 5–7).
* **Speed vs. recall**: lower `MAX_SENTENCES` and `K_PER_SECTION` to go faster.

---

## Troubleshooting

* **“No OA PDFs found”**: broaden your query; set `RECENCY_YEARS` higher; check network; some topics have scarce OA.
* **GROBID not used**: ensure the Docker container is running and `GROBID_URL` is reachable; the backend automatically falls back otherwise.
* **OpenAI 400 max tokens per request**: we already batch by tokens; if it happens on very large corpora, reduce `MAX_SENTENCES` or `EMBED_BATCH_TOKENS_MAX`.
* **Streamlit shows “Unknown error”**: check backend logs (`uvicorn`) and the `/generate` response status (Swagger helps).

---
