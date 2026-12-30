# Document Intelligence RAG

A PDF question-answering system built with Python, Google Gemini, Pinecone, and Streamlit.

Upload PDF files. The app extracts text page by page, splits it into chunks, creates embeddings with Gemini, and stores them in Pinecone. When you ask a question, the app finds the most similar chunks and asks Gemini to answer **only from those chunks**. Each answer shows the source file names and page numbers. Follow-up questions use the recent conversation.

**Live demo:** <https://document-intelligence-ragghhj.streamlit.app/> (read-only public demo)<br>
**Repository:** <https://github.com/vanshi13rathore/document-intelligence-rag>

[![CI](https://github.com/vanshi13rathore/document-intelligence-rag/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/vanshi13rathore/document-intelligence-rag/actions/workflows/ci.yml)

## Screenshots

These screenshots show the current live public demo at <https://document-intelligence-ragghhj.streamlit.app/>.

### Workspace overview

![Workspace overview of the live demo](docs/screenshots/01-home-desktop.png)

### Handbook answer with page-level citations

![Handbook answer with page citations and sources](docs/screenshots/02-handbook-answer.png)

### OS study PDF answer (selected-document scope)

![OS answer about processes and threads with page citations](docs/screenshots/03-os-answer.png)

### DSA study PDF answer

![Linked list answer with page citations](docs/screenshots/04-dsa-answer.png)

### Refusal when the selected document does not cover the topic

![Refusal answer with no citations and no sources](docs/screenshots/05-refusal.png)

### Mobile layout

<img src="docs/screenshots/06-mobile-answer.png" alt="Mobile layout with an answer and sources" width="320">

## Example questions and answers

These examples were observed on the live public demo. Answers are generated from the retrieved excerpts, so the wording can change between runs. The demo limits each question to the selected document.

| Selected document | Question | Observed result |
|---|---|---|
| `public-demo-handbook.pdf` | What are the library opening hours? | Correct hours: Monday to Thursday 9:00 AM to 8:00 PM, Friday and Saturday 9:00 AM to 5:00 PM, Sunday closed, and closed on public holidays. Each fact cites `[public-demo-handbook.pdf, page 1]`. The Sources panel lists pages 1, 3, and 2. |
| `os.pdf` | What is the difference between a process and a thread? | Explanatory answer with citations `[os.pdf, page 113]`, `[os.pdf, page 38]`, and `[os.pdf, page 169]`. The Sources panel lists pages 169, 113, 168, and 38. |
| `sample.pdf` | Explain linked lists. | Structured answer about nodes, head and tail pointers, and complexity, with citations `[sample.pdf, page 20]`, `[sample.pdf, page 21]`, and `[sample.pdf, page 28]`. The Sources panel lists pages 20, 21, 29, and 28. |
| `sample.pdf` | Explain binary search. | The answer says the uploaded documents do not contain enough information to fully explain binary search, and cites the page that mentions it (`[sample.pdf, page 88]`). |
| `public-demo-handbook.pdf` | What is virtual memory? | Refused: "I could not find this in the uploaded documents." No citations and no Sources panel. |

A real answer from the live demo (handbook, page 1):

```text
The library opening hours are:

- Monday to Thursday: 9:00 AM to 8:00 PM [public-demo-handbook.pdf, page 1]
- Friday and Saturday: 9:00 AM to 5:00 PM [public-demo-handbook.pdf, page 1]
- Sunday: Closed [public-demo-handbook.pdf, page 1]

The library is also closed on public holidays [public-demo-handbook.pdf, page 1].
```

A real refusal from the live demo (handbook selected, question about virtual memory):

```text
I could not find this in the uploaded documents.
```

The refusal has no citations and no Sources panel.

## Problem statement

Useful information is often locked inside long PDF files. Reading every file by hand is slow, and a general chatbot can answer without evidence or invent details. This project provides a practical document question-answering workflow: it indexes PDF text, retrieves the most relevant passages, limits each answer to those passages, and shows the file name and page for checking. Users can also limit chat to one selected PDF. The project is designed for local use and portfolio review; it is not a hosted multi-user product.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)
![Gemini](https://img.shields.io/badge/LLM-Google%20Gemini-orange)
![Pinecone](https://img.shields.io/badge/Vector%20DB-Pinecone-green)

## Features

- PDF upload with file type and size validation (20 MB default).
- Page-by-page text extraction with PyMuPDF. Empty, corrupted, encrypted, and scanned PDFs give clear messages.
- Configurable chunk size and overlap. Chunk metadata keeps document ID, file name, page number, and chunk index.
- Gemini embeddings (`gemini-embedding-001`, 768 dimensions) for both documents and questions.
- Thread-safe rate limiting by number of embedded texts per minute, and retries for embeddings and answers that respect Gemini's `RetryInfo.retryDelay` on HTTP 429 responses. Long daily-quota waits fail at once with a clear message instead of blocking the app.
- Persistent SQLite cache for question embeddings. The same question reuses its saved vector without a new Gemini call. Temporary SQLite lock errors do not disable the cache permanently.
- Resumable ingestion: chunks already stored in Pinecone are not embedded or stored again. Upload the same file again to continue after a failure.
- Pinecone storage with real SDK schema validation, namespace isolation, and replace/delete per document. Interrupted file-name updates are detected and completed on retry.
- Similarity search with configurable `top_k` and minimum score.
- Grounded answers with Gemini, source citations in the form `[filename, page N]`, and an explicit "not found" answer when no relevant text exists. Refusal answers do not show unrelated source cards.
- Conversation history for follow-up questions.
- Streamlit chat interface with streamed answers, indexing status, document list, source references, error messages, and a clear-conversation button. Text appears as Gemini response chunks arrive. A chunk can hold several tokens or a partial word, so output is not one token at a time.
- Per-PDF chat scope: choose **All Documents** or one PDF. One PDF filters retrieval inside Pinecone with its `doc_id`, so other PDFs cannot enter the answer context. History is cleared when the scope changes, and deleting the active PDF resets the selector to **All Documents**.
- Read-only public demo mode for a portfolio deployment. It uses the separate `public-demo` Pinecone namespace, shows only the allowlisted demo documents (handbook, OS, and DSA study PDFs), hides upload/delete/admin controls, and blocks write methods unless the dedicated seeder enables them.
- Command-line tool for the same local operations, with admin commands blocked in demo mode.

## Technology stack

| Purpose | Tool | Version |
|---|---|---|
| Language | Python | 3.10+ (tested on 3.12) |
| LLM and embeddings | `google-genai` (Gemini API) | 3.11.1 |
| Vector database | `pinecone` | 11.0.0 |
| PDF text extraction | `pymupdf` (PyMuPDF) | 2.3 |
| User interface | `streamlit` | 1.68.0 |
| Environment variables | `python-dotenv` | 1.2.4 |
| Tests | `pytest` | 9.2.0 |

Defaults:
- Answer model: `gemini-2.5-flash`
- Embedding model: `gemini-embedding-001`, `output_dimensionality=768`
- Pinecone index: serverless, metric `cosine`, dimension 768, cloud `aws`, region `us-east-1`

The embedding dimension and the Pinecone index dimension must be equal. `EMBEDDING_DIMENSION` sets both. The app refuses to use an index with a different dimension or metric.

## Architecture

```mermaid
flowchart TD
    subgraph CLIENT["Client: Streamlit UI / CLI"]
        UPLOAD["Upload or ingest PDF"]
        ASK["Ask question"]
    end

    subgraph INGEST["Ingestion"]
        PDF["pdf_loader.py - extract page text"]
        CH["chunker.py - chunks with metadata"]
        PDF --> CH
    end

    subgraph EMBED["Gemini embeddings"]
        ED["embed_documents"]
        EQ["embed_query"]
    end

    subgraph RETRIEVE["Retrieval"]
        RET["Retriever - top_k and min score"]
    end

    subgraph VDB["Pinecone index"]
        IDX[("vectors and metadata, one namespace")]
    end

    subgraph GEN["Gemini answer generation"]
        AG["answer_generator.py - system rules, excerpts, history"]
    end

    UPLOAD --> PDF
    CH --> ED
    ED --> IDX

    ASK --> EQ
    EQ --> RET
    RET -->|"query vector and optional doc_id filter"| IDX
    IDX -->|"top_k nearest chunks"| RET
    RET -->|"source chunks at or above min score"| AG

    AG -->|"Streamlit: raw text chunks"| STREAM["Live text as it arrives - replaced after citation cleanup"]
    AG -->|"final text, citations cleaned"| ANS["Generated response text with page citations"]
    RET -->|"chunks passed to the model"| SRC["Sources: unique filename and page from chunks"]
    ANS --> SHOWN["Answer shown in Streamlit or CLI"]
    SRC -->|"shown only when the answer uses the excerpts"| SHOWN
    SHOWN -->|"Streamlit only: answer text, max_turns limit"| HIST["Chat history - browser session"]
    HIST -->|"earlier turns"| AG
```

### RAG workflow

1. **Load**: `load_pdf` checks the file, opens it with PyMuPDF, and extracts text for each page. It returns a `LoadedDocument` with a SHA-256 `doc_id`, title, author, and page count.
2. **Chunk**: `chunk_document` splits each page into pieces of at most `CHUNK_SIZE` characters. Consecutive chunks overlap by about `CHUNK_OVERLAP` characters. Breaks prefer paragraph, line, sentence, or word boundaries. Chunk IDs look like `<doc_id[:16]>-p0003-c0012`, so they are stable for the same file.
3. **Embed**: `GeminiEmbedder.embed_documents` sends chunks in batches with `task_type=RETRIEVAL_DOCUMENT` and `output_dimensionality=EMBEDDING_DIMENSION`. A rate limiter allows at most `GEMINI_EMBED_TEXTS_PER_MINUTE` texts in any 60-second window, across batches. On HTTP 429 responses, the retry waits for the delay Gemini asks for (`Retry-After` header or `RetryInfo.retryDelay`) plus a small margin. Exponential backoff is used only when no wait time is given. A wait longer than 120 seconds (for example, a daily quota reset in 19 to 21 hours) is not slept: the embedder fails at once and shows a quota error in the UI. Daily quota errors fail without a retry.
4. **Store**: `RagPipeline.ingest_pdf` first lists stored chunk IDs for the document and checks all stored filenames. It embeds and upserts only the missing chunks, one batch at a time, so stored progress is kept when a later batch fails. After the last batch, it checks that every chunk ID exists in Pinecone. Old chunk IDs from a different version are deleted. If the same bytes are uploaded again, stored chunks are reused and not embedded again. If the bytes are unchanged but the file name is new, or a previous rename stopped partway, every affected chunk is stored again with the current file name. If the file name matches an older document with different bytes, the old version is removed only after the new version is verified.
5. **Retrieve**: `Retriever.retrieve` embeds the question with `task_type=RETRIEVAL_QUERY`, then asks Pinecone for the `TOP_K` nearest chunks and drops results below `MIN_SIMILARITY_SCORE`. When one PDF is selected in the UI, the Pinecone query includes a `doc_id` filter.
6. **Generate**: `AnswerGenerator.generate` sends a strict system prompt, the excerpts, recent history, and the question to Gemini. If no chunks pass the threshold, it returns a fixed "not found" message without calling Gemini. Rate-limit retries respect `RetryInfo.retryDelay`; a daily quota wait that is too long fails immediately with a quota message. The Streamlit UI uses `AnswerGenerator.stream` and `generate_content_stream` to show text as it arrives. Gemini returns response chunks, not single tokens: one chunk can contain several tokens or a partial word. The CLI uses the non-streaming path.
7. **Cite**: the answer includes `[filename, page N]` citations. After streaming ends, invalid citations are removed, the final text replaces the streamed text if needed, and the source list is built only from the retrieved chunks. If the model refuses because the excerpts do not answer the question, the source list is empty. If Gemini stops at the output token limit, the answer includes a short note that it may be incomplete.

### Document-specific chat filtering

In the **AI assistant** section, the **Chat with** selector offers **All Documents** and each indexed PDF. With **All Documents**, the query searches the whole namespace. With one PDF selected, the UI passes its document ID to `RagPipeline.stream_answer`, then to `Retriever.retrieve`, and finally to `PineconeStore.query`, which applies `filter={"doc_id": {"$eq": doc_id}}` inside Pinecone. The store also drops any returned chunk that does not match the selected document. Therefore only chunks from that PDF can enter the model context and the source list.

Changing the selected PDF clears the model conversation history. This stops earlier answers from another PDF from being sent as context. The visible chat messages remain in the session. Deleting the active PDF resets the selector to **All Documents**.

### Query embedding cache

Question embeddings are saved in a local SQLite database. Document embeddings used for PDF ingestion are not cached and do not change.

How it works:

1. The question is normalized with Unicode NFKC, trimmed, and repeated whitespace is collapsed to one space. Letter case is kept. For example, `"  What is\u00a0the policy? "` and `"What is the policy?"` share one entry, but `"what is the policy?"` is a different entry.
2. A SHA-256 key is built from the normalized question, the embedding model, the embedding dimension, and the task type. Changing the model or dimension gives a new key and never reuses an old vector.
3. On a hit, the app reads the saved vector, checks the stored model and dimension, and checks that the vector has the right length and only finite numbers. A bad row is ignored and rebuilt.
4. On a miss, the app calls Gemini, validates the vector, and saves it. A failed Gemini call saves nothing.
5. Two threads in one process that ask the same question at the same time share a per-key lock, so only one thread calls Gemini. The second thread reads the saved vector after the lock is released. Different questions use different locks and do not block each other.
6. If the database is temporarily locked, the read or write is skipped for that question and the cache stays enabled. Later questions try the database again. If the database file is corrupted or cannot be opened, the app logs a warning and uses Gemini without the cache. It never deletes, renames, or overwrites the bad file.

Where the database is stored:

- Default path: `data/embedding_cache.sqlite3`. This folder is ignored by git.
- Set `EMBEDDING_CACHE_PATH` in `.env` to use another path.
- The table is `query_embeddings`. It stores the key, model, dimension, vector as JSON text, and a UTC timestamp. It never stores API keys or full questions.

How to clear the cache safely:

1. Stop the Streamlit app and any CLI command that uses the project.
2. Delete `data/embedding_cache.sqlite3` (and files named `embedding_cache.sqlite3-wal` or `embedding_cache.sqlite3-shm` if present). You can also use `EMBEDDING_CACHE_PATH` to point the app at a new file.
3. Restart the app. A new empty cache is created on the next question.

Clearing the cache does not touch Pinecone or your indexed documents. The next question calls Gemini again.

Cache limitations:

- Only exact questions after normalization match. Different wording for the same meaning still calls Gemini.
- The lock that stops duplicate calls works only inside one process. Two separate processes (for example two app workers or the app and a CLI command) can both call Gemini for the same uncached question at the same time. `INSERT OR REPLACE` only saves the last result; it does not prevent the duplicate call.
- There is no expiry, size limit, or cleanup job. Delete the file to clear it.
- A corrupted database is not repaired automatically. Questions still work, but they use the API without the cache until you move or remove the bad file yourself.
- Each machine and user has its own local cache file.
- The evaluation scripts create `GeminiEmbedder` directly and do not use the cache.

## Project structure

```
document-intelligence-rag/
├── .github/workflows/ci.yml      # GitHub Actions: install and run tests
├── app/
│   ├── __init__.py
│   ├── config.py                 # env/secrets settings, validation, demo namespace rule
│   ├── models.py                 # shared dataclasses
│   ├── retry.py                  # shared Gemini retry and quota helpers
│   ├── demo.py                   # authored sample PDF for the public demo
│   ├── demo_copy.py              # copy approved existing vectors into public-demo
│   ├── demo_seed.py              # admin seeder for the public-demo namespace
│   ├── main.py                   # CLI: status, create-index, ingest, ask, delete
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── pdf_loader.py         # PDF validation and page text extraction
│   │   └── chunker.py            # overlapping text chunks with metadata
│   ├── embeddings/
│   │   ├── __init__.py
│   │   ├── embedder.py           # Gemini document and query embeddings
│   │   └── embedding_cache.py    # SQLite query embedding cache
│   ├── vector_store/
│   │   ├── __init__.py
│   │   └── pinecone_store.py     # index check/create, upsert, query, delete, list
│   ├── retrieval/
│   │   ├── __init__.py
│   │   └── retriever.py          # question -> embedding -> relevant chunks
│   ├── generation/
│   │   ├── __init__.py
│   │   └── answer_generator.py   # grounded answers with Gemini
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── dataset.json          # labeled retrieval evaluation questions
│   │   ├── retrieval_eval.py     # retrieval metrics, JSON report, CLI
│   │   └── threshold_sweep.py    # threshold sensitivity analysis
│   └── services/
│       ├── __init__.py
│       └── rag_pipeline.py       # orchestration used by UI and CLI
├── tests/
│   ├── helpers.py                # builds small PDFs in memory for tests
│   ├── test_pdf_loader.py
│   ├── test_chunker.py
│   ├── test_embedder.py
│   ├── test_embedding_cache.py
│   ├── test_pinecone_store.py
│   ├── test_retriever.py
│   ├── test_answer_generator.py
│   ├── test_retrieval_eval.py
│   ├── test_threshold_sweep.py
│   ├── test_config.py
│   ├── test_demo.py
│   ├── test_demo_copy.py
│   ├── test_main.py
│   ├── test_rag_pipeline.py
│   └── test_streamlit_app.py
├── data/
│   └── .gitkeep
├── .env.example
├── .gitignore
├── pytest.ini
├── requirements.txt
├── README.md
└── streamlit_app.py
```

## Installation and configuration

### 1. Get the code

```bash
cd document-intelligence-rag
```

### 2. Create a virtual environment

Python 3.10 or newer is required. Check your version with `python3.12 --version` (or another 3.10+ Python).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On later sessions, run `source .venv/bin/activate` again. On Windows, activate with `.venv\Scripts\activate`.

### 3. Configure environment variables

```bash
cp .env.example .env
```

Open `.env` and set the real values. Never commit `.env`; it is listed in `.gitignore`.

| Variable | Required | Default | Description |
|---|---|---|---|
| `GEMINI_API_KEY` | Yes | - | Gemini API key |
| `GEMINI_CHAT_MODEL` | No | `gemini-2.5-flash` | Model for answers |
| `GEMINI_EMBEDDING_MODEL` | No | `gemini-embedding-001` | Embedding model |
| `EMBEDDING_DIMENSION` | No | `768` | Vector size. Must match the Pinecone index |
| `GEMINI_EMBED_TEXTS_PER_MINUTE` | No | `100` | Maximum texts sent to the embedding API per minute |
| `GEMINI_EMBED_MAX_RETRIES` | No | `5` | Extra attempts after a rate-limit or server error |
| `EMBEDDING_CACHE_PATH` | No | `data/embedding_cache.sqlite3` | Local SQLite file for cached question embeddings |
| `PINECONE_API_KEY` | Yes | - | Pinecone API key |
| `PINECONE_INDEX_NAME` | No | `document-intelligence` | Pinecone index name. The live demo uses `vanshikarathore` |
| `PINECONE_CLOUD` | No | `aws` | Cloud for a new index |
| `PINECONE_REGION` | No | `us-east-1` | Region for a new index |
| `PINECONE_NAMESPACE` | No | `documents` | Namespace that holds document chunks in local mode. Ignored in demo mode |
| `APP_MODE` | No | `local` | `local` = full workspace. `demo` = read-only public demo with forced namespace `public-demo` |
| `CHUNK_SIZE` | No | `1000` | Maximum characters per chunk |
| `CHUNK_OVERLAP` | No | `150` | Overlap in characters. Must be smaller than `CHUNK_SIZE` |
| `TOP_K` | No | `5` | Chunks retrieved per question |
| `MIN_SIMILARITY_SCORE` | No | `0.35` | Minimum cosine score (0 to 1) |
| `HISTORY_MAX_TURNS` | No | `6` | Recent question/answer pairs sent to Gemini. `0` disables history |
| `MAX_FILE_SIZE_MB` | No | `20` | Maximum PDF upload size |

### 4. Gemini API setup

1. Go to <https://aistudio.google.com/apikey>.
2. Sign in and create an API key.
3. Put the key in `.env` as `GEMINI_API_KEY=...`.
4. Make sure the key can use the answer model (`gemini-2.5-flash` by default) and `gemini-embedding-001`. Change `GEMINI_CHAT_MODEL` if your account uses another model.

### 5. Pinecone setup

1. Sign up at <https://app.pinecone.io> and open **API Keys**. Create or copy a key and put it in `.env` as `PINECONE_API_KEY=...`.
2. Create the index. You have two options:
   - **Let the app create it**: start the app and click **Create Pinecone index** in the sidebar, or run `python -m app.main create-index`.
   - **Create it in the console**: create a serverless index with dimension `768`, metric `cosine`, and a cloud/region such as `aws` / `us-east-1`. If you choose other values, update `PINECONE_CLOUD` and `PINECONE_REGION` so they match.
3. If you change `EMBEDDING_DIMENSION`, create an index with the same dimension. The app checks this and shows an error when the index does not match.

The app never creates an index by itself. It only creates one when you click the button or run the command above. It deletes only chunks with the matching `doc_id` in `PINECONE_NAMESPACE`.

## Running the application

### Streamlit UI

```bash
source .venv/bin/activate
streamlit run streamlit_app.py
```

Open <http://localhost:8501>.

Use it like this:

1. The sidebar shows the index status. If the index is missing, click **Create Pinecone index**.
2. Upload one or more PDF files and click **Index uploaded files**. The app shows the chunk and page count for each file, and errors for files it cannot index.
3. The **Indexed documents** list shows each file with its chunk count and page numbers. **Delete** asks for confirmation and removes only that document's chunks.
4. Ask a question in the chat box. The answer shows its sources in a **Sources** panel. Follow-up questions keep recent history.
5. **Clear conversation** removes the current chat from the session. It does not touch the index.

### Command line

```bash
python -m app.main create-index                     # create the index if missing
python -m app.main status                           # index status + indexed documents
python -m app.main ingest data/report.pdf           # index or replace a PDF
python -m app.main ask "What is the refund policy?" # answer with sources
python -m app.main delete <doc_id or prefix>        # delete one document's chunks
```

## Public demo deployment

Local mode is the default and keeps all existing upload, delete, and admin controls. Public demo mode is a separate read-only mode for sharing the project on Streamlit Community Cloud.

### What demo mode changes

- `APP_MODE=demo` is required. The settings loader forces `PINECONE_NAMESPACE` to `public-demo`, even if the deployment secrets set another value. The private `documents` namespace cannot be selected in demo mode.
- The demo allowlist is `public-demo-handbook.pdf`, `os.pdf`, and `sample.pdf`. The first is an authored three-page fictional library handbook generated by `app/demo.py`. The other two are approved study PDFs copied from existing `documents` vectors without regenerating embeddings. No personal PDF or resume is stored in the repository or copied into the demo namespace.
- The UI lists and answers from only allowlisted file names. Questions always pass the selected document's `doc_id` to Pinecone, so the demo never uses an All Documents query.
- The UI hides the file uploader, **Delete** and confirmation buttons, and **Create Pinecone index**. Visitors can ask questions, clear their own session chat, and select one approved demo document.
- The pipeline blocks `ingest_pdf`, `delete_document`, and `ensure_index(create=True)` in demo mode unless the dedicated seeder explicitly enables writes. The CLI blocks `ingest`, `delete`, and `create-index` in demo mode. CLI `status` and `ask` remain read-only; `ask` is limited to allowlisted demo documents.
- The demo seeder refuses to run unless `APP_MODE=demo` and the namespace is `public-demo`. It also refuses to continue if the demo namespace contains any document outside the demo allowlist.

### Prepare the demo namespace once

Use the same local `.env` keys (do not edit or commit `.env`) and override the mode for this command:

```bash
source .venv/bin/activate
APP_MODE=demo python -m app.demo_seed
```

The seeder writes only to the `public-demo` namespace in the configured Pinecone index. It is idempotent: if the handbook is already present it reports that the namespace is ready and does not call Gemini again. Use `APP_MODE=demo python -m app.demo_seed --replace` to refresh the sample document. It never deletes data in the `documents` namespace.

To copy approved existing study vectors from `documents` into `public-demo` without calling Gemini, use `app.demo_copy.copy_approved_documents`. It fetches the approved vectors and upserts the same IDs, values, and metadata. It refuses unapproved file names, `resume.pdf`, the handbook filename, and any target namespace other than `public-demo`.

To try the demo locally without exposing it:

```bash
APP_MODE=demo streamlit run streamlit_app.py
```

The demo mode does not add login or per-visitor rate limiting. The public URL can be used to ask questions and consume Gemini quota, so share it as a portfolio demo only.

### Deploy to Streamlit Community Cloud

The public demo is deployed on Streamlit Community Cloud at <https://document-intelligence-ragghhj.streamlit.app/> from the `main` branch of this repository. To deploy your own copy, follow the steps below. Deployment is an account action you must perform yourself.

### Live deployment and example configuration

The live app at <https://document-intelligence-ragghhj.streamlit.app/> uses these settings, checked on the deployed app:

| Setting | Live demo value |
|---|---|
| Pinecone index | `vanshikarathore` |
| Pinecone namespace | `public-demo` (forced by demo mode) |
| Pinecone region | `us-east-1` |
| Answer model | `gemini-2.5-flash` |
| Embedding model | `gemini-embedding-001` (768 dimensions) |
| Allowlisted documents | `public-demo-handbook.pdf`, `os.pdf`, `sample.pdf` |

The example configuration below uses `PINECONE_INDEX_NAME = "document-intelligence"`. That name is only the default for new local setups. It is not the index used by the live demo. The live demo uses `vanshikarathore` instead. If you deploy your own copy, put your own index name in the secrets; the app checks the index dimension and metric before it is used.

### Deployment settings

- Repository and branch: `vanshi13rathore/document-intelligence-rag`, branch `main`.
- Entry point: `streamlit_app.py` at the repository root.
- Python: 3.12 (the version tested by CI); packages install from `requirements.txt`.
- Required secrets: the example TOML values below. Paste them into the Streamlit Cloud app's **Settings > Secrets** panel. They are placeholders only; use your real keys and your own index name there, and never commit them. Do not put real keys in `.env.example` or in source code.

```toml
APP_MODE = "demo"
GEMINI_API_KEY = "your-gemini-api-key-here"
GEMINI_CHAT_MODEL = "gemini-2.5-flash"
GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSION = 768
GEMINI_EMBED_TEXTS_PER_MINUTE = 100
GEMINI_EMBED_MAX_RETRIES = 5
EMBEDDING_CACHE_PATH = "/tmp/document-intelligence-cache.sqlite3"
PINECONE_API_KEY = "your-pinecone-api-key-here"
PINECONE_INDEX_NAME = "document-intelligence"
PINECONE_CLOUD = "aws"
PINECONE_REGION = "us-east-1"
TOP_K = 5
MIN_SIMILARITY_SCORE = 0.35
HISTORY_MAX_TURNS = 6
MAX_FILE_SIZE_MB = 20
```

`PINECONE_NAMESPACE` is intentionally left out because demo mode always forces `public-demo`. The app reads Streamlit secrets in addition to environment variables. Environment variables, including values loaded from a local `.env` file, take precedence when both exist. On Streamlit Community Cloud there is no local `.env` file, so the secrets are used. A local `.streamlit/secrets.toml` file is ignored by `.gitignore`; keep it private and do not commit it.

### Deployment steps

1. Push the repository to GitHub (`main` branch). Confirm the GitHub Actions **CI** workflow passes.
2. Once, from your local machine with your real keys in `.env`, run `APP_MODE=demo python -m app.demo_seed` to load the authored handbook into the separate `public-demo` Pinecone namespace. If you use approved study PDFs, copy their existing vectors with `app.demo_copy.copy_approved_documents`; do not ingest them again. Confirm that local mode `python -m app.main status` still shows your private documents in `documents` and demo mode `APP_MODE=demo python -m app.main status` shows only the approved demo documents.
3. In Streamlit Community Cloud, create an app from this repository, choose branch `main` and entry point `streamlit_app.py`, paste the secrets TOML above with your real values, and deploy.
4. Open the deployed URL and verify: namespace shows `public-demo`, only allowlisted demo documents are listed, there is no uploader or delete/create-index control, and a question returns page-level citations for the selected document.
5. If the app is not ready, the page shows a demo-not-ready message instead of exposing admin controls.

Do not deploy with `APP_MODE` unset or set to `local`: local mode intentionally includes upload and delete controls and is not safe for public use.

## Retrieval evaluation: methodology and limitations

The evaluation module checks retrieval quality without changing the production pipeline. It does not change `TOP_K`, `MIN_SIMILARITY_SCORE`, chunking, embeddings, or ingestion. It uses the chunks that are already indexed in Pinecone and only reads from the index.

The dataset is in `app/evaluation/dataset.json`. It contains 6 questions whose answers are in `data/sample.pdf` and 6 unrelated questions whose answers are not in the document. The expected answers, page numbers, and evidence terms were checked against `data/sample.pdf`. The dataset also stores `source_doc_id`. Both evaluation scripts filter Pinecone queries to that document ID, and a relevant chunk must have the same `doc_id`. Other PDFs in the same namespace therefore do not change the metrics. The dataset is separate from the app.

Run it after you index `data/sample.pdf`:

```bash
source .venv/bin/activate
python -m app.evaluation.retrieval_eval
```

Useful options:

```bash
# Save the full JSON report (chunk IDs, scores, and labels; no document text)
python -m app.evaluation.retrieval_eval --output data/retrieval_eval_report.json

# Compare a different threshold in the report only (settings do not change)
python -m app.evaluation.retrieval_eval --threshold 0.5

# Compare a different top-k in the report only (settings do not change)
python -m app.evaluation.retrieval_eval --top-k 10
```

The report records, for each question:

- Retrieved chunk IDs and similarity scores for the top `TOP_K` results (asked from Pinecone without a threshold, so low scores stay visible).
- Whether each chunk is relevant. For answerable questions, a chunk is relevant when it belongs to the dataset source document, is on an expected page, and contains an evidence term. For unrelated questions, every chunk is marked not relevant.
- Whether the expected answer is present in the chunk. This is true when the chunk contains all evidence terms for an answerable question.
- Whether the chunk passed `MIN_SIMILARITY_SCORE`, and the chunk IDs in the context after the threshold.

Summary metrics:

- **Average top-1 similarity** for relevant and unrelated questions separately.
- **Average top-5 similarity** for both groups. This is the mean of the available top-5 scores for each question, then the mean across the group.
- **Relevant retrieval rate**: share of answerable questions with at least one relevant chunk in the context after the threshold.
- **Expected answer present rate**: share of answerable questions whose context contains all evidence terms.
- **Unrelated-query false-positive rate at the current threshold**: share of unrelated questions with at least one chunk at or above `MIN_SIMILARITY_SCORE`.

The evaluation prints question IDs, chunk IDs, pages, scores, and yes/no labels. It never prints chunk text or API keys. The tests use fake Pinecone responses and need no API keys or network access. The threshold sweep uses the same document-scoped candidate retrieval.

### Threshold sensitivity analysis

This analysis uses the same 12-question dataset. It embeds and queries each question **once**, saves the candidate scores, and then evaluates all thresholds from those saved scores. It does not repeat Gemini or Pinecone calls for each threshold. It only reads from Pinecone and does not change production settings or the retrieval pipeline.

Run it after you index `data/sample.pdf`:

```bash
source .venv/bin/activate
python -m app.evaluation.threshold_sweep
```

The default thresholds are `0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80`.

Options:

```bash
# Use a different threshold list in this report only
python -m app.evaluation.threshold_sweep --thresholds 0.35,0.50,0.65,0.80

# Save the full JSON report (candidate scores and per-question results; no document text)
python -m app.evaluation.threshold_sweep --output data/threshold_sweep_report.json

# Evaluate a different top-k in this report only
python -m app.evaluation.threshold_sweep --top-k 10
```

How the metrics are defined:

- A **useful chunk** is a retrieved chunk labeled relevant for an answerable question: it is on an expected page and contains an evidence term from the dataset.
- **Query-level metrics** count questions:
  - Relevant-query recall: share of relevant questions with at least one useful chunk retained at the threshold.
  - Relevant queries losing all useful chunks: count of relevant questions with no useful chunk retained.
  - Unrelated-query false-positive rate: share of unrelated questions with at least one chunk retained at the threshold.
  - Unrelated queries retaining any chunks: count of unrelated questions with at least one chunk retained.
- **Candidate-level metrics** count chunks:
  - Candidate retention rate for relevant queries: retained chunks divided by all retrieved chunks for relevant questions.
  - Candidate retention rate for unrelated queries: retained chunks divided by all retrieved chunks for unrelated questions.
- A chunk is retained when its similarity score is **at or above** the threshold.

The output shows a summary table, then per-threshold query-level and candidate-level details, then one line for every question at every threshold. The analysis does not choose a production threshold. It reports the trade-offs for review.

Limitations of this small dataset:

- It has only 12 questions (6 relevant and 6 unrelated) from one 112-page document. Small changes in one question move the percentages by about 17 points.
- Each relevant question has one useful chunk in the top 5, so recall is coarse and cannot show partial progress between 0% and 100%.
- Candidate retention counts all retrieved chunks, including chunks that are not useful. It depends on `TOP_K=5` and on how chunking split the document.
- "False positive" here means an unrelated question keeps at least one chunk. It does not measure whether a final answer is wrong.
- The labels come from expected pages and literal evidence terms, not from human rating of every chunk.
- Scores depend on this embedding model, this index, and this document. Thresholds may not transfer to other documents or models.
- The analysis does not measure answer generation quality. Check answers separately before changing settings.

## Testing

```bash
source .venv/bin/activate
pytest -q -p no:cacheprovider
```

The tests do not need real API keys or network access. Gemini and Pinecone calls are replaced with fakes. The suite contains 280 tests. GitHub Actions runs the compile check and test suite on pushes and pull requests using `.github/workflows/ci.yml`. The latest workflow run on `main` passed. Tests cover:

- PDF text extraction, page numbers, metadata, PDF ID, and file-size checks before reading a file
- Empty, non-PDF, corrupted, encrypted, and scanned PDFs
- Chunk size, overlap, complete text coverage, metadata, and stable IDs
- Embedding input validation, batching, dimension checks, thread-safe rate limiting, `RetryInfo.retryDelay`, daily-quota handling, and retries
- Answer generation: prompt content, source list, history, not-found and refusal paths, citation cleaning, retries, `RetryInfo.retryDelay`, and daily-quota handling
- Query embedding cache: first call, cache hit, restart persistence, separate questions, model and dimension changes, bad stored vectors, failed API calls, corrupted database handling, temporary database locks, per-key thread locks, and no question text in logs
- Pinecone index validation with real SDK models, creation, upsert response checks, query filtering, document scope, ID listing/deleting, filename checks, list, and per-document delete
- Retrieval settings and empty results
- Evaluation dataset validation, source document scoping, retrieval metrics, and threshold sweep calculations
- Streamlit UI with AppTest: upload states, search, sidebar, PDF-specific chat scope, history reset on scope change, deletion confirmation, cancellation, failure handling, readable theme CSS, and read-only demo mode with no admin controls and scoped chat
- Demo mode: authored sample PDF, forced `public-demo` namespace from secrets, read-only pipeline guard, blocked demo admin commands, and seeder guards for local mode and unexpected documents
- Full pipeline: ingest, reuse, resumable partial failures, stale chunk cleanup, interrupted rename recovery, final verification, scoped ask/stream, refusal sources, and history

## Security considerations

- **Local mode:** there is no login or access control. Anyone who can open the app can upload, ask questions, and delete documents. Do not expose local mode publicly.
- **Public demo mode:** there is no login either, but the UI, pipeline, CLI, and seeder restrict visitors to read-only questions about allowlisted demo documents in the separate `public-demo` namespace. The demo does not expose personal documents or `resume.pdf`. Anyone with the demo URL can consume your Gemini quota, so monitor usage and share the link as a portfolio demo.
- API keys come only from environment variables, `.env`, or Streamlit secrets. `.env.example` and the README contain placeholders only. `.env` and `.streamlit/secrets.toml` are ignored by git.
- `.env`, `.venv`, and uploaded data are ignored by git.
- Keys are never logged or shown in the UI. Errors show the API message, not the key. `Settings` hides both API keys from its text representation.
- Uploads must have a `.pdf` name, valid PDF header, readable structure, and be within the size limit.
- The app never runs shell commands, including text produced by the model. The system prompt also tells the model to ignore instructions found inside documents.
- The model is instructed to use only retrieved excerpts. This lowers, but cannot fully remove, the risk of a wrong answer.
- Deleting an index is not part of the app. Deletes are limited to one document's chunks in the configured namespace.

## Known limitations

- **Public demo is read-only and single-document chat scope**: it has no login, per-visitor rate limiting, or upload feature. It exposes only allowlisted demo documents (handbook, OS, and DSA study PDFs) and still uses your Gemini and Pinecone account quotas.
- **No OCR**: scanned PDFs with only images are rejected with a clear message. Pages without a text layer are skipped with a warning on the loader, and the number of skipped pages is not shown in the UI.
- **No visual file storage**: PDFs are processed in memory. Only chunks and metadata are stored in Pinecone.
- **Character-based chunking**: chunks are sized in characters, not tokens. Very long chunks stay under the Gemini embedding input limits at the default size.
- **No reranking**: retrieval uses only vector similarity and a score threshold. Threshold values depend on the embedding model, so tune `MIN_SIMILARITY_SCORE` with your own data.
- **Session-only chat history**: history lives in the Streamlit session. It is lost on reload and is not shared between users.
- **Document list cost**: the list is built by scanning vector IDs in the namespace and fetching metadata once per document. For very large collections, a separate document registry would be faster.
- **Answer quality**: answers depend on the retrieved chunks and the model. Check cited sources for important decisions.
- **Single index; namespaces split local and demo**: local documents use the configured private namespace (`documents` by default), and the public demo always uses `public-demo`. A public demo deployment needs the demo seeder run once before questions work.
- **Embedding model changes**: if you change `GEMINI_EMBEDDING_MODEL` or `EMBEDDING_DIMENSION`, re-index all documents. Old vectors will not match new queries.
- **Live verification**: the included tests use fakes. Real Gemini and Pinecone calls must be checked with your own keys.
- **Streaming errors after partial text**: streaming retries only happen before the first text chunk, so users do not see repeated text. If the stream breaks later, the UI shows the partial text and an error, and does not save the incomplete answer or add it to history.
- **Resume needs the same file and chunk settings**: stored chunks are matched by chunk ID, which comes from the file bytes and chunk settings. If you change `CHUNK_SIZE` or `CHUNK_OVERLAP` between attempts, the old chunks are treated as stale and replaced after the new chunks are stored.
- **Query cache scope**: only exact questions after Unicode and whitespace normalization hit the cache. There is no expiry or size cap. Duplicate-call protection is per process only; separate processes can still make the same Gemini call. A temporarily locked cache falls back to uncached calls and retries later. A corrupted cache file is left in place and questions use the API without caching until you remove or move the file.
- **Pinecone visibility delay**: upserts and deletes can take a short time to appear in `list` and `fetch` results. Ingestion verifies new chunks with bounded retries before removing old chunks. A delete uses a server-side `doc_id` filter in the configured namespace, and the library list may lag briefly after the delete call returns.
- **Rate limit is a setting, not a guarantee**: `GEMINI_EMBED_TEXTS_PER_MINUTE=100` counts texts, not API calls, and a batch cannot be larger than this value. If your quota is lower, lower this value. If the daily quota is exhausted, the app shows a clear error at once and does not wait for the quota reset. Ingestion can be continued later with the same file.

## Future improvements

- Add per-visitor rate limiting, authentication, and per-user document namespaces for multi-user deployments. The current public demo is read-only with three allowlisted documents.
- Add OCR for scanned PDFs and show skipped-page warnings in the upload result.
- Replace the full vector-ID scan in `list_documents` with a small document registry table for large libraries.
- Re-evaluate `MIN_SIMILARITY_SCORE` and `TOP_K` on a larger, multi-document labeled dataset before changing defaults.
- Add a separate development requirements file or lock file if the test toolchain grows.
- Add automated browser tests for the Streamlit UI in addition to the current AppTest tests.
