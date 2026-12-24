# Document Intelligence RAG

A PDF question-answering system built with Python, Google Gemini, Pinecone, and Streamlit.

Upload PDF files. The app extracts text page by page, splits it into chunks, creates embeddings with Gemini, and stores them in Pinecone. When you ask a question, the app finds the most similar chunks and asks Gemini to answer **only from those chunks**. Each answer shows the source file names and page numbers. Follow-up questions use the recent conversation.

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
- Streamlit chat interface with token-by-token streamed answers, indexing status, document list, source references, error messages, and a clear-conversation button.
- Per-PDF chat scope: choose **All Documents** or one PDF. One PDF filters retrieval inside Pinecone with its `doc_id`, so other PDFs cannot enter the answer context. History is cleared when the scope changes, and deleting the active PDF resets the selector to **All Documents**.
- Command-line tool for the same operations.

## Architecture

```mermaid
flowchart TD
    subgraph CLIENT["Streamlit UI / CLI"]
        UP["Upload PDF"]
        ASK["Ask question"]
    end

    subgraph INGEST["Ingestion"]
        PDF["pdf_loader.py<br/>PyMuPDF text per page"]
        CH["chunker.py<br/>size + overlap, metadata"]
        PDF --> CH
    end

    subgraph EMBED["Embeddings (Gemini)"]
        ED["embed_documents"]
        EQ["embed_query"]
    end

    subgraph VDB["Pinecone index (one namespace)"]
        IDX[("vectors + metadata<br/>doc_id, filename, page,<br/>chunk_index, text")]
    end

    subgraph GEN["Answer generation (Gemini)"]
        AG["answer_generator.py<br/>system rules + excerpts + history"]
    end

    UP --> PDF
    CH --> ED
    ED --> IDX

    ASK --> EQ
    EQ --> IDX
    IDX -->|"top_k, min score"| AG
    AG --> ANS["Answer + sources<br/>(file name, page number)"]
    HIST["Chat history"] --> AG
    ANS --> HIST
```

### RAG workflow

1. **Load**: `load_pdf` checks the file, opens it with PyMuPDF, and extracts text for each page. It returns a `LoadedDocument` with a SHA-256 `doc_id`, title, author, and page count.
2. **Chunk**: `chunk_document` splits each page into pieces of at most `CHUNK_SIZE` characters. Consecutive chunks overlap by about `CHUNK_OVERLAP` characters. Breaks prefer paragraph, line, sentence, or word boundaries. Chunk IDs look like `<doc_id[:16]>-p0003-c0012`, so they are stable for the same file.
3. **Embed**: `GeminiEmbedder.embed_documents` sends chunks in batches with `task_type=RETRIEVAL_DOCUMENT` and `output_dimensionality=EMBEDDING_DIMENSION`. A rate limiter allows at most `GEMINI_EMBED_TEXTS_PER_MINUTE` texts in any 60-second window, across batches. On HTTP 429 responses, the retry waits for Gemini's `RetryInfo.retryDelay` (or `Retry-After` header) plus a small margin. Exponential backoff is used only when no wait time is given. A wait longer than 120 seconds (for example, a daily quota reset in 19 to 21 hours) is not slept: the embedder fails at once and shows a quota error in the UI. Daily quota errors fail without a retry.
4. **Store**: `RagPipeline.ingest_pdf` first lists stored chunk IDs for the document and checks all stored filenames. It embeds and upserts only the missing chunks, one batch at a time, so stored progress is kept when a later batch fails. After the last batch, it checks that every chunk ID exists in Pinecone. Old chunk IDs from a different version are deleted. If the same bytes are uploaded again, stored chunks are reused and not embedded again. If the bytes are unchanged but the file name is new, or a previous rename stopped partway, every affected chunk is stored again with the current file name. If the file name matches an older document with different bytes, the old version is removed only after the new version is verified.
5. **Retrieve**: `Retriever.retrieve` embeds the question with `task_type=RETRIEVAL_QUERY`, then asks Pinecone for the `TOP_K` nearest chunks and drops results below `MIN_SIMILARITY_SCORE`. When one PDF is selected in the UI, the Pinecone query includes a `doc_id` filter.
6. **Generate**: `AnswerGenerator.generate` sends a strict system prompt, the excerpts, recent history, and the question to Gemini. If no chunks pass the threshold, it returns a fixed "not found" message without calling Gemini. Rate-limit retries respect `RetryInfo.retryDelay`; a daily quota wait that is too long fails immediately with a quota message. The Streamlit UI uses `AnswerGenerator.stream` and `generate_content_stream` to show text as it arrives. The CLI uses the non-streaming path.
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

### Project structure

```
document-intelligence-rag/
├── .github/workflows/ci.yml      # GitHub Actions: install and run tests
├── app/
│   ├── __init__.py
│   ├── config.py                 # env settings and validation
│   ├── models.py                 # shared dataclasses
│   ├── retry.py                  # shared Gemini retry and quota helpers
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
│   ├── test_main.py
│   ├── test_rag_pipeline.py
│   └── test_streamlit_app.py
├── data/
│   └── .gitkeep
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
└── streamlit_app.py
```

## Technologies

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

## Installation (macOS)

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

On later sessions, run `source .venv/bin/activate` again.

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
| `PINECONE_INDEX_NAME` | No | `document-intelligence` | Pinecone index name |
| `PINECONE_CLOUD` | No | `aws` | Cloud for a new index |
| `PINECONE_REGION` | No | `us-east-1` | Region for a new index |
| `PINECONE_NAMESPACE` | No | `documents` | Namespace that holds document chunks |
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

## Run the application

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

## Retrieval evaluation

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

## Run the tests

```bash
source .venv/bin/activate
pytest -q -p no:cacheprovider
```

The tests do not need real API keys or network access. Gemini and Pinecone calls are replaced with fakes. GitHub Actions runs the compile check and test suite on pushes and pull requests using `.github/workflows/ci.yml`. Tests cover:

- PDF text extraction, page numbers, metadata, PDF ID, and file-size checks before reading a file
- Empty, non-PDF, corrupted, encrypted, and scanned PDFs
- Chunk size, overlap, complete text coverage, metadata, and stable IDs
- Embedding input validation, batching, dimension checks, thread-safe rate limiting, `RetryInfo.retryDelay`, daily-quota handling, and retries
- Answer generation: prompt content, source list, history, not-found and refusal paths, citation cleaning, retries, `RetryInfo.retryDelay`, and daily-quota handling
- Query embedding cache: first call, cache hit, restart persistence, separate questions, model and dimension changes, bad stored vectors, failed API calls, corrupted database handling, temporary database locks, per-key thread locks, and no question text in logs
- Pinecone index validation with real SDK models, creation, upsert response checks, query filtering, document scope, ID listing/deleting, filename checks, list, and per-document delete
- Retrieval settings and empty results
- Evaluation dataset validation, source document scoping, retrieval metrics, and threshold sweep calculations
- Streamlit UI with AppTest: upload states, search, sidebar, PDF-specific chat scope, history reset on scope change, deletion confirmation, cancellation, failure handling, and readable theme CSS
- Full pipeline: ingest, reuse, resumable partial failures, stale chunk cleanup, interrupted rename recovery, final verification, scoped ask/stream, refusal sources, and history

## Security notes

- There is no login or access control. Anyone who can open the app can upload, ask questions, and delete documents. Do not expose it publicly without adding authentication in front of it.
- API keys come only from environment variables. `.env.example` contains placeholders only.
- `.env`, `.venv`, and uploaded data are ignored by git.
- Keys are never logged or shown in the UI. Errors show the API message, not the key. `Settings` hides both API keys from its text representation.
- Uploads must have a `.pdf` name, valid PDF header, readable structure, and be within the size limit.
- The app never runs shell commands, including text produced by the model. The system prompt also tells the model to ignore instructions found inside documents.
- The model is instructed to use only retrieved excerpts. This lowers, but cannot fully remove, the risk of a wrong answer.
- Deleting an index is not part of the app. Deletes are limited to one document's chunks in the configured namespace.

## Known limitations

- **No OCR**: scanned PDFs with only images are rejected with a clear message. Pages without a text layer are skipped with a warning on the loader, and the number of skipped pages is not shown in the UI.
- **No visual file storage**: PDFs are processed in memory. Only chunks and metadata are stored in Pinecone.
- **Character-based chunking**: chunks are sized in characters, not tokens. Very long chunks stay under the Gemini embedding input limits at the default size.
- **No reranking**: retrieval uses only vector similarity and a score threshold. Threshold values depend on the embedding model, so tune `MIN_SIMILARITY_SCORE` with your own data.
- **Session-only chat history**: history lives in the Streamlit session. It is lost on reload and is not shared between users.
- **Document list cost**: the list is built by scanning vector IDs in the namespace and fetching metadata once per document. For very large collections, a separate document registry would be faster.
- **Answer quality**: answers depend on the retrieved chunks and the model. Check cited sources for important decisions.
- **Single index and namespace**: all documents share one index and namespace set by config.
- **Embedding model changes**: if you change `GEMINI_EMBEDDING_MODEL` or `EMBEDDING_DIMENSION`, re-index all documents. Old vectors will not match new queries.
- **Live verification**: the included tests use fakes. Real Gemini and Pinecone calls must be checked with your own keys.
- **Streaming errors after partial text**: streaming retries only happen before the first text chunk, so users do not see repeated text. If the stream breaks later, the UI shows the partial text and an error, and does not save the incomplete answer or add it to history.
- **Resume needs the same file and chunk settings**: stored chunks are matched by chunk ID, which comes from the file bytes and chunk settings. If you change `CHUNK_SIZE` or `CHUNK_OVERLAP` between attempts, the old chunks are treated as stale and replaced after the new chunks are stored.
- **Query cache scope**: only exact questions after Unicode and whitespace normalization hit the cache. There is no expiry or size cap. Duplicate-call protection is per process only; separate processes can still make the same Gemini call. A temporarily locked cache falls back to uncached calls and retries later. A corrupted cache file is left in place and questions use the API without caching until you remove or move the file.
- **Pinecone visibility delay**: upserts and deletes can take a short time to appear in `list` and `fetch` results. Ingestion verifies new chunks with bounded retries before removing old chunks. A delete uses a server-side `doc_id` filter in the configured namespace, and the library list may lag briefly after the delete call returns.
- **Rate limit is a setting, not a guarantee**: `GEMINI_EMBED_TEXTS_PER_MINUTE=100` counts texts, not API calls, and a batch cannot be larger than this value. If your quota is lower, lower this value. If the daily quota is exhausted, the app shows a clear error at once and does not wait for the quota reset. Ingestion can be continued later with the same file.

## Future improvements

- Add authentication and per-user document namespaces before any public deployment.
- Add OCR for scanned PDFs and show skipped-page warnings in the upload result.
- Replace the full vector-ID scan in `list_documents` with a small document registry table for large libraries.
- Re-evaluate `MIN_SIMILARITY_SCORE` and `TOP_K` on a larger, multi-document labeled dataset before changing defaults.
- Add a separate development requirements file or lock file if the test toolchain grows.
- Add automated browser tests for the Streamlit UI in addition to the current AppTest tests.
