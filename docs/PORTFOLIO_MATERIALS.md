# Portfolio Materials: Document Intelligence RAG

All links use the correct live URL: <https://document-intelligence-ragghhj.streamlit.app/>
Repository: <https://github.com/vanshi13rathore/document-intelligence-rag>

Only verified numbers are used below: 280 automated tests, 3 allowlisted demo PDFs (437 pages with text, 1,232 indexed chunks), 768-dimension embeddings, 1000-character chunks with 150-character overlap, top-5 retrieval with a 0.35 similarity threshold, and a 12-question labeled retrieval evaluation dataset.

---

## 1. Resume project entry (ATS-friendly)

**Document Intelligence RAG** | Python, Streamlit, Google Gemini, Pinecone, SQLite
- Built a PDF question-answering app that extracts page text with PyMuPDF, chunks it (1,000 characters, 150 overlap), embeds it with Gemini (768 dimensions), stores it in Pinecone, and answers questions with Gemini using only retrieved excerpts.
- Implemented page-level citations (`[filename, page N]`), post-generation citation validation, scoped retrieval with Pinecone metadata filters, and a refusal path when the selected document does not contain the answer.
- Added resumable ingestion with chunk-ID verification, Gemini rate limiting and retry handling, and a persistent SQLite cache for question embeddings.
- Designed a read-only public demo with a separate Pinecone namespace, a three-document allowlist, and blocked write operations across the UI, pipeline, and CLI.
- Wrote 280 automated tests with fake Gemini and Pinecone clients; configured GitHub Actions CI to run compile checks and tests on every push.
- Live demo: https://document-intelligence-ragghhj.streamlit.app/ | Code: https://github.com/vanshi13rathore/document-intelligence-rag

---

## 2. LinkedIn project announcement draft

> I built a document question-answering app and deployed a live demo.
>
> **Document Intelligence RAG** lets you ask questions about PDFs and get answers with page-level citations. It extracts text page by page, splits it into chunks, stores Gemini embeddings in Pinecone, and asks Gemini to answer using only the retrieved excerpts. If the selected PDF does not cover the topic, the app refuses instead of guessing.
>
> Things I worked through:
> - Resumable PDF ingestion with verification before old chunks are removed
> - Citation checking so the model cannot cite pages that were not retrieved
> - Gemini rate limits and quota errors, including a 120-second cap instead of sleeping for hours
> - A SQLite cache for repeated question embeddings
> - A read-only public demo with its own Pinecone namespace and a three-document allowlist
> - 280 automated tests and GitHub Actions CI
>
> Tech: Python, Streamlit, Google Gemini, Pinecone, SQLite, PyMuPDF.
>
> Live demo (read-only, three demo documents): https://document-intelligence-ragghhj.streamlit.app/
> Code: https://github.com/vanshi13rathore/document-intelligence-rag
>
> Feedback is welcome.

---

## 3. Short project description for GitHub / portfolio profiles

**Document Intelligence RAG** — A PDF question-answering app with grounded answers and page-level citations. It uses PyMuPDF, Google Gemini embeddings and answers, Pinecone for vector search, SQLite for question-embedding caching, and Streamlit for the UI. It includes a read-only public demo, resumable ingestion, citation validation, refusal handling, 280 automated tests, and GitHub Actions CI.
Live: https://document-intelligence-ragghhj.streamlit.app/ · Code: https://github.com/vanshi13rathore/document-intelligence-rag

---

## 4. 60-second interview explanation

"I built a PDF question-answering app called Document Intelligence RAG. You upload a PDF, the app extracts text page by page, splits it into chunks, creates embeddings with Google Gemini, and stores them in Pinecone. When you ask a question, it embeds the question, finds the five most similar chunks, drops weak matches below a similarity threshold, and asks Gemini to answer using only those chunks. Answers show citations like `[file.pdf, page 12]`, and after generation the app removes any citation that was not in the retrieved chunks. If the document does not contain the answer, it refuses instead of guessing. I also added a SQLite cache for repeated questions, a read-only public demo with only three approved PDFs, 280 automated tests, and CI. The live demo is at document-intelligence-ragghhj.streamlit.app."

---

## 5. 2-minute interview explanation

"Document Intelligence RAG is a question-answering system for PDF files. The goal was to answer questions from real documents and always show where each fact came from, instead of letting a chatbot answer without evidence.

There are two flows. For ingestion, the app validates the PDF, extracts text page by page with PyMuPDF, and splits each page into chunks of up to 1,000 characters with 150 characters of overlap. Each chunk keeps the document ID, file name, page number, and a stable chunk ID. Gemini embeds the chunks into 768-dimensional vectors with the document task type, and Pinecone stores the vectors with that metadata. Ingestion is resumable: chunks already stored are not embedded again, and new chunks are verified before old ones are removed.

For questions, the user picks one document in the chat selector. The question is embedded with the query task type, using a SQLite cache so repeated questions skip the Gemini call. Pinecone returns the top five matches with a document filter applied inside Pinecone, then a threshold drops weak matches. If nothing passes, the app returns a fixed refusal without calling Gemini. Otherwise Gemini receives a strict system prompt, numbered excerpts with file and page headers, and the last few conversation turns. The answer streams to the Streamlit UI as it is generated. Afterwards, a sanitizer removes any citation that does not match a retrieved chunk, the final text replaces the streamed text if needed, and the Sources panel is built only from retrieved chunks. Refusals show no sources.

I also handled practical issues: Gemini rate limits and retry delays, a 120-second cap so daily-quota errors fail instead of blocking, streaming errors that keep partial text but do not save it, and a public demo mode that forces a separate Pinecone namespace and blocks upload and delete in the UI, pipeline, and CLI.

The project has 280 automated tests with fake Gemini and Pinecone clients, CI on every push, and a small 12-question retrieval evaluation. The live read-only demo is at document-intelligence-ragghhj.streamlit.app, and the code is on GitHub under vanshi13rathore."
