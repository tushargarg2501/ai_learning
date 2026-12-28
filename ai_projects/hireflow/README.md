# HireFlow

HireFlow is a learning project that demonstrates an AI-assisted resume search
and job-description matching workflow. It accepts PDF resumes, indexes their
text in Pinecone, retrieves likely matches for a job description, and produces
a structured assessment with a locally running Ollama model.

HireFlow is a prototype and decision-support demonstration, not an automated
hiring system. Its output can be inaccurate or biased and must not be used as
the sole basis for employment decisions. A qualified human must review the
original application materials and independently assess candidates.

## Application screenshot

Candidate names and contact details are obscured in these screenshots.

![HireFlow candidate evaluation interface with identifying details redacted](assets/hireflow-ui-redacted.png)

![HireFlow evaluation results for eight candidates with identifying details redacted](assets/hireflow-ui-eight-candidates-redacted.png)

## What it does

- Serves a browser-based interface and REST API using FastAPI.
- Accepts one resume PDF or a ZIP archive containing PDFs.
- Extracts PDF text and splits it into overlapping sentence-aware chunks.
- Generates dense embeddings locally with Ollama's `nomic-embed-text`.
- Stores vectors and searchable metadata in a Pinecone index.
- Embeds a submitted job description with the same embedding model.
- Retrieves relevant resume chunks from Pinecone using dense cosine similarity.
- Reranks retrieved candidates locally with a Sentence Transformers
  CrossEncoder.
- Uses Ollama's `llama3.2:3b` through a LangChain prompt/LLM/parser chain to
  return a structured candidate assessment.
- Optionally records high-level application spans in Langfuse when its keys are
  configured.

## Architecture

```mermaid
flowchart LR
    Browser["Browser UI<br/>test_ui.html"]
    API["FastAPI<br/>api/main.py"]
    Upload["Upload route<br/>PDF / ZIP"]
    Reader["LlamaIndex<br/>PDF reader"]
    Splitter["LlamaIndex<br/>SentenceSplitter"]
    Embed["LangChain OllamaEmbeddings<br/>nomic-embed-text"]
    Pinecone[("Pinecone<br/>resume vectors + metadata")]
    JD["Job description"]
    QueryEmbed["Same Ollama embedding model"]
    Search["Pinecone dense<br/>cosine similarity, top 20 chunks"]
    Rerank["Local CrossEncoder<br/>dedupe + rerank"]
    Prompt["LangChain prompt"]
    LLM["Ollama Chat<br/>llama3.2:3b"]
    Parser["Pydantic output parser"]
    Result["Structured JSON<br/>shown in browser"]
    Langfuse["Optional Langfuse<br/>high-level spans"]

    Browser --> Upload --> API
    API --> Reader --> Splitter --> Embed --> Pinecone
    Browser --> JD --> API
    API --> QueryEmbed --> Search
    Pinecone --> Search --> Rerank --> Prompt --> LLM --> Parser --> Result --> Browser
    API -. optional traces .-> Langfuse
    Reader -. optional traces .-> Langfuse
```

### Resume ingestion

1. The browser sends a PDF or ZIP as multipart form data to
   `POST /api/upload/resumes`.
2. FastAPI saves the file under the operating system's temporary directory.
   ZIP files are extracted and only PDF entries are processed.
3. By default, FastAPI schedules resume processing with its in-process
   `BackgroundTasks` mechanism and returns before indexing is finished.
4. LlamaIndex `SimpleDirectoryReader` reads each PDF. LlamaIndex
   `SentenceSplitter` creates chunks with a configured size of 512 and overlap
   of 64.
5. The ingestion pipeline derives a candidate ID from an email found in the
   resume, falling back to a filename-based hash.
6. LangChain `OllamaEmbeddings` generates a 768-dimensional vector per chunk.
7. The Pinecone SDK creates the configured 768-dimensional cosine index if it
   does not exist, then upserts vectors and metadata in batches.

The index name defaults to `hireflow-resumes-ollama`. Stored metadata includes
candidate ID, source filename, chunk number/count, optional page metadata, and
up to the first 1,000 characters of each chunk. Pinecone receives embeddings
and this metadata; it is a hosted external service.

### Job-description retrieval and evaluation

1. The browser sends `jd_text` and optional `top_k` to `POST /api/evaluate`.
2. HireFlow embeds the job description with the same Ollama embedding model.
3. Pinecone returns up to 20 dense cosine-similar resume chunks. The retrieval
   code keeps the first result for each candidate ID.
4. A local CrossEncoder scores the job-description/resume-text pairs and
   returns the requested top candidates.
5. LangChain builds an evaluation prompt and calls local Ollama once per
   candidate.
6. `PydanticOutputParser` validates a structured result containing confidence
   score, verdict, strengths, gaps, and reasoning. FastAPI returns the results
   as JSON for the UI to render.

## Tools and frameworks

| Tool | Use in HireFlow |
| --- | --- |
| Python | Application and ingestion code |
| FastAPI / Uvicorn | HTTP API and local web server |
| LlamaIndex | PDF reading and sentence-aware text chunking |
| LangChain | Ollama embedding integration, prompt composition, model chain, and output parser |
| Ollama | Local embedding model (`nomic-embed-text`) and chat model (`llama3.2:3b`) |
| Pinecone | Hosted vector index and metadata storage |
| Sentence Transformers | Local CrossEncoder reranking |
| Pydantic | Request/response settings and evaluation output validation |
| Langfuse (optional) | High-level ingestion and evaluation spans |

This is a mixed-framework pipeline: LlamaIndex prepares PDF documents,
LangChain handles embeddings and generation, and the Pinecone SDK performs
vector index creation, search, and upsert. LlamaIndex is not the vector-store
writer in this implementation.

## Project layout

```text
hireflow/
├── api/
│   ├── main.py                 # FastAPI app, UI, health and architecture routes
│   └── routes/
│       ├── upload.py           # PDF/ZIP upload and background processing
│       └── evaluate.py         # Job-description evaluation endpoint
├── architecture/
│   ├── hireflow_architecture.svg
│   └── hireflow_end_to_end.html
├── generation/
│   ├── eval_chain.py           # Retrieval + per-candidate evaluation orchestration
│   ├── llm.py                  # Cached Ollama chat model
│   ├── parser.py               # Pydantic evaluation output
│   └── prompt.py               # Evaluation prompt
├── ingestion/
│   ├── loader.py               # LlamaIndex PDF loading
│   ├── chunker.py              # LlamaIndex chunking
│   ├── metadata.py             # Candidate identity
│   ├── embedder.py             # Ollama embeddings
│   ├── vector_store.py         # Pinecone index and vector upsert
│   └── pipeline.py             # Resume ingestion orchestration
├── observability/
│   └── langfuse.py             # Optional Langfuse observation wrapper
├── retrieval/
│   ├── query_embedder.py       # Job-description embedding
│   ├── retriever.py            # Pinecone dense vector search
│   ├── reranker.py             # Local CrossEncoder reranking
│   └── chain.py                # Retrieval orchestration
├── scripts/                    # Local verification helpers
├── test_ui.html                # Browser interface served at /
├── config.py                   # Settings and environment loading
└── requirements.txt
```

## Requirements

- macOS, Linux, or Windows with Python and `pip`
- Ollama installed and running locally
- Ollama models `nomic-embed-text` and `llama3.2:3b`
- A Pinecone account and API key
- Optional Langfuse project keys for tracing

The project has been exercised in a Python 3.13 environment. Dependency
compatibility may vary across Python versions.

## Setup

From the repository root:

```bash
cd ai_projects/hireflow
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

Start Ollama in another terminal if it is not already running, then download
the configured models:

```bash
ollama serve
ollama pull nomic-embed-text
ollama pull llama3.2:3b
```

Create `ai_projects/hireflow/.env` and set your own credentials and optional
observability settings:

```dotenv
PINECONE_API_KEY=your-pinecone-api-key

OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_EMBEDDING_MODEL=nomic-embed-text
OLLAMA_LLM_MODEL=llama3.2:3b
OLLAMA_EMBEDDING_DIMENSIONS=768

PINECONE_INDEX_NAME=hireflow-resumes-ollama
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1

# Optional. Use the base URL for your Langfuse region.
LANGFUSE_PUBLIC_KEY=your-langfuse-public-key
LANGFUSE_SECRET_KEY=your-langfuse-secret-key
LANGFUSE_BASE_URL=https://us.cloud.langfuse.com
```

`config.py` also loads values from `langchain_learning/.env` as a fallback for
settings absent from the HireFlow `.env`. Prefer a project-specific `.env` for
deployment and keep all credentials out of Git. The HireFlow `.env` is ignored
by Git.

Run the API from the HireFlow directory:

```bash
.venv/bin/python -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

Open:

- App: <http://127.0.0.1:8000/>
- Interactive API docs: <http://127.0.0.1:8000/docs>
- Health check: <http://127.0.0.1:8000/health>
- Architecture diagram: <http://127.0.0.1:8000/architecture>

The health endpoint verifies that the API process responds; it does not check
Pinecone or Ollama connectivity.

## API examples

### Upload a PDF

```bash
curl -X POST http://127.0.0.1:8000/api/upload/resumes \
  -F "file=@/path/to/resume.pdf"
```

Upload a ZIP containing PDFs by changing the file path to your ZIP archive.
The default response means the file was accepted for background processing,
not that Pinecone indexing has completed. Check the API terminal for ingestion
progress or failures.

### Evaluate candidates

```bash
curl -X POST http://127.0.0.1:8000/api/evaluate \
  -H "Content-Type: application/json" \
  -d '{
    "jd_text": "We are looking for a Python developer with API and cloud experience.",
    "top_k": 3
  }'
```

The response contains `total` and a `results` array. Each successful result
contains a rank and structured evaluation data. If no candidates are found,
the API returns HTTP 404. Upload and index resumes before testing evaluation.

## Langfuse tracing

Tracing is optional and is enabled when both `LANGFUSE_PUBLIC_KEY` and
`LANGFUSE_SECRET_KEY` are available to the process. Restart Uvicorn after
changing `.env`. The current custom traces cover resume ingestion,
job-description evaluation, retrieval/reranking, and per-candidate evaluation.
They record high-level inputs such as file type and `top_k`, and output counts
or status—not resume text, job-description text, candidate IDs, or filenames.

The app must execute an ingestion or evaluation operation to create traces;
opening the UI or calling `/health` does not. Background ingestion runs in the
API process after the upload response.

## Current limitations and security notes

- This is a local learning prototype, not a production-ready hiring platform.
- There is no user authentication or authorization. Do not expose the API
  publicly as configured.
- CORS currently allows all origins; production deployments need a restricted
  origin list and appropriate credential policy.
- Resume data is personal information. Pinecone stores vector embeddings and
  resume metadata, including a text excerpt and filename. Apply appropriate
  access controls, retention, consent, and deletion procedures before using
  real applicant data.
- Ollama runs locally by default, but Pinecone is an external hosted service.
  Keep its credentials private and review its data handling and region.
- Langfuse tracing is optional; verify your organization's privacy requirements
  before sending operational metadata to any hosted observability service.
- Upload handling uses FastAPI in-process background tasks by default. Work is
  not durable across process restarts, and the UI's immediate “Indexed” message
  should be interpreted as accepted for processing.
- A Celery branch is present in the upload route, but the referenced task and
  Celery application modules are not included in this project. The default UI
  does not use Celery.
- Ingestion deduplication is not active; its pipeline call is commented out.
- The candidate ranking and generated assessments can be incomplete, incorrect,
  or biased. Do not use the generated verdict as an automated hiring decision.

## Sharing the project

Before publishing a public repository or LinkedIn post:

1. Ensure `.env`, API keys, real resumes, and personal data are not committed.
2. Use synthetic or permissioned sample resumes in screenshots and demos.
3. Clearly describe the project as an AI-assisted prototype and include its
   limitations and human-review requirement.
4. Avoid presenting generated candidate verdicts as validated or fair hiring
   outcomes.

The interactive flow diagram is available in
[`architecture/hireflow_end_to_end.html`](architecture/hireflow_end_to_end.html).
