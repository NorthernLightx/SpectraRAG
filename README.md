# SpectraRAG

[![ci](https://github.com/NorthernLightx/spectrarag/actions/workflows/ci.yml/badge.svg)](https://github.com/NorthernLightx/spectrarag/actions/workflows/ci.yml)
[![docker](https://github.com/NorthernLightx/spectrarag/actions/workflows/docker.yml/badge.svg)](https://github.com/NorthernLightx/spectrarag/actions/workflows/docker.yml)
[![security](https://github.com/NorthernLightx/spectrarag/actions/workflows/security.yml/badge.svg)](https://github.com/NorthernLightx/spectrarag/actions/workflows/security.yml)
[![python 3.12](https://img.shields.io/badge/python-3.12-blue)](https://www.python.org/downloads/release/python-3120/)
[![license: MIT](https://img.shields.io/badge/license-MIT-green)](./LICENSE)

## What is SpectraRAG

SpectraRAG is a self-hosted multimodal RAG system that answers questions from charts,
scanned tables, slides and speech, across PDFs, talk videos and audio, and
points to the page or timestamp each answer came from. Also in the repo:

- Multimodal ingestion: Docling for PDFs, Whisper for recordings
- An eval harness on human-labelled golden sets
- A per-query recall gate in CI
- ADRs documenting the ablations behind its defaults

**▶ Live demo: <https://spectrarag-demo.web.app>**

![Asking which surrogate losses a paper's Table 1 compares: the answer cites the table, and its source opens the page with the table boxed. Then asking about a talk: the answer cites slide 24, and its source opens the video at 5:01 on that chart](docs/assets/demo.webp)

## Highlights

- **Finds answers in figures, tables and scans.** Each question searches both
  the text and the page images, and the results are merged into one ranked list
  of pages.
- **Points at the figure.** Figures and tables are indexed with their captions
  and positions, so an answer can show the exact region on the page.
- **Recordings (preview).** Talk videos and audio are transcribed into timed
  segments, and results come with start and end times.
- **Citations you can check.** Answers cite the passages and page images they
  use.
- **Runs without a GPU.** `spectrarag serve` needs no GPU and no other services.
- **Any model.** Search needs no LLM. `/answer` calls a model through
  OpenRouter, and `/context` returns the prompt so you can send it to your own.
- **Add PDFs while it runs.** `POST /ingest`, off by default.
- **Measured.** Search is benchmarked, and CI blocks a change that makes it find
  fewer right pages.

## How it works

![SpectraRAG architecture: documents are indexed once as text (Docling and Whisper, then BGE-M3 and BM25) and as page images (ColQwen2). Each question searches both indexes, the results are merged per page, and a vision LLM answers, citing pages and timestamps.](docs/assets/architecture.svg)

- **Index (steps 1 and 2).** Docling splits each PDF into passages, figures
  and tables, indexed for keyword and meaning search (BM25 and BGE-M3). Each
  page is also indexed as an image (ColQwen2); this is the page index.
  Recordings are transcribed by Whisper into timed passages, and a talk's
  slides join the page index.
- **Search (step 3).** Each question runs on both indexes, and the two result
  lists are merged page by page (weighted reciprocal-rank fusion).
- **Answer (steps 4 and 5).** A vision model reads the top passages and their
  page images, then answers with citations.

## Results

Finding the right page on [MMDocIR](https://arxiv.org/abs/2501.08828), a
public benchmark of questions about long documents. The search corpus is the
218 documents of up to 60 pages in its evaluation set; the table covers the
1,029 questions on the 200 of them that MMLongBench-Doc does not also use
([selection](./docs/results.md#mmdocir-where-routing-stops-paying)). From one
recorded run
([`data/eval/mmdocir-depth50-legs.json.gz`](./data/eval/mmdocir-depth50-legs.json.gz)):
share of correct pages in the top 5 and top 10 results.

| search | top 5 | top 10 |
|---|---|---|
| text only | 0.42 | 0.46 |
| text and page images | 0.70 | 0.79 |
| page images only | **0.75** | **0.80** |

Answers, on 150 of the 1,029 questions above
([`data/golden/mmdocir-gen150.yaml`](./data/golden/mmdocir-gen150.yaml)): the
same mix of kinds as the full set, 69 text, 48 figure and 33 table questions
from 92 documents. Each ran the way the demo runs: text and page-image search
together, the top 5 pages go to `gemma4:31b`, which reads them and answers, and
`gpt-oss:120b` grades each answer against MMDocIR's reference answer. MMDocIR
asks each question about one document
("How many authors are listed in the paper?"), so the first row limits the
search to that document; the second searches all 218, like the table above.
Receipts: [`one document`](./data/eval/answers-mmdocir-gen150-scoped.json.gz),
[`all documents`](./data/eval/answers-mmdocir-gen150-unscoped.json.gz).

| search | correct | declined to answer | wrong |
|---|---|---|---|
| within the question's document | **0.58** | 0.11 | 0.31 |
| across all 218 documents | 0.50 | 0.14 | 0.36 |

Method and full numbers: [`docs/results.md`](./docs/results.md).

Recordings: each question is searched within its own recording, against a
random order of that recording's segments.

| recordings | questions | right segment first | right segment in top 3 |
|---|---|---|---|
| talks with slides ([MCIF](https://arxiv.org/abs/2507.19634)) | 192 | 0.57 (random 0.10) | 0.82 (random 0.28) |
| meetings ([QMSum](https://arxiv.org/abs/2104.05938) on AMI) | 123 | 0.46 (random 0.17) | 0.75 (random 0.39) |

## Install and quickstart

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/NorthernLightx/spectrarag
cd spectrarag
uv sync --extra dev
uv run spectrarag serve
```

This serves the demo set that ships in the repo: 20 arXiv papers and 3 recorded
talks, indexed for text search, with their page images. Page-image search needs
its own index, built on a GPU (see [Page-image search](#page-image-search)).
The first run downloads the embedding and reranking models, about 3 GB. The
API is at <http://localhost:8000>, with interactive docs at `/docs`.

```bash
curl -s localhost:8000/query -H "Content-Type: application/json" \
    -d '{"text": "What does Figure 1 in HERMES++ illustrate?", "top_k": 5}'
```

For answers with citations, set `RAG_OPENROUTER_API_KEY` in `.env` and send the
same body to `/answer`. To answer with a local Ollama model instead, set
`RAG_ANSWER_PROVIDER=ollama` and `RAG_DEFAULT_CHAT_MODEL` to a vision model you
have pulled.

## Usage

### Query and answer

| route | what it does |
|---|---|
| `POST /query` | search only; `filters.paper_id` limits it to one document |
| `POST /answer` | search, then an answer with citations, through OpenRouter or Ollama |
| `POST /context` | the prompt for one question, for a client that calls its own model |
| `POST /ingest` | add a PDF while it runs (needs `RAG_ENABLE_UPLOAD=true`) |
| `GET /papers`, `GET /figures` | the indexed documents, and their figures and tables |
| `GET /pages/...` | page images, when `RAG_PAGES_DIR` is set |
| `GET /health` | status, and a fingerprint of the search settings |
| `POST /query/dci` | experimental: an LLM agent searches the text with grep instead of the indexes (OpenRouter key in `X-OpenRouter-Key`, or the server's) |

The live demo is a separate web app built on this API.

### Your own client

1. Send the question to `/query`. Each result has a `chunk_id`, its
   `page_numbers`, and its place on the page: `metadata.bbox` for a passage on
   one page, or `metadata.page_bboxes`, a box per page keyed by page number, for
   one that runs across pages. Boxes are in PDF points from the top-left
   corner. Page images render at 150 DPI, so multiply by 150/72 for pixels.
2. To answer with your own model, send the question and those results to
   `/context`. It returns chat messages in the usual chat-completions shape,
   except that each page image is a reference,
   `{"type": "page_image", "paper_id": ..., "page": ...}`. Fetch
   `/pages/<paper_id>/<paper_id>_p<page>.png` and put the image in its place in
   the format your model takes. `/answer` does this step on the server.
3. The model cites chunk ids in square brackets. Keep only the ids listed in
   `context_ids`: models make up ids that look real.
4. For a chat, rewrite a follow-up such as "and in Table 2?" into a question
   that stands alone before searching, and pass the earlier turns to `/context`
   as `prior_turns` (`{"role": ..., "text": ...}`). `/query` and `/answer`
   take one question with no history.

A browser client on another origin needs that origin in `RAG_CORS_ORIGINS`.

An MCP host, such as Claude Code, can search a running API through
`spectrarag mcp`, a stdio MCP server. Register it in the host's MCP settings:

```json
{"mcpServers": {"spectrarag": {"command": "uv", "args": ["run", "--extra", "mcp",
  "--directory", "/path/to/SpectraRAG", "spectrarag", "mcp", "--api", "http://127.0.0.1:8000"]}}}
```

`search_documents` returns the `/context` passages and page images for one
question, and `list_documents` lists the indexed documents. The page images
come to a few MB per search; pass `page_images: false` if the host rejects
large tool results.

### Add your own data

| you have | run | you get |
|---|---|---|
| one PDF, while the server runs | `POST /ingest` | text search |
| a folder of PDFs | `spectrarag ingest` (Docker Qdrant and Ollama) | text search |
| talk videos or audio | `scripts.ingest_media` | search over the transcript, with times |
| PDFs, or a talk's slides | `scripts.build_visual_index` (CUDA GPU) | page-image search |

#### One PDF while the server runs

It is searchable right away, by text.

```bash
RAG_ENABLE_UPLOAD=true uv run spectrarag serve
curl -F "file=@mydoc.pdf" localhost:8000/ingest
```

#### A folder of PDFs

This path runs Qdrant and the embedding model in Docker:

```bash
cp .env.example .env
docker compose up -d qdrant ollama
docker exec rag-ollama ollama pull bge-m3
uv run spectrarag ingest --pdf-dir ./mydocs --collection my_corpus
```

Set `RAG_CORPUS_COLLECTION=my_corpus` in `.env`, then start the API with
`uv run uvicorn src.api.main:app --port 8000`.

#### Recordings (preview)

Videos (mp4, mov, mkv, webm) and audio (mp3, wav, m4a, flac, ogg, opus, aac)
join the index `spectrarag serve` uses. Stop the server first; the local index
takes one process at a time.

```bash
uv sync --extra dev --extra media
uv run python -m scripts.ingest_media --media-dir ./recordings \
    --pages-dir data/pages --qdrant path:./qdrant_local --collection rag_corpus
uv run spectrarag serve
```

A recording's id is its file name without the extension. Each result from it
has `start_s` and `end_s` in its metadata.

#### Page-image search

Build the page index on a CUDA GPU (8 GB is enough); searching it runs on CPU.
For the demo set, the second command adds the talks' slides:

```bash
uv run spectrarag fetch
uv run python -m scripts.build_visual_index
uv run python -m scripts.build_visual_index --pages-only \
    --paper-id wJAPXMIoIG --paper-id csJIsDTYMW --paper-id DyXpuURBMP
RAG_ENABLE_MULTIMODAL=true uv run spectrarag serve
```

For your own recordings, pass their ids to `--paper-id`. For a folder of PDFs in
the Docker setup:

```bash
uv run python -m scripts.build_visual_index --pdf-dir ./mydocs \
    --qdrant http://localhost:6333 \
    --corpus-collection my_corpus --collection my_corpus_visual
```

Then set `RAG_ENABLE_MULTIMODAL=true` and `RAG_VISUAL_COLLECTION=my_corpus_visual`.
If answers live mostly in figures and scans, try `RAG_VISUAL_FUSION_WEIGHT=2`.

### Configuration

Set these in `.env` or the environment.

| variable | what it does | default |
|---|---|---|
| `RAG_ANSWER_PROVIDER` | who answers `/answer`: `openrouter`, or `ollama` (no key) | `openrouter` |
| `RAG_OPENROUTER_API_KEY` | key for `/answer` through OpenRouter | unset |
| `RAG_OLLAMA_BASE_URL` | Ollama server | `http://localhost:11434` |
| `RAG_DEFAULT_CHAT_MODEL` | model `/answer` calls | `anthropic/claude-sonnet-4.6` |
| `RAG_PUBLIC_API_KEY` | key every request must send, except `/health` and the docs | unset (no auth) |
| `RAG_CORS_ORIGINS` | comma-separated origins a browser client may call from | unset (same origin only) |
| `RAG_QDRANT_URL` | Qdrant server URL, or `path:<dir>` for a local store | `http://localhost:6333`; `spectrarag serve` uses `path:./qdrant_local` |
| `RAG_CORPUS_COLLECTION` | text collection to serve | `rag_corpus` |
| `RAG_ENABLE_MULTIMODAL` | turn on page-image search | `false` |
| `RAG_VISUAL_COLLECTION` | page index collection | `rag_corpus_visual` |
| `RAG_PAGES_DIR` | page images for `/pages` and the answer model | unset; `spectrarag serve` uses `data/pages` when present |
| `RAG_VISUAL_FUSION_WEIGHT` | weight of page-image results when merging | `1` |
| `RAG_ENABLE_UPLOAD` | allow `POST /ingest` | `false` |
| `RAG_PROFILE` | settings profile | unset; `spectrarag serve` uses `cpu` |

## Limitations

- Building the page index needs a CUDA GPU. Searching it runs on CPU.
- `POST /ingest` has no rate limit. On a shared deploy, keep
  `RAG_ENABLE_UPLOAD` off or set `RAG_PUBLIC_API_KEY`.
- One collection at a time; no user accounts or connectors.
- The demo papers are mostly text, so page-image search adds little on them.
- Recordings are a preview: no speaker labels, and the live demo has three talks.
- `spectrarag ingest` needs Docker Qdrant and Ollama. The self-contained index
  that `spectrarag serve` uses takes new PDFs only through `POST /ingest`, one
  at a time.
- Transcription takes about 25 minutes per hour of audio on 8 CPU threads, so
  recordings are indexed from the command line; `POST /ingest` takes PDFs only.

## Evals

```bash
uv run python -m scripts.eval_run --profile cpu --pdf <files> --golden <golden.yaml>
uv run python -m scripts.check_regression --baseline <baseline.json> --candidate <run.json>
```

`eval_run` scores search, and optionally answers, on a set of questions with
known answers, and writes the results as JSON. `check_regression` fails if a
score drops more than 5% below a committed baseline.

On every push, CI runs the served setup on the demo papers, with and without
page-image search, and fails if any question loses a correct page from its top
10. CI has no GPU, so page-image results are replayed from a recording.

The LLM judge sees only text, so it can mark down a right answer read from an
image; for those, compare with the known answer.

Question-set format, metrics, and how to reproduce the numbers above:
[`docs/evals.md`](./docs/evals.md).

## Development

```bash
uv sync --extra dev
uv run ruff check . && uv run ruff format --check .
uv run mypy src tests scripts          # strict
uv run pytest -q -m "not slow and not integration"
```

CI also runs the slow and integration tests. To run the checks and a secret
scan before each push: `git config core.hooksPath .githooks`.

```
src/        API, retrievers, ingestion, eval, observability
scripts/    CLI entry points: ingest, index, eval, regression
data/       eval baselines, golden sets, the demo manifest
docs/       results, eval method, design notes
tests/      unit and integration suites
```

Contributing: [`CONTRIBUTING.md`](./CONTRIBUTING.md). Design notes:
[`docs/decisions/`](./docs/decisions/README.md).

## References

- **Models:** [ColQwen2](https://huggingface.co/vidore/colqwen2-v1.0) from the
  ColPali line ([arXiv:2407.01449](https://arxiv.org/abs/2407.01449)),
  [BGE-M3](https://huggingface.co/BAAI/bge-m3)
  ([arXiv:2402.03216](https://arxiv.org/abs/2402.03216)), the
  [ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2)
  and [BGE-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3)
  rerankers, [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo)
  through [faster-whisper](https://github.com/SYSTRAN/faster-whisper).
- **Libraries:** [Docling](https://github.com/docling-project/docling)
  ([arXiv:2408.09869](https://arxiv.org/abs/2408.09869)),
  [Qdrant](https://qdrant.tech/), [rank-bm25](https://github.com/dorianbrown/rank_bm25),
  [PyMuPDF](https://github.com/pymupdf/PyMuPDF),
  [FastAPI](https://fastapi.tiangolo.com/), [OpenRouter](https://openrouter.ai/),
  [Ollama](https://ollama.com/), [OpenTelemetry](https://opentelemetry.io/),
  [Sentry](https://sentry.io/), [Langfuse](https://langfuse.com/).
- **Benchmarks:** [MMDocIR](https://arxiv.org/abs/2501.08828),
  [MMLongBench-Doc](https://arxiv.org/abs/2407.01523),
  [MCIF](https://arxiv.org/abs/2507.19634) (CC BY 4.0; the demo animation shows one of its talks),
  [QMSum](https://arxiv.org/abs/2104.05938) on the AMI Meeting Corpus
  (CC BY 4.0), and [BRIGHT](https://arxiv.org/abs/2407.12883) for the agentic
  search endpoint, which follows
  [arXiv:2605.05242](https://arxiv.org/abs/2605.05242).
- **Comparison** with other document-RAG tools:
  [`docs/comparison.md`](./docs/comparison.md).

## License

MIT. See [`LICENSE`](./LICENSE).
