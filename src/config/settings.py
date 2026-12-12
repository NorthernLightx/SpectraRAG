"""Runtime configuration: Pydantic Settings layered over a YAML default.

.env is loaded once in src/__init__.py before any os.environ.get() runs.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_CONFIG_PATH = Path(__file__).parent / "default.yaml"
PROFILES_DIR = Path(__file__).parent / "profiles"
_ENV_PREFIX = "RAG_"


class Settings(BaseSettings):
    """Runtime configuration. RAG_-prefixed env vars override YAML."""

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=None,
        extra="ignore",
        case_sensitive=False,
    )

    env: str = "local"
    log_level: str = "INFO"
    # Named overlay from src/config/profiles/<profile>.yaml, applied over
    # default.yaml and under env vars. `cpu` is the retrieval stack the Cloud
    # Run image and `spectrarag serve` run; eval_run --profile cpu measures it.
    profile: str | None = None

    default_chat_model: str = "anthropic/claude-sonnet-4.6"
    # Who answers /answer: OpenRouter on `openrouter_api_key`, or the Ollama at
    # `ollama_base_url`, which needs no key. `default_chat_model` names the
    # model in either.
    answer_provider: Literal["openrouter", "ollama"] = "openrouter"
    default_embed_model: str = "bge-m3"
    # ADR 0008: ColPali-family checkpoint for the visual leg of routing.
    # Default fits an 8 GB GPU; the 3 B+ tier (ColQwen2.5-v0.2,
    # ColQwen3 and others) needs ≥7 GB free GPU and is opt-in via this knob.
    visual_model: str = "vidore/colqwen2-v1.0"

    openrouter_api_key: SecretStr | None = None
    # Optional shared-secret gate for /answer + /query. Unset = no auth (dev
    # default). Set this in any deployed env so the LLM-spending endpoints
    # can't be hit by drive-by traffic. Health + OpenAPI metadata routes stay
    # exempt.
    public_api_key: SecretStr | None = None
    # Comma-separated allowed origins for CORS, set when the frontend is served
    # from a separate host (decoupled deploy). Empty = same-origin only, no CORS.
    cors_origins: str = ""
    top_k: int = Field(default=5, ge=1)
    # Candidate pool per text-leg retriever: dense and BM25 each return this
    # many before RRF. The name predates the explicit rerank_input_size below.
    rerank_top_k: int = Field(default=50, ge=1)
    # How many RRF-fused candidates the cross-encoder scores.
    rerank_input_size: int = Field(default=50, ge=1)
    # ADR 0009 length penalty on the cross-encoder score. The served text leg has
    # always run with it on; eval_run defaults it off (--rerank-length-norm).
    rerank_length_norm: bool = True
    # Cross-encoder for the pipeline reranker (sentence-transformers CrossEncoder
    # id). Default is the bge-reranker-v2-m3 the eval baseline uses (ADR 0014).
    # The `cpu` profile swaps in a small MiniLM cross-encoder: bge-reranker-v2-m3
    # is 568M params and reranking the candidate pool on CPU costs minutes per
    # query; MiniLM is ~25x smaller.
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    hybrid_alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    # When True (default), the pipeline retriever drops candidates tagged
    # role="decoration" (ADR 0022's logo/icon/glyph picture-detections) from
    # both retrieval legs before rerank/return. Their only indexed text is an
    # id-stub placeholder, so they add ~zero recall but consume rerank slots.
    # `figure`, `unlabeled`, and role-less text chunks are unaffected. The flag
    # exists so the eval can A/B the retrieval impact (resolves the retrieval-
    # side filter ADR 0022 deferred to its own measurement).
    exclude_decoration_chunks: bool = True
    # ADR 0008: when True (default) and a visual retriever is wired,
    # /answer dispatches via RoutingRetriever (text-only vs RRF-fused
    # text+visual per query category). False forces text-only, useful for
    # baseline comparisons or when the visual model is unavailable.
    enable_routing: bool = True
    # When True, `_wire_retriever_from_settings` attempts to build the visual
    # leg (ColQwen2 multivector index) and the LLM classifier so /answer
    # serves the full multi-modal stack. Default False because the visual
    # leg requires GPU + pre-rendered page PNGs (`pages_dir`) and 5-30 min
    # of startup time for embedding. When prerequisites aren't met, wiring
    # silently falls back to text-only, the same behaviour as today's default
    # production deploy. Local dev with a populated `pages_dir` flips this
    # on to exercise the end-to-end multi-modal path.
    enable_multimodal: bool = False
    # Experimental opt-in: agentic DCI retrieval at /query/dci. Off by default:
    # text-only, slow (a multi-step LLM loop), and the agent runs server-side, so
    # the route needs an OpenRouter key (the server's, or the caller's per-request).
    enable_dci: bool = False
    dci_model: str = "qwen/qwen3-235b-a22b-2507"
    # ADR 0029: opt-in runtime document upload at POST /ingest. Off by default so
    # the public demo keeps its baked corpus with no upload surface; set
    # RAG_ENABLE_UPLOAD=true on a local or trusted deploy to append PDFs at runtime.
    enable_upload: bool = False
    # Optional override for the LLM classifier model. When `enable_multimodal`
    # is on AND `openrouter_api_key` is set, RoutingRetriever uses the LLM
    # classifier (one cheap per-query LLM call) instead of ADR 0008's regex. The LLM
    # closes the dispatch gap on natural-language queries that don't carry
    # "Figure X" / "Table N" keywords (run cc45831697b6 → exp_classifier_dispatch:
    # regex 17 % vs LLM 72 % hybrid dispatch on MMLongBench).
    classifier_model: str = "openai/gpt-4o-mini"
    # ADR 0013: with no OpenRouter key (Ollama-only deploys) the API builds
    # the classifier on this local Ollama model instead of falling back to
    # the regex. Measured on MMLongBench (correct 20-doc corpus, page-level):
    # regex router recall@10 0.741 -> gemma3:4b router 0.821 (+10.8 %, ~80 %
    # of the oracle-routing ceiling 0.841).
    classifier_ollama_model: str = "gemma3:4b"

    max_context_tokens: int = Field(default=8000, ge=512)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)

    # Refusal gate (ADR 0006, ADR 0009 follow-up): when every reranked result
    # scores under this, the Generator refuses instead of calling the LLM.
    # "auto" looks up the value calibrated for `reranker_model` in
    # src/rag/rerank.py (0.105 for bge-reranker-v2-m3, from
    # scripts/calibrate_refusal.py on golden v3); a model with no calibration
    # leaves the gate off. A float applies as given. None disables the gate.
    refusal_score_threshold: float | Literal["auto"] | None = "auto"

    # ADR 0032: `hybrid` runs both legs on every query and skips the classifier.
    # `category` (ADR 0008) and `cascade` (ADR 0010) are opt-in cost knobs.
    # `cascade` raises at wiring time without a threshold, calibrated per corpus
    # by scripts/calibrate_cascade.py.
    routing_mode: Literal["category", "cascade", "hybrid"] = "hybrid"
    cascade_confidence_threshold: float | None = None

    # ADR 0023: visual-leg weight for page-level RRF on the hybrid path. The
    # fused per-page score becomes 1/(k+rank_text) + w/(k+rank_visual), so w>1
    # biases fusion toward the visual leg. Default 1.0 reproduces the
    # equal-weight fusion ADR 0008 shipped exactly, with no silent baseline change.
    # On MMLongBench (~93 % visual) w=5 lifts figure recall@10 0.729 -> 0.807
    # (beats both equal-weight and visual-only). But the cross-corpus eval
    # (ADR 0023, v3 arXiv) showed w>1 REGRESSES text-heavy corpora, so this is
    # per-corpus: visual-heavy set ~5, text-heavy keep 1.0. w>1 is validated on
    # figure/table only (multi_hop and cascade fall-back fusion inherit it
    # unmeasured). w=0 still surfaces visual-only pages at RRF score 0; it is NOT
    # a text-only switch. Only affects hybrid-routed queries; text-routed
    # queries are unaffected.
    visual_fusion_weight: float = Field(default=1.0, ge=0.0)
    # How many results each leg returns to the page-level fusion when that is
    # more than the request's top_k. None fuses the two top_k lists, which is
    # what every committed baseline measured; at that depth any weight above
    # ~1.15 reduces to the visual leg's pages (see `fused_page_order`).
    fusion_depth: int | None = Field(default=None, ge=1, le=100)

    # When set, the production Generator attaches the rendered page PNG
    # (`<pages_dir>/<paper>/<paper>_pN.png`) for any visual RetrievalResult to
    # the LLM call as an OpenAI-compat content-block. Pair with a vision-capable
    # `default_chat_model` (gpt-4o-mini, gpt-4o, claude-sonnet-4.x, qwen3-vl,
    # …). Non-vision models will return 400 when sent images. Unset = text-only
    # behaviour (the previous default).
    pages_dir: Path | None = None

    # ADR 0024: route-by-fit page budget for the production /answer path. When set
    # AND the query is paper-scoped (Query.filters['paper_id'], ADR 0009) AND the
    # named document's page count <= this budget, /answer feeds the WHOLE
    # document's page images instead of the top-k RAG cut, the measured +0.12
    # lever on docs that fit (ADR 0024). Larger docs, and any corpus query that
    # doesn't name a paper, fall back to RAG. Default None keeps the top-k path
    # unchanged. Requires `pages_dir` + a vision `default_chat_model`. The
    # generator's per-call vision-image cap is raised to this budget so a fitting
    # document isn't silently truncated. Sizing caveat: feeding many page images
    # is a large payload. ADR 0024 measured whole-doc choking the free tier on
    # big docs, so set the budget to your model's context + cost envelope.
    page_budget: int | None = Field(default=None, ge=1)

    # ADR 0025: structured-extraction backend (operator/deploy choice, not a
    # per-query one). When not "none" the operator opts a structured extractor
    # into the pipeline. It transcribes a page's tables/charts to text offline
    # so the reader gets the data alongside the pixels (the +0.12 lever). The
    # backends mirror the eval bench: "qwen-cloud" routes page images through
    # Ollama to a vision model (`extractor_model`); "mineru-local" POSTs them to
    # a local MinerU2.5 API server (`mineru_url`) that fits the 8 GB GPU and
    # matches the cloud on recall. Extraction is slow (~1-3 min/page for
    # mineru-local), so it belongs at ingest, not the query path. This selector
    # names the backend; the ingest-time consumer is gated on the lever clearing
    # significance. Default "none" leaves the pipeline unchanged.
    extractor_backend: Literal["none", "qwen-cloud", "mineru-local"] = "none"
    # Vision model for the "qwen-cloud" extractor, served via Ollama (its cloud
    # passthrough for :cloud tags). Ignored unless extractor_backend is qwen-cloud.
    extractor_model: str = "qwen3-vl:235b-cloud"
    # MinerU2.5 API server for the "mineru-local" extractor (model preloaded once
    # = efficient). Ignored unless extractor_backend is mineru-local.
    mineru_url: str = "http://127.0.0.1:8011"

    # Embedder backend for the FastAPI app's retrieval path. `ollama` is the
    # local-dev default (uses the docker-compose ollama sidecar).
    # `sentence_transformers` is the deploy default: in-process torch
    # inference of the same BAAI/bge-m3 model, no external service. Both
    # produce 1024-dim vectors, so the same qdrant snapshot is readable by
    # either path.
    embedder_backend: str = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    qdrant_url: str = "http://localhost:6333"
    # Collection wired into the FastAPI retriever at startup. Must match the
    # collection populated by `scripts/bootstrap_corpus.py` (its --collection
    # default is the same string). When the collection is missing or empty,
    # the API still boots, the retriever stays unwired, and /answer returns
    # 503 until a corpus is ingested.
    corpus_collection: str = "rag_corpus"
    # ADR 0028: multivector collection holding the persisted ColQwen2 page index
    # (scripts/build_visual_index.py), in the same embedded Qdrant as
    # corpus_collection. The serve path loads these vectors instead of
    # re-encoding pages at startup; empty or absent => the visual leg is
    # unavailable and routing degrades to text-only.
    visual_collection: str = "rag_corpus_visual"
    postgres_dsn: str = "postgresql+psycopg://rag:rag@localhost:5432/rag"
    langfuse_host: str = "http://localhost:3000"


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Config YAML at {path} must be a mapping, got {type(loaded).__name__}")
    return loaded


def profile_path(name: str) -> Path:
    path = PROFILES_DIR / f"{name}.yaml"
    if not path.exists():
        known = sorted(p.stem for p in PROFILES_DIR.glob("*.yaml"))
        raise ValueError(f"Unknown settings profile {name!r}; expected one of {known}")
    return path


def load_settings(config_path: Path | None = None, *, profile: str | None = None) -> Settings:
    """Load settings: YAML defaults < profile overlay < env vars.

    `profile` (or `RAG_PROFILE`) names an overlay in src/config/profiles/.
    Pydantic Settings normally treats constructor kwargs as highest priority,
    which would invert the precedence we want. So we strip any YAML key whose
    matching `RAG_*` env var is already set, letting env vars win.
    """
    yaml_values = _read_yaml(config_path or DEFAULT_CONFIG_PATH)
    profile = profile or os.environ.get(f"{_ENV_PREFIX}PROFILE") or None
    if profile:
        yaml_values = {**yaml_values, **_read_yaml(profile_path(profile)), "profile": profile}
    overrides = {
        key: value
        for key, value in yaml_values.items()
        if f"{_ENV_PREFIX}{key.upper()}" not in os.environ
    }
    return Settings(**overrides)
