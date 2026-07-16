"""
FinLens — ml-service/retrieval/embeddings.py

Embedding provider interface and SentenceTransformer implementation.

Design decisions:
  - The SentenceTransformer model is lazy-loaded on first embed call (embed() or
    embed_batch()). This avoids the ~2-3 s cold-start cost at
    module import time and lets tests import this module without triggering
    a full model download.
  - Dimension is validated on first load; a mismatch raises ValueError
    immediately rather than silently inserting wrong-sized vectors into
    pgvector (which would fail anyway but with a cryptic DB error).
  - Protocol-based interface (structural subtyping) keeps the type contract
    explicit without forcing concrete inheritance on future providers
    (e.g. OpenAI Embeddings, Cohere, etc.).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import BaseModel
from pydantic_settings import BaseSettings

logger = logging.getLogger(__name__)
ML_SERVICE_ENV = Path(__file__).resolve().parents[1] / '.env'


# ── Configuration ─────────────────────────────────────────────────────────────

class EmbeddingSettings(BaseSettings):
    """Reads from .env / environment variables."""

    embedding_model: str = "BAAI/bge-large-en-v1.5"
    embedding_dimension: int = 1024
    embedding_local_files_only: bool = False

    model_config = {"env_file": ML_SERVICE_ENV, "extra": "ignore"}


# ── Protocol (structural typing) ──────────────────────────────────────────────

@runtime_checkable
class EmbeddingProvider(Protocol):
    """Structural interface for all embedding providers.

    Any class that implements embed() and embed_batch() satisfies this
    protocol without needing to inherit from it.
    """

    @property
    def dimension(self) -> int:
        """Number of dimensions in the output embedding vector."""
        ...

    def embed(self, text: str) -> list[float]:
        """Return a single normalised embedding for ``text``."""
        ...

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Return embeddings for a batch of texts.

        Implementations should use the model's native batching where
        available rather than calling embed() in a loop.
        """
        ...


# ── Result model ──────────────────────────────────────────────────────────────

class EmbeddingResult(BaseModel):
    """Typed container returned alongside chunk data to the ingest script."""

    text: str
    vector: list[float]
    model_name: str
    dimension: int


# ── SentenceTransformer implementation ────────────────────────────────────────

class SentenceTransformerEmbedder:
    """HuggingFace SentenceTransformers-backed embedding provider.
 
    Lazy loading: the underlying SentenceTransformer model is lazy-loaded on
    first embed call. This keeps module-level import fast and side-effect-free.
 
    Usage:
        embedder = SentenceTransformerEmbedder()
        vector = embedder.embed("What is Apple's long-term debt?")
        # Model is lazy-loaded on this first embed call (~2-3 s); subsequent calls are fast.
    """

    def __init__(
        self,
        model_name: str | None = None,
        expected_dimension: int | None = None,
    ) -> None:
        settings = EmbeddingSettings()
        self._model_name: str = model_name or settings.embedding_model
        self._expected_dimension: int = expected_dimension or settings.embedding_dimension
        self._local_files_only: bool = settings.embedding_local_files_only
        self._model = None  # loaded lazily

    # ── Lazy loader ───────────────────────────────────────────

    def _ensure_loaded(self) -> None:
        """Load the SentenceTransformer model on first access."""
        if self._model is not None:
            return

        # Import is deferred here so that importing this module does NOT
        # trigger a sentence-transformers load (which downloads model weights).
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415

        logger.info(
            "Loading embedding model '%s' (first call; subsequent calls will be fast; local_files_only=%s)",
            self._model_name,
            self._local_files_only,
        )
        self._model = SentenceTransformer(
            self._model_name,
            local_files_only=self._local_files_only,
        )

        # Validate dimension immediately so we fail early with a clear message
        # rather than getting a cryptic pgvector INSERT error later.
        probe = self._model.encode("probe", normalize_embeddings=True).tolist()
        actual_dim = len(probe)
        if actual_dim != self._expected_dimension:
            raise ValueError(
                f"Embedding model '{self._model_name}' produces {actual_dim}-d vectors "
                f"but the DB schema expects {self._expected_dimension}-d (VECTOR({self._expected_dimension})). "
                "Update EMBEDDING_DIMENSION in .env or change the model."
            )

        logger.info(
            "Embedding model loaded: '%s' → %d-d vectors",
            self._model_name,
            actual_dim,
        )

    # ── Public interface ──────────────────────────────────────

    @property
    def dimension(self) -> int:
        return self._expected_dimension

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed(self, text: str) -> list[float]:
        """Embed a single text string.

        Uses L2-normalised output so that cosine similarity equals dot product.
        This matches the ``vector_cosine_ops`` index in pgvector.
        """
        self._ensure_loaded()
        vector: list[float] = self._model.encode(  # type: ignore[union-attr]
            text,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()
        return vector

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts.

        Leverages SentenceTransformer's native batching for efficiency.
        Recommended for ingestion workloads.
        """
        self._ensure_loaded()
        vectors: list[list[float]] = self._model.encode(  # type: ignore[union-attr]
            texts,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 50,
            batch_size=32,
        ).tolist()
        return vectors

    def embed_with_metadata(self, text: str) -> EmbeddingResult:
        """Embed text and return a typed result including model provenance."""
        return EmbeddingResult(
            text=text,
            vector=self.embed(text),
            model_name=self._model_name,
            dimension=self._expected_dimension,
        )
