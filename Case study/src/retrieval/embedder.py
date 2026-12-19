# src/retrieval/embedder.py
"""
Embedding generation via local Ollama with batching and L2 normalization.
"""

import json
import urllib.error
import urllib.request
import numpy as np
from loguru import logger

from src.config import settings


class EmbeddingManager:
    """
    Generate and manage embeddings using a local Ollama model with:
    - Efficient batching via Ollama /api/embed
    - L2 normalization for cosine similarity
    - Instruction-aware embeddings (for asymmetric retrieval)
    """

    def __init__(self, model_name: str = None, base_url: str = None):
        self.model_name = model_name or settings.embedding.model_name
        self.base_url = (base_url or settings.embedding.ollama_base_url).rstrip("/")
        self.dimension = settings.embedding.dimension

        logger.info(f"Using Ollama embedding model {self.model_name} at {self.base_url}")

        # Instruction prefixes for asymmetric retrieval (BGE models perform better with these)
        self.query_prefix = "Represent this sentence for searching relevant passages: "
        self.passage_prefix = ""

    def _post_json(self, endpoint: str, payload: dict) -> dict:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{endpoint}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _ollama_embed(self, texts: list[str]) -> np.ndarray:
        """Fetch embeddings for a batch of strings from local Ollama."""
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        try:
            body = self._post_json("/api/embed", {"model": self.model_name, "input": texts})
            vectors = body["embeddings"]
        except urllib.error.HTTPError as err:
            if err.code != 404:
                detail = err.read().decode("utf-8", errors="ignore")
                raise RuntimeError(f"Ollama embedding failed ({err.code}): {detail}") from err
            # Fallback for older Ollama versions supporting only /api/embeddings
            vectors = [
                self._post_json("/api/embeddings", {"model": self.model_name, "prompt": t})["embedding"]
                for t in texts
            ]
        except urllib.error.URLError as err:
            raise RuntimeError(
                f"Could not connect to Ollama at {self.base_url}. Ensure Ollama is running and "
                f"`ollama pull {self.model_name}` has been run."
            ) from err

        embeddings = np.asarray(vectors, dtype=np.float32)
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        if embeddings.shape[0] > 0:
            self.dimension = embeddings.shape[1]

        if settings.embedding.normalize and embeddings.shape[0] > 0:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            embeddings = embeddings / norms

        return embeddings

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a search query with instruction prefix."""
        prefixed_query = self.query_prefix + query
        return self._ollama_embed([prefixed_query])[0]

    def embed_passages(
        self,
        passages: list[str],
        batch_size: int = None,
        show_progress: bool = False
    ) -> np.ndarray:
        """Embed multiple passages in batches."""
        if not passages:
            return np.empty((0, self.dimension), dtype=np.float32)

        batch_size = batch_size or settings.embedding.batch_size

        if self.passage_prefix:
            passages = [self.passage_prefix + p for p in passages]

        batches = []
        total = len(passages)
        for i in range(0, total, batch_size):
            batch = passages[i:i + batch_size]
            if show_progress:
                logger.info(f"Embedding batch {i // batch_size + 1}/{(total + batch_size - 1) // batch_size}")
            batches.append(self._ollama_embed(batch))

        return np.vstack(batches)

    def embed_single(self, text: str, is_query: bool = False) -> np.ndarray:
        """Embed a single text."""
        if is_query:
            return self.embed_query(text)
        return self.embed_passages([text])[0]

    def compute_similarity(
        self,
        query_embedding: np.ndarray,
        passage_embeddings: np.ndarray
    ) -> np.ndarray:
        """Compute cosine similarities between query and passages."""
        if settings.embedding.normalize:
            return np.dot(passage_embeddings, query_embedding)
        query_norm = query_embedding / np.linalg.norm(query_embedding)
        passage_norms = passage_embeddings / np.linalg.norm(
            passage_embeddings, axis=1, keepdims=True
        )
        return np.dot(passage_norms, query_norm)
