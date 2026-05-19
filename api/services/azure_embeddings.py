"""Azure OpenAI embeddings via Azure AI Foundry.

Generates dense vector embeddings for document chunks and search queries.
Uses the Azure OpenAI SDK which is compatible with Azure AI Foundry deployments.
Supports batching to stay within token/request limits.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from openai import AsyncAzureOpenAI

logger = logging.getLogger(__name__)

_DEFAULT_BATCH_SIZE = 16
_DEFAULT_MODEL = "text-embedding-3-small"


class AzureEmbeddingsService:
    """Generates embeddings using an Azure AI Foundry / Azure OpenAI deployment."""

    def __init__(
        self,
        endpoint: str,
        api_key: str,
        deployment: str = _DEFAULT_MODEL,
        api_version: str = "2024-02-01",
        batch_size: int = _DEFAULT_BATCH_SIZE,
    ):
        self._client = AsyncAzureOpenAI(
            azure_endpoint=endpoint,
            api_key=api_key,
            api_version=api_version,
        )
        self._deployment = deployment
        self._batch_size = batch_size

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts, batching requests to avoid rate limits."""
        if not texts:
            return []

        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts), self._batch_size):
            batch = texts[i : i + self._batch_size]
            response = await self._client.embeddings.create(
                model=self._deployment,
                input=batch,
            )
            batch_embeddings = [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
            all_embeddings.extend(batch_embeddings)
            logger.debug("Embedded batch %d-%d", i, i + len(batch))

        return all_embeddings

    async def embed_query(self, query: str) -> list[float]:
        """Embed a single query string."""
        results = await self.embed_texts([query])
        return results[0]

    async def embed_chunks(self, chunks: list[dict]) -> list[dict]:
        """Attach embeddings to chunk dicts (in-place, returns same list).

        Each chunk must have a 'content' field. Embedding is stored in 'embedding'.
        """
        texts = [c["content"] for c in chunks]
        embeddings = await self.embed_texts(texts)
        for chunk, embedding in zip(chunks, embeddings):
            chunk["embedding"] = embedding
        return chunks

    @property
    def vector_dim(self) -> int:
        """Return the expected embedding dimension for the configured model."""
        dim_map = {
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072,
            "text-embedding-ada-002": 1536,
        }
        return dim_map.get(self._deployment, 1536)

    async def close(self) -> None:
        await self._client.close()
