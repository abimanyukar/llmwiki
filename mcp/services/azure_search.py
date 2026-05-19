"""Azure AI Search + embeddings client for the MCP server.

Mirrors the interface of VaultFS.search_chunks so the search tool can
transparently fall back to SQLite FTS5 when Azure is not configured.
"""

from __future__ import annotations

import logging
from typing import Any

from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import ResourceNotFoundError
from azure.search.documents.aio import SearchClient
from azure.search.documents.models import VectorizedQuery
from openai import AsyncAzureOpenAI

logger = logging.getLogger(__name__)

_INDEX_PREFIX = "llmwiki"


def _index_name(kb_id: str) -> str:
    safe = kb_id.replace("-", "")[:20]
    return f"{_INDEX_PREFIX}-{safe}"


class MCPAzureSearchService:
    """Hybrid search for the MCP server using Azure AI Search + Azure OpenAI embeddings."""

    def __init__(
        self,
        search_endpoint: str,
        search_api_key: str,
        openai_endpoint: str,
        openai_api_key: str,
        embedding_deployment: str = "text-embedding-3-small",
        openai_api_version: str = "2024-02-01",
    ):
        self._search_endpoint = search_endpoint
        self._search_credential = AzureKeyCredential(search_api_key)
        self._openai = AsyncAzureOpenAI(
            azure_endpoint=openai_endpoint,
            api_key=openai_api_key,
            api_version=openai_api_version,
        )
        self._embedding_deployment = embedding_deployment

    async def _embed(self, text: str) -> list[float]:
        response = await self._openai.embeddings.create(
            model=self._embedding_deployment,
            input=[text],
        )
        return response.data[0].embedding

    def _client(self, kb_id: str) -> SearchClient:
        return SearchClient(
            endpoint=self._search_endpoint,
            index_name=_index_name(kb_id),
            credential=self._search_credential,
        )

    async def search_chunks(
        self,
        kb_id: str,
        query: str,
        limit: int,
        path_filter: str | None = None,
        tags: list[str] | None = None,
    ) -> list[dict]:
        """Hybrid vector + BM25 search returning chunk dicts compatible with VaultFS."""
        try:
            query_vector = await self._embed(query)
        except Exception as e:
            logger.warning("Embedding failed (%s), falling back to keyword-only search", e)
            query_vector = None

        filters: list[str] = []
        if path_filter == "wiki":
            filters.append("source_kind eq 'wiki'")
        elif path_filter == "sources":
            filters.append("source_kind eq 'source'")
        if tags:
            tag_filters = " or ".join(f"tags/any(t: t eq '{t}')" for t in tags)
            filters.append(f"({tag_filters})")

        odata_filter = " and ".join(filters) if filters else None

        try:
            async with self._client(kb_id) as client:
                kwargs: dict[str, Any] = {
                    "search_text": query,
                    "filter": odata_filter,
                    "select": [
                        "document_id", "filename", "path", "title",
                        "content", "page", "header_breadcrumb", "tags",
                        "source_kind",
                    ],
                    "top": limit,
                }

                if query_vector:
                    kwargs["vector_queries"] = [
                        VectorizedQuery(
                            vector=query_vector,
                            k_nearest_neighbors=limit * 2,
                            fields="content_vector",
                        )
                    ]
                    kwargs["query_type"] = "semantic"
                    kwargs["semantic_configuration_name"] = "default"

                results = []
                async for result in await client.search(**kwargs):
                    results.append({
                        "document_id": result["document_id"],
                        "filename": result["filename"],
                        "path": result["path"],
                        "title": result.get("title", ""),
                        "content": result["content"],
                        "page": result.get("page"),
                        "header_breadcrumb": result.get("header_breadcrumb", ""),
                        "tags": result.get("tags", []),
                        "score": result.get("@search.score", 0),
                    })
                return results

        except ResourceNotFoundError:
            logger.warning("Azure AI Search index not found for kb %s", kb_id[:8])
            return []

    async def close(self) -> None:
        await self._openai.close()
