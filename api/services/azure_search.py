"""Azure AI Search service — hybrid vector + BM25 search replacing SQLite FTS5.

Creates one search index per knowledge base. Each document chunk becomes a
search document with a dense vector embedding (from Azure OpenAI) plus the
raw text for BM25 keyword ranking. Queries use RRF hybrid mode by default.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import ResourceNotFoundError
from azure.search.documents.aio import SearchClient
from azure.search.documents.indexes.aio import SearchIndexClient
from azure.search.documents.indexes.models import (
    HnswAlgorithmConfiguration,
    SearchableField,
    SearchField,
    SearchFieldDataType,
    SearchIndex,
    SemanticConfiguration,
    SemanticField,
    SemanticPrioritizedFields,
    SemanticSearch,
    SimpleField,
    VectorSearch,
    VectorSearchProfile,
)
from azure.search.documents.models import VectorizedQuery

logger = logging.getLogger(__name__)

_VECTOR_DIM = 1536  # text-embedding-3-small / ada-002 default; override via config
_INDEX_PREFIX = "llmwiki"


def _index_name(kb_id: str) -> str:
    safe = kb_id.replace("-", "")[:20]
    return f"{_INDEX_PREFIX}-{safe}"


def _chunk_doc_id(document_id: str, chunk_index: int) -> str:
    return f"{document_id}_{chunk_index}"


def _build_index_schema(index_name: str, vector_dim: int) -> SearchIndex:
    fields = [
        SimpleField(name="id", type=SearchFieldDataType.String, key=True, filterable=True),
        SimpleField(name="document_id", type=SearchFieldDataType.String, filterable=True),
        SimpleField(name="kb_id", type=SearchFieldDataType.String, filterable=True),
        SimpleField(name="user_id", type=SearchFieldDataType.String, filterable=True),
        SimpleField(name="chunk_index", type=SearchFieldDataType.Int32, filterable=True, sortable=True),
        SimpleField(name="page", type=SearchFieldDataType.Int32, filterable=True, sortable=True),
        SimpleField(name="start_char", type=SearchFieldDataType.Int64, filterable=True),
        SimpleField(name="source_kind", type=SearchFieldDataType.String, filterable=True),
        SearchableField(name="filename", type=SearchFieldDataType.String, filterable=True),
        SearchableField(name="path", type=SearchFieldDataType.String, filterable=True),
        SearchableField(name="title", type=SearchFieldDataType.String),
        SearchableField(name="header_breadcrumb", type=SearchFieldDataType.String),
        SearchableField(name="content", type=SearchFieldDataType.String, analyzer_name="en.microsoft"),
        SearchableField(name="tags", type=SearchFieldDataType.Collection(SearchFieldDataType.String), filterable=True),
        SearchField(
            name="content_vector",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            vector_search_dimensions=vector_dim,
            vector_search_profile_name="hnsw-profile",
        ),
    ]

    vector_search = VectorSearch(
        profiles=[VectorSearchProfile(name="hnsw-profile", algorithm_configuration_name="hnsw-config")],
        algorithms=[HnswAlgorithmConfiguration(name="hnsw-config")],
    )

    semantic_config = SemanticConfiguration(
        name="default",
        prioritized_fields=SemanticPrioritizedFields(
            title_field=SemanticField(field_name="title"),
            content_fields=[SemanticField(field_name="content")],
            keywords_fields=[SemanticField(field_name="header_breadcrumb")],
        ),
    )

    return SearchIndex(
        name=index_name,
        fields=fields,
        vector_search=vector_search,
        semantic_search=SemanticSearch(configurations=[semantic_config]),
    )


class AzureSearchService:
    """Manages Azure AI Search indexes and performs hybrid search."""

    def __init__(self, endpoint: str, api_key: str, vector_dim: int = _VECTOR_DIM):
        self._endpoint = endpoint
        self._credential = AzureKeyCredential(api_key)
        self._vector_dim = vector_dim
        self._index_client = SearchIndexClient(endpoint=endpoint, credential=self._credential)

    def _search_client(self, index_name: str) -> SearchClient:
        return SearchClient(
            endpoint=self._endpoint,
            index_name=index_name,
            credential=self._credential,
        )

    async def ensure_index(self, kb_id: str) -> str:
        """Create the search index for a knowledge base if it doesn't exist."""
        index_name = _index_name(kb_id)
        try:
            await self._index_client.get_index(index_name)
            logger.debug("Index %s already exists", index_name)
        except ResourceNotFoundError:
            schema = _build_index_schema(index_name, self._vector_dim)
            await self._index_client.create_index(schema)
            logger.info("Created Azure AI Search index: %s", index_name)
        return index_name

    async def delete_index(self, kb_id: str) -> None:
        index_name = _index_name(kb_id)
        try:
            await self._index_client.delete_index(index_name)
            logger.info("Deleted Azure AI Search index: %s", index_name)
        except ResourceNotFoundError:
            pass

    async def index_chunks(
        self,
        kb_id: str,
        document_id: str,
        user_id: str,
        filename: str,
        path: str,
        title: str,
        source_kind: str,
        tags: list[str],
        chunks: list[dict],
    ) -> None:
        """Upload chunks for a document into the search index.

        Each chunk dict must have: content, chunk_index, page, start_char,
        header_breadcrumb, embedding (list[float]).
        """
        if not chunks:
            return

        index_name = await self.ensure_index(kb_id)
        docs = []
        for chunk in chunks:
            docs.append({
                "id": _chunk_doc_id(document_id, chunk["chunk_index"]),
                "document_id": document_id,
                "kb_id": kb_id,
                "user_id": user_id,
                "chunk_index": chunk["chunk_index"],
                "page": chunk.get("page"),
                "start_char": chunk.get("start_char", 0),
                "filename": filename,
                "path": path,
                "title": title,
                "source_kind": source_kind,
                "header_breadcrumb": chunk.get("header_breadcrumb", ""),
                "content": chunk["content"],
                "tags": tags or [],
                "content_vector": chunk["embedding"],
            })

        async with self._search_client(index_name) as client:
            result = await client.upload_documents(documents=docs)
            failed = [r for r in result if not r.succeeded]
            if failed:
                logger.warning("%d chunk(s) failed to index for doc %s", len(failed), document_id[:8])
            else:
                logger.info("Indexed %d chunks for doc %s", len(docs), document_id[:8])

    async def delete_document_chunks(self, kb_id: str, document_id: str) -> None:
        """Remove all indexed chunks for a document."""
        index_name = _index_name(kb_id)
        try:
            async with self._search_client(index_name) as client:
                docs_to_delete = []
                async for result in await client.search(
                    search_text="*",
                    filter=f"document_id eq '{document_id}'",
                    select=["id"],
                    top=1000,
                ):
                    docs_to_delete.append({"id": result["id"]})

                if docs_to_delete:
                    await client.delete_documents(documents=docs_to_delete)
                    logger.info("Deleted %d chunks for doc %s", len(docs_to_delete), document_id[:8])
        except ResourceNotFoundError:
            pass

    async def hybrid_search(
        self,
        kb_id: str,
        query: str,
        query_vector: list[float],
        limit: int = 10,
        path_filter: str | None = None,
        tags: list[str] | None = None,
    ) -> list[dict]:
        """Perform hybrid search (BM25 + vector) with optional semantic reranking.

        path_filter: 'wiki' to search only wiki pages, 'sources' for source docs, None for all.
        """
        index_name = _index_name(kb_id)

        filters: list[str] = []
        if path_filter == "wiki":
            filters.append("source_kind eq 'wiki'")
        elif path_filter == "sources":
            filters.append("source_kind eq 'source'")
        if tags:
            tag_filters = " or ".join(f"tags/any(t: t eq '{t}')" for t in tags)
            filters.append(f"({tag_filters})")

        odata_filter = " and ".join(filters) if filters else None

        vector_query = VectorizedQuery(
            vector=query_vector,
            k_nearest_neighbors=limit * 2,
            fields="content_vector",
        )

        results = []
        try:
            async with self._search_client(index_name) as client:
                response = await client.search(
                    search_text=query,
                    vector_queries=[vector_query],
                    filter=odata_filter,
                    select=[
                        "id", "document_id", "filename", "path", "title",
                        "content", "page", "header_breadcrumb", "tags",
                        "source_kind", "chunk_index",
                    ],
                    top=limit,
                    query_type="semantic",
                    semantic_configuration_name="default",
                )
                async for result in response:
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
                        "reranker_score": result.get("@search.reranker_score"),
                    })
        except ResourceNotFoundError:
            logger.warning("Index %s not found — has it been created?", index_name)

        return results

    async def keyword_search(
        self,
        kb_id: str,
        query: str,
        limit: int = 10,
        path_filter: str | None = None,
    ) -> list[dict]:
        """BM25-only search (no vector). Fallback when embeddings are unavailable."""
        index_name = _index_name(kb_id)

        filters: list[str] = []
        if path_filter == "wiki":
            filters.append("source_kind eq 'wiki'")
        elif path_filter == "sources":
            filters.append("source_kind eq 'source'")

        odata_filter = " and ".join(filters) if filters else None

        results = []
        try:
            async with self._search_client(index_name) as client:
                response = await client.search(
                    search_text=query,
                    filter=odata_filter,
                    select=[
                        "document_id", "filename", "path", "title",
                        "content", "page", "header_breadcrumb", "tags",
                    ],
                    top=limit,
                )
                async for result in response:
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
        except ResourceNotFoundError:
            logger.warning("Index %s not found", index_name)

        return results

    async def close(self) -> None:
        await self._index_client.close()
