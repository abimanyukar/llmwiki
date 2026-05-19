"""Azure indexing pipeline — embed chunks and push to Azure AI Search.

Called after document chunking to replace (or supplement) the SQLite FTS5
chunk store with Azure AI Search vector + hybrid index entries.
"""

from __future__ import annotations

import logging

from services.chunker import Chunk
from services.azure_search import AzureSearchService
from services.azure_embeddings import AzureEmbeddingsService

logger = logging.getLogger(__name__)


async def index_document_chunks(
    search_svc: AzureSearchService,
    embeddings_svc: AzureEmbeddingsService,
    kb_id: str,
    document_id: str,
    user_id: str,
    filename: str,
    path: str,
    title: str,
    source_kind: str,
    tags: list[str],
    chunks: list[Chunk],
) -> None:
    """Embed and index a document's chunks into Azure AI Search.

    Deletes any previously indexed chunks for the document first, then
    generates embeddings for the new chunks in batch and uploads them.
    """
    await search_svc.delete_document_chunks(kb_id, document_id)

    if not chunks:
        return

    chunk_dicts = [
        {
            "chunk_index": c.index,
            "content": c.content,
            "page": c.page,
            "start_char": c.start_char,
            "header_breadcrumb": c.header_breadcrumb,
        }
        for c in chunks
    ]

    chunk_dicts = await embeddings_svc.embed_chunks(chunk_dicts)

    await search_svc.index_chunks(
        kb_id=kb_id,
        document_id=document_id,
        user_id=user_id,
        filename=filename,
        path=path,
        title=title,
        source_kind=source_kind,
        tags=tags,
        chunks=chunk_dicts,
    )

    logger.info(
        "Azure indexed %d chunks for doc %s in kb %s",
        len(chunks), document_id[:8], kb_id[:8],
    )


async def delete_document_from_index(
    search_svc: AzureSearchService,
    kb_id: str,
    document_id: str,
) -> None:
    """Remove a document's chunks from the Azure AI Search index."""
    await search_svc.delete_document_chunks(kb_id, document_id)
    logger.info("Removed doc %s from Azure index for kb %s", document_id[:8], kb_id[:8])
