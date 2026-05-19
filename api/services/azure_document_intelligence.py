"""Azure Document Intelligence (formerly Form Recognizer) — PDF/document extraction.

Produces per-page markdown with accurate table, figure, and layout preservation.
Drops in as an alternative to the opendataloader-pdf backend.
"""

from __future__ import annotations

import asyncio
import logging
import tempfile
from pathlib import Path
from typing import Any

from azure.ai.documentintelligence.aio import DocumentIntelligenceClient
from azure.ai.documentintelligence.models import (
    AnalyzeDocumentRequest,
    DocumentAnalysisFeature,
)
from azure.core.credentials import AzureKeyCredential

logger = logging.getLogger(__name__)

_MODEL_ID = "prebuilt-layout"


def _table_to_markdown(table: Any) -> str:
    """Convert an Azure DI table object to a markdown table string."""
    if not table.cells:
        return ""

    row_count = table.row_count
    col_count = table.column_count
    grid: list[list[str]] = [[""] * col_count for _ in range(row_count)]

    for cell in table.cells:
        r, c = cell.row_index, cell.column_index
        grid[r][c] = (cell.content or "").replace("\n", " ").strip()

    lines = []
    header = "| " + " | ".join(grid[0]) + " |"
    separator = "| " + " | ".join(["---"] * col_count) + " |"
    lines.append(header)
    lines.append(separator)
    for row in grid[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _page_to_markdown(page: Any, tables_on_page: list[Any], figures_on_page: list[Any]) -> str:
    """Reconstruct a single page's content as markdown, inserting tables inline."""
    if not page.lines:
        return ""

    occupied_spans: set[tuple[int, int]] = set()
    for table in tables_on_page:
        if table.spans:
            for span in table.spans:
                for i in range(span.offset, span.offset + span.length):
                    occupied_spans.add((page.page_number, i))

    parts: list[str] = []
    line_index = 0

    for table in sorted(tables_on_page, key=lambda t: t.spans[0].offset if t.spans else 0):
        table_offset = table.spans[0].offset if table.spans else 0
        while line_index < len(page.lines):
            line = page.lines[line_index]
            span_start = line.spans[0].offset if line.spans else 0
            if span_start >= table_offset:
                break
            if not any((page.page_number, i) in occupied_spans
                       for i in range(span_start, span_start + (line.spans[0].length if line.spans else 0))):
                parts.append(line.content)
            line_index += 1
        parts.append(_table_to_markdown(table))

    while line_index < len(page.lines):
        line = page.lines[line_index]
        span_start = line.spans[0].offset if line.spans else 0
        if not any((page.page_number, i) in occupied_spans
                   for i in range(span_start, span_start + (line.spans[0].length if line.spans else 0))):
            parts.append(line.content)
        line_index += 1

    return "\n".join(p for p in parts if p)


class AzureDocumentIntelligenceService:
    """Extracts structured markdown from documents using Azure Document Intelligence."""

    def __init__(self, endpoint: str, api_key: str, model_id: str = _MODEL_ID):
        self._client = DocumentIntelligenceClient(
            endpoint=endpoint,
            credential=AzureKeyCredential(api_key),
        )
        self._model_id = model_id

    async def extract_pdf(
        self, pdf_path: str
    ) -> list[tuple[int, str, list[dict]]]:
        """Extract per-page markdown from a PDF file.

        Returns list of (page_num, markdown, images) matching the interface
        used by api/services/pdf_extract.py so it's a drop-in replacement.
        Images are not downloaded from Azure — list will be empty per page
        since DI returns figure bounding boxes, not bytes.
        """
        pdf_bytes = Path(pdf_path).read_bytes()

        async with self._client as client:
            poller = await client.begin_analyze_document(
                model_id=self._model_id,
                analyze_request=AnalyzeDocumentRequest(bytes_source=pdf_bytes),
                output_content_format="markdown",
                features=[DocumentAnalysisFeature.TABLES],
            )
            result = await poller.result()

        if not result.pages:
            return []

        tables_by_page: dict[int, list[Any]] = {}
        if result.tables:
            for table in result.tables:
                if table.bounding_regions:
                    pn = table.bounding_regions[0].page_number
                    tables_by_page.setdefault(pn, []).append(table)

        pages: list[tuple[int, str, list[dict]]] = []
        for page in result.pages:
            pn = page.page_number
            page_tables = tables_by_page.get(pn, [])
            markdown = _page_to_markdown(page, page_tables, [])
            pages.append((pn, markdown, []))

        return pages

    async def extract_bytes(
        self, content: bytes, content_type: str = "application/pdf"
    ) -> list[tuple[int, str, list[dict]]]:
        """Extract from raw bytes (PDF or Office document)."""
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(content)
            tmp_path = tmp.name
        try:
            return await self.extract_pdf(tmp_path)
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    async def close(self) -> None:
        await self._client.close()
