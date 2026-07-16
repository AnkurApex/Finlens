"""
FinLens — ml-service/ingestion/pdf_parser.py

Layout-aware PDF parser using PyMuPDF (fitz).

Design contract (Rules §2 + Phase 1 spec):
  - Tables are extracted as structured JSON { "headers": [...], "rows": [[...]] }
    and stored in `table_json`. They are NEVER flattened into `raw_text`.
  - `raw_text` for a table chunk contains only surrounding caption / label text
    (e.g. "Table 2 — Long-Term Debt"). The actual cell values live in table_json.
  - Prose chunks have `is_table=False` and `table_json=None`.
  - Ingestion failures are logged with filing_id; they never cause silent data loss.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger(__name__)


# ── Data model ───────────────────────────────────────────────────────────────

class TableJSON(BaseModel):
    """Row/column structure preserved for every extracted table.

    This is the authoritative representation for numeric QA (Table Agent).
    The cell values here must never be treated as prose; the Table Agent
    reads table_json directly — not raw_text.
    """

    headers: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)


class ParsedChunk(BaseModel):
    """A single chunk produced by the PDF parser.

    Maps 1-to-1 with a row in the `chunks` table.

    Invariants enforced by model_validator:
      - If is_table is True, table_json MUST be populated.
      - If is_table is False, table_json MUST be None.
    """

    filing_id: str = Field(
        description="Stable identifier for the source filing, e.g. 'AAPL_10K_2023'."
    )
    company: str = Field(description="Company name as it appears in the filing.")
    section_type: str | None = Field(
        default=None,
        description=(
            "Zero-shot section tag (risk_factors, financial_statements, etc.). "
            "Set to None at Phase 1; populated by classifier.py in Phase 3."
        ),
    )
    page_no: int = Field(description="1-indexed page number in the source PDF.")

    # Text contract:
    #   is_table=False → raw_text is the prose chunk body.
    #   is_table=True  → raw_text is caption/surrounding text ONLY;
    #                     cell values are exclusively in table_json.
    raw_text: str = Field(description="Prose body or table caption text.")
    is_table: bool = Field(default=False)
    table_json: TableJSON | None = Field(
        default=None,
        description=(
            "Structured table payload. Authoritative source for numeric QA. "
            "Must be non-None when is_table=True."
        ),
    )

    @model_validator(mode="after")
    def _check_table_invariant(self) -> "ParsedChunk":
        if self.is_table and self.table_json is None:
            raise ValueError(
                f"is_table=True but table_json is None "
                f"(filing_id={self.filing_id!r}, page_no={self.page_no}). "
                "Every table chunk must carry its structured JSON payload."
            )
        if not self.is_table and self.table_json is not None:
            raise ValueError(
                f"is_table=False but table_json is set "
                f"(filing_id={self.filing_id!r}, page_no={self.page_no}). "
                "Only table chunks may have a table_json payload."
            )
        return self


# ── Parser interface ─────────────────────────────────────────────────────────

class PDFParser(ABC):
    """Abstract base for all PDF parsers.

    Concrete implementations must be deterministic across calls for the same
    (filing_id, path) pair so that re-ingestion is idempotent.
    """

    @abstractmethod
    def parse(self, path: Path, filing_id: str, company: str) -> list[ParsedChunk]:
        """Parse a PDF and return a list of typed chunks.

        Args:
            path: Absolute path to the PDF file.
            filing_id: Stable identifier for this filing (used for logging).
            company: Company name to embed in every chunk.

        Returns:
            Ordered list of ParsedChunk objects. Tables and prose are both
            included; the caller (ingest_filing.py) decides insertion order.

        Raises:
            RuntimeError: On unrecoverable parse failure (caller must log
                          filing_id and continue to next filing — Rules §4).
        """
        ...


# ── PyMuPDF implementation ───────────────────────────────────────────────────


class MuPDFParser(PDFParser):
    """Layout-aware PDF parser using PyMuPDF (fitz).

    Strategy:
      1. Find all tables on each page using page.find_tables().
      2. For each table, extract the structured data as lists of cell strings,
         storing it in a TableJSON instance.
      3. For each block on the page, check if it overlaps with any table's bbox.
         - If it overlaps, discard it from the prose stream. If we haven't emitted
           the table chunk yet, emit it using the last-seen prose block text as the
           table's caption (raw_text).
         - If it does not overlap, treat it as prose and chunk/buffer it.
      4. Flush any remaining prose chunks and non-emitted tables (fallback).
    """

    # Soft character limit per prose chunk before forcing a split.
    # Smaller chunks → better retrieval precision; too small → loss of context.
    PROSE_CHUNK_CHARS: int = 1_200

    def parse(self, path: Path, filing_id: str, company: str) -> list[ParsedChunk]:
        """Parse PDF at ``path`` and return typed chunks."""
        chunks: list[ParsedChunk] = []

        try:
            doc = fitz.open(str(path))
        except Exception as exc:
            # Rules §4: log failure with filing_id; let caller decide to skip
            logger.error(
                "MuPDFParser: failed to open PDF/HTML",
                extra={"filing_id": filing_id, "path": str(path), "error": str(exc)},
            )
            raise RuntimeError(f"Cannot open PDF/HTML for filing_id={filing_id!r}: {exc}") from exc

        logger.info("MuPDFParser: parsing %s (%d pages)", filing_id, doc.page_count)

        for page_idx in range(doc.page_count):
            page_no = page_idx + 1
            try:
                page_chunks = self._parse_page(doc[page_idx], filing_id, company, page_no)
                chunks.extend(page_chunks)
            except Exception as exc:
                logger.warning(
                    "MuPDFParser: error on page %d, skipping",
                    page_no,
                    extra={"filing_id": filing_id, "page_no": page_no, "error": str(exc)},
                )
                # Continue to next page; don't abort the whole filing

        doc.close()
        logger.info(
            "MuPDFParser: %s → %d chunks (%d table, %d prose)",
            filing_id,
            len(chunks),
            sum(1 for c in chunks if c.is_table),
            sum(1 for c in chunks if not c.is_table),
        )
        return chunks

    # ── private helpers ──────────────────────────────────────

    def _parse_page(
        self,
        page: fitz.Page,
        filing_id: str,
        company: str,
        page_no: int,
    ) -> list[ParsedChunk]:
        """Extract all chunks from a single PDF page."""
        finder = page.find_tables()
        tables = finder.tables

        # Store table info for intersection checks
        table_infos = []
        for t in tables:
            grid = t.extract()
            if not grid or len(grid) < 2:
                continue
            
            # Clean up grid and normalise columns (pad rows if shorter)
            width = max(len(r) for r in grid)
            cleaned_grid = []
            for row in grid:
                # Pad row cells to column width, replace None with "", replace newlines with space
                cleaned_row = []
                for idx in range(width):
                    cell_val = row[idx] if idx < len(row) else ""
                    if cell_val is None:
                        cell_val = ""
                    cell_val_str = str(cell_val).replace("\n", " ").strip()
                    cleaned_row.append(cell_val_str)
                cleaned_grid.append(cleaned_row)

            headers = cleaned_grid[0]
            rows = cleaned_grid[1:]
            table_json = TableJSON(headers=headers, rows=rows)
            table_infos.append({
                "bbox": t.bbox,
                "table_json": table_json,
                "emitted": False
            })

        # "blocks" format: list of (x0, y0, x1, y1, text, block_no, block_type)
        # block_type 0 = text, 1 = image
        blocks: list[Any] = page.get_text("blocks")  # type: ignore[attr-defined]

        chunks: list[ParsedChunk] = []
        prose_buffer: list[str] = []
        last_prose_text: str = ""  # used as caption candidate for the next table

        def flush_prose() -> None:
            nonlocal prose_buffer
            if not prose_buffer:
                return
            text = " ".join(prose_buffer).strip()
            if text:
                chunks.append(
                    ParsedChunk(
                        filing_id=filing_id,
                        company=company,
                        page_no=page_no,
                        raw_text=text,
                        is_table=False,
                        table_json=None,
                    )
                )
            prose_buffer = []

        for block in blocks:
            if block[6] != 0:  # skip image blocks
                continue

            block_text: str = block[4].strip()
            if not block_text:
                continue

            rect_b = fitz.Rect(block[:4])
            # Check if block overlaps with any table
            overlapping_table = None
            for t_info in table_infos:
                rect_t = fitz.Rect(t_info["bbox"])
                intersection = rect_b & rect_t
                if intersection.is_valid and not intersection.is_empty:
                    overlap_area = intersection.get_area()
                    block_area = rect_b.get_area()
                    if block_area > 0 and (overlap_area / block_area) > 0.5:
                        overlapping_table = t_info
                        break

            if overlapping_table:
                # Flush existing prose before table
                flush_prose()
                if not overlapping_table["emitted"]:
                    # Caption is the last seen prose block
                    caption = last_prose_text.strip()
                    chunks.append(
                        ParsedChunk(
                            filing_id=filing_id,
                            company=company,
                            page_no=page_no,
                            raw_text=caption,
                            is_table=True,
                            table_json=overlapping_table["table_json"],
                        )
                    )
                    overlapping_table["emitted"] = True
            else:
                # Prose block
                buffered = " ".join(prose_buffer)
                if len(buffered) + len(block_text) > self.PROSE_CHUNK_CHARS and prose_buffer:
                    flush_prose()
                prose_buffer.append(block_text)
                last_prose_text = block_text

        flush_prose()

        # Emit any tables that were not intersected by any block (fallback)
        for t_info in table_infos:
            if not t_info["emitted"]:
                chunks.append(
                    ParsedChunk(
                        filing_id=filing_id,
                        company=company,
                        page_no=page_no,
                        raw_text=last_prose_text.strip(),
                        is_table=True,
                        table_json=t_info["table_json"],
                    )
                )
                t_info["emitted"] = True

        return chunks

