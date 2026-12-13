"""Document ingestion and extraction pipeline for GENBA.

Supports: PDF, CSV, XLSX with full metadata preservation.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import pandas as pd
from pypdf import PdfReader

from genba.config import get_settings

logger = logging.getLogger(__name__)

_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef]")


def _chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """Split text into overlapping chunks, handling both whitespace and CJK text."""
    cleaned = text.strip()
    if not cleaned:
        return []

    max_units = max(chunk_size, 1)
    overlap = min(max(chunk_overlap, 0), max_units - 1) if max_units > 1 else 0

    # Use character-based windowing when CJK characters are present or text lacks spaces
    has_cjk = bool(_CJK_RE.search(cleaned))
    words = cleaned.split()
    has_long_unspaced = any(len(w) > max_units for w in words)

    if has_cjk or has_long_unspaced or len(words) <= 1:
        max_chars = max(max_units, 64)
        overlap_chars = min(overlap, max_chars // 2)
        if len(cleaned) <= max_chars:
            return [cleaned]
        chunks: List[str] = []
        step = max(1, max_chars - overlap_chars)
        start = 0
        while start < len(cleaned):
            end = min(start + max_chars, len(cleaned))
            if end < len(cleaned):
                # Prefer breaking at sentence/line boundary near end of window
                for sep in ("\n", "。", ".", "、", " "):
                    pos = cleaned.rfind(sep, start + max_chars // 2, end)
                    if pos != -1:
                        end = pos + 1
                        break
            piece = cleaned[start:end].strip()
            if piece:
                chunks.append(piece)
            if end >= len(cleaned):
                break
            start = max(start + 1, end - overlap_chars)
        return chunks

    if len(words) <= max_units:
        return [cleaned]

    step = max(1, max_units - overlap)
    chunks = []
    for i in range(0, len(words), step):
        sub_words = words[i : i + max_units]
        if not sub_words:
            break
        chunks.append(" ".join(sub_words))
        if i + max_units >= len(words):
            break
    return chunks


@dataclass
class DocumentChunk:
    """A chunk of document content with metadata."""

    chunk_id: str
    content: str
    chunk_index: int
    token_count: int
    metadata: dict = field(default_factory=dict)
    page_number: int = 0
    table_id: Optional[str] = None


@dataclass
class ExtractedDocument:
    """Extracted document with full metadata."""

    document_id: str
    filename: str
    mime_type: str
    sha256: str
    content: str
    chunks: List[DocumentChunk] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    extracted_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    page_count: int = 0
    structure: dict = field(default_factory=dict)


class DocumentExtractor:
    """Base class for document extractors."""

    def extract(self, file_path: Path) -> ExtractedDocument:
        raise NotImplementedError("Subclasses must implement extract method")


class PDFExtractor(DocumentExtractor):
    """Extract text and structure from PDF files using pypdf."""

    def extract(self, file_path: Path) -> ExtractedDocument:
        """Extract content from PDF document."""
        sha256_hash = self._calculate_sha256(file_path)
        settings = get_settings()

        reader = PdfReader(str(file_path))
        page_count = len(reader.pages)

        full_text_parts = []
        chunks = []
        structure = {"headings": [], "pages": [], "tables": []}
        chunk_index = 0

        for page_num, page in enumerate(reader.pages):
            page_content = (page.extract_text() or "").strip()
            structure["pages"].append(
                {
                    "page": page_num + 1,
                    "char_count": len(page_content),
                }
            )

            if page_content:
                full_text_parts.append(page_content)
                sub_chunks = _chunk_text(
                    page_content,
                    chunk_size=settings.chunk_size,
                    chunk_overlap=settings.chunk_overlap,
                )
                for sub_idx, chunk_content in enumerate(sub_chunks):
                    chunk = DocumentChunk(
                        chunk_id=f"pdf_{sha256_hash[:12]}_p{page_num + 1}_c{sub_idx}",
                        content=chunk_content,
                        chunk_index=chunk_index,
                        token_count=max(1, len(chunk_content) // 4),
                        metadata={
                            "page": page_num + 1,
                            "source_type": "pdf",
                            "file_hash": sha256_hash,
                        },
                        page_number=page_num + 1,
                    )
                    chunks.append(chunk)
                    chunk_index += 1

        full_text = "\n\n".join(full_text_parts)

        return ExtractedDocument(
            document_id=f"pdf_{sha256_hash[:16]}",
            filename=file_path.name,
            mime_type="application/pdf",
            sha256=sha256_hash,
            content=full_text,
            chunks=chunks,
            metadata={
                "extractor": "pypdf",
                "page_count": page_count,
            },
            page_count=page_count,
            structure=structure,
        )

    @staticmethod
    def _calculate_sha256(file_path: Path) -> str:
        """Calculate SHA-256 hash of file."""
        h = hashlib.sha256()
        with file_path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()


class CSVExtractor(DocumentExtractor):
    """Extract text and structure from CSV files."""

    def extract(self, file_path: Path) -> ExtractedDocument:
        """Extract content from CSV document."""
        settings = get_settings()
        sha256_hash = self._calculate_sha256(file_path)

        try:
            df = pd.read_csv(file_path, dtype=str, encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_csv(file_path, dtype=str, encoding="cp932")

        structure = {"rows": len(df), "columns": list(df.columns), "sheets": []}
        chunks = []
        chunk_index = 0

        # Extract each row as a chunk, respecting chunk size
        step = max(1, settings.chunk_size - settings.chunk_overlap)
        row_texts = []
        for _, row in df.iterrows():
            row_str = " | ".join(
                f"{col}={val}" if pd.notna(val) and str(val).strip() else str(col)
                for col, val in row.items()
            )
            row_texts.append(row_str)

            # Batch rows into chunks
            if len(row_texts) >= settings.chunk_size:
                chunk_content = "\n".join(row_texts[: settings.chunk_size])
                row_texts = row_texts[step:]
                row_start = chunk_index * step

                chunk = DocumentChunk(
                    chunk_id=f"csv_{sha256_hash[:12]}_{chunk_index}",
                    content=chunk_content,
                    chunk_index=chunk_index,
                    token_count=max(1, len(chunk_content) // 4),
                    metadata={
                        "source_type": "csv",
                        "file_hash": sha256_hash,
                        "row_start": row_start,
                        "row_end": min(row_start + settings.chunk_size, len(df)),
                        "column_names": list(df.columns),
                    },
                )
                chunks.append(chunk)
                chunk_index += 1

        # Handle remaining rows
        if row_texts:
            chunk_content = "\n".join(row_texts)
            row_start = chunk_index * step
            chunk = DocumentChunk(
                chunk_id=f"csv_{sha256_hash[:12]}_{chunk_index}",
                content=chunk_content,
                chunk_index=chunk_index,
                token_count=max(1, len(chunk_content) // 4),
                metadata={
                    "source_type": "csv",
                    "file_hash": sha256_hash,
                    "row_start": row_start,
                    "row_end": len(df),
                    "column_names": list(df.columns),
                },
            )
            chunks.append(chunk)

        # Extract column metadata
        column_info = []
        for col in df.columns:
            non_null = df[col].dropna()
            if len(non_null) > 0:
                column_info.append(
                    {
                        "column_name": col,
                        "non_null_count": len(non_null),
                        "sample_values": non_null.head(3).tolist(),
                        "dtype": str(df[col].dtype),
                    }
                )

        structure["columns"] = column_info

        full_text = df.to_csv(index=False) if len(df) > 0 else ""

        return ExtractedDocument(
            document_id=f"csv_{file_path.stem}",
            filename=file_path.name,
            mime_type="text/csv",
            sha256=sha256_hash,
            content=full_text,
            chunks=chunks,
            metadata={
                "extractor": "pandas-csv",
                "row_count": len(df),
                "column_count": len(df.columns),
            },
            page_count=0,
            structure=structure,
        )

    @staticmethod
    def _calculate_sha256(file_path: Path) -> str:
        """Calculate SHA-256 hash of file."""
        h = hashlib.sha256()
        with file_path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()


class XLSXExtractor(DocumentExtractor):
    """Extract text and structure from XLSX files."""

    def extract(self, file_path: Path) -> ExtractedDocument:
        """Extract content from XLSX document."""
        settings = get_settings()
        sha256_hash = self._calculate_sha256(file_path)

        try:
            xls = pd.ExcelFile(file_path, engine="openpyxl")
        except Exception:
            xls = pd.ExcelFile(file_path)

        structure = {"sheets": [], "tables": []}
        all_chunks = []
        chunk_index = 0

        chunk_size = settings.chunk_size
        chunk_overlap = settings.chunk_overlap

        for sheet_name in xls.sheet_names:
            df = pd.read_excel(
                file_path, sheet_name=sheet_name, engine="openpyxl", dtype=str
            )

            structure["sheets"].append(
                {
                    "sheet_name": sheet_name,
                    "rows": len(df),
                    "columns": list(df.columns),
                }
            )

            # Extract table structure info
            structure["tables"].append(
                {
                    "sheet_name": sheet_name,
                    "table_id": f"sheet_{sheet_name}",
                    "rows": len(df),
                    "columns": len(df.columns),
                }
            )

            # Create chunks from this sheet
            step = max(1, chunk_size - chunk_overlap)
            sheet_chunk_index = 0
            row_texts = []
            for _, row in df.iterrows():
                row_str = " | ".join(
                    f"{col}={val}" if pd.notna(val) and str(val).strip() else str(col)
                    for col, val in row.items()
                )
                row_texts.append(row_str)

                # Batch rows into chunks
                if len(row_texts) >= chunk_size:
                    chunk_content = "\n".join(row_texts[:chunk_size])
                    row_texts = row_texts[step:]
                    row_start = sheet_chunk_index * step

                    chunk = DocumentChunk(
                        chunk_id=f"xlsx_{sha256_hash[:12]}_{sheet_name}_{sheet_chunk_index}",
                        content=chunk_content,
                        chunk_index=chunk_index,
                        token_count=max(1, len(chunk_content) // 4),
                        metadata={
                            "source_type": "xlsx",
                            "file_hash": sha256_hash,
                            "sheet_name": sheet_name,
                            "row_start": row_start,
                            "row_end": min(row_start + chunk_size, len(df)),
                            "column_names": list(df.columns),
                        },
                    )
                    all_chunks.append(chunk)
                    chunk_index += 1
                    sheet_chunk_index += 1

            # Handle remaining rows
            if row_texts:
                chunk_content = "\n".join(row_texts)
                row_start = sheet_chunk_index * step
                chunk = DocumentChunk(
                    chunk_id=f"xlsx_{sha256_hash[:12]}_{sheet_name}_{sheet_chunk_index}",
                    content=chunk_content,
                    chunk_index=chunk_index,
                    token_count=max(1, len(chunk_content) // 4),
                    metadata={
                        "source_type": "xlsx",
                        "file_hash": sha256_hash,
                        "sheet_name": sheet_name,
                        "row_start": row_start,
                        "row_end": len(df),
                        "column_names": list(df.columns),
                    },
                )
                all_chunks.append(chunk)
                chunk_index += 1

        full_text = ""
        try:
            full_text = pd.read_excel(file_path).to_csv(index=False)
        except Exception:
            pass

        return ExtractedDocument(
            document_id=f"xlsx_{file_path.stem}",
            filename=file_path.name,
            mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            sha256=sha256_hash,
            content=full_text,
            chunks=all_chunks,
            metadata={
                "extractor": "pandas-xlsx",
                "sheet_count": len(xls.sheet_names),
            },
            page_count=0,
            structure=structure,
        )

    @staticmethod
    def _calculate_sha256(file_path: Path) -> str:
        """Calculate SHA-256 hash of file."""
        h = hashlib.sha256()
        with file_path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()


class TextExtractor(DocumentExtractor):
    """Extract text from plain text files."""

    def extract(self, file_path: Path) -> ExtractedDocument:
        """Extract content from text file."""
        sha256_hash = self._calculate_sha256(file_path)

        with file_path.open("r", encoding="utf-8", errors="ignore") as f:
            content = f.read()

        # CJK-aware chunking
        settings = get_settings()
        sub_chunks = _chunk_text(
            content,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

        chunks = [
            DocumentChunk(
                chunk_id=f"text_{sha256_hash[:12]}_{chunk_index}",
                content=chunk_text,
                chunk_index=chunk_index,
                token_count=max(1, len(chunk_text) // 4),
                metadata={
                    "source_type": "text",
                    "file_hash": sha256_hash,
                },
            )
            for chunk_index, chunk_text in enumerate(sub_chunks)
        ]

        return ExtractedDocument(
            document_id=f"text_{sha256_hash[:16]}",
            filename=file_path.name,
            mime_type="text/plain",
            sha256=sha256_hash,
            content=content,
            chunks=chunks,
            metadata={
                "extractor": "text",
            },
            page_count=0,
            structure={},
        )

    @staticmethod
    def _calculate_sha256(file_path: Path) -> str:
        """Calculate SHA-256 hash of file."""
        h = hashlib.sha256()
        with file_path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()


class DocumentIngestionPipeline:
    """Orchestrate document ingestion."""

    def __init__(self):
        self.extractors = {
            "application/pdf": PDFExtractor(),
            "text/csv": CSVExtractor(),
            "application/vnd.ms-excel": CSVExtractor(),  # Excel binary format
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": XLSXExtractor(),
            "text/plain": TextExtractor(),
        }
        self.settings = get_settings()

    def get_extractor(self, mime_type: str) -> DocumentExtractor:
        """Get extractor for given MIME type."""
        extractor = self.extractors.get(mime_type)
        if extractor is not None:
            return extractor
        raise ValueError(f"Unsupported MIME type: {mime_type}")

    def extract(
        self, file_path: Path, mime_type: Optional[str] = None
    ) -> ExtractedDocument:
        """Extract document content."""
        if mime_type is None:
            import mimetypes

            mime_type, _ = mimetypes.guess_type(file_path.name)
            if mime_type is None:
                mime_type = "application/octet-stream"

        extractor = self.get_extractor(mime_type)

        logger.info(f"Extracting {file_path.name} with {extractor.__class__.__name__}")
        document = extractor.extract(file_path)

        # Validate size
        if document.metadata.get("size", 0) > self.settings.max_document_size:
            logger.warning(f"Document {file_path.name} exceeds max size")

        return document
