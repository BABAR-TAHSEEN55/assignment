from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from config import settings


class ChunkerService:
    """Service for handling document chunking and content type detection."""

    def __init__(self):
        """Initialize the chunker service."""
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        )

    def detect_content_type(self, text: str) -> str:
        """
        Detect the type of content (math, table, or text).

        Args:
            text: The text content to analyze

        Returns:
            Content type: "math", "table", or "text"
        """
        if self._detect_math(text):
            return "math"
        elif self._detect_table(text):
            return "table"
        else:
            return "text"

    def _detect_math(self, text: str) -> bool:
        """
        Detect if text contains mathematical content.

        Args:
            text: The text to analyze

        Returns:
            True if math content is detected
        """
        math_symbols = [
            "∫",
            "Σ",
            "√",
            "^",
            "_",
            "Δ",
            "π",
            "∞",
            "=",
            "+",
            "-",
            "/",
            "*",
            "∂",
            "∇",
            "∀",
            "∃",
            "⊕",
            "⊗",
            "∪",
            "∩",
            "⊆",
            "⊇",
            "∈",
            "∉",
            "sin",
            "cos",
            "tan",
            "log",
            "ln",
            "exp",
            "lim",
            "∑",
            "∏",
        ]
        text_lower = text.lower()
        return any(sym in text or sym in text_lower for sym in math_symbols)

    def _detect_table(self, text: str) -> bool:
        """
        Detect if text contains table content.

        Args:
            text: The text to analyze

        Returns:
            True if table content is detected
        """
        lines = text.split("\n")
        table_indicators = 0

        for line in lines:
            # Check for pipe characters (markdown tables)
            if "|" in line:
                table_indicators += 1
            # Check for multiple consecutive spaces (aligned columns)
            elif "  " in line and len(line.strip()) > 10:
                table_indicators += 1
            # Check for tab characters
            elif "\t" in line:
                table_indicators += 1

        # If more than 20% of lines have table indicators, it's likely a table
        return table_indicators > len(lines) * 0.2

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Chunk documents and add content type metadata.

        Args:
            documents: List of documents to chunk

        Returns:
            List of chunked documents with enhanced metadata
        """
        chunked_documents = []

        for doc in documents:
            splits = self.text_splitter.split_text(doc.page_content)

            for split in splits:
                content_type = self.detect_content_type(split)

                # Create new document with enhanced metadata
                metadata = doc.metadata.copy()
                metadata["type"] = content_type
                metadata["chunk_length"] = len(split)

                chunked_documents.append(
                    Document(page_content=split, metadata=metadata)
                )

        return chunked_documents
