# from pathlib import Path
# from dotenv import load_dotenv
# from langchain_community.document_loaders import PyPDFLoader
# from langchain_openai import OpenAIEmbeddings
# from langchain_qdrant import QdrantVectorStore
# from langchain_text_splitters import RecursiveCharacterTextSplitter
#
# from langchain_core.documents import Document
#
# load_dotenv()
#
# FILE_PATH = Path(__file__).parent / "pdfs" / "relations.pdf"
#
# loader = PyPDFLoader(str(FILE_PATH))
# docs = loader.load()
#
# text_splitter = RecursiveCharacterTextSplitter(
#     chunk_size=1000,
#     chunk_overlap=200,
# )
#
#
# def detect_math(text: str) -> bool:
#     math_symbols = ["∫", "Σ", "√", "^", "_", "Δ", "π", "∞", "=", "+", "-", "/", "*"]
#     return any(sym in text for sym in math_symbols)
#
#
# def detect_table(text: str) -> bool:
#     lines = text.split("\n")
#     for line in lines:
#         if "|" in line or "  " in line:
#             return True
#     return False
#
#
# documents = []
#
# for doc in docs:
#     splits = text_splitter.split_text(doc.page_content)
#     for split in splits:
#         chunk_type = (
#             "math" if detect_math(split) else "table" if detect_table(split) else "text"
#         )
#         documents.append(
#             Document(
#                 page_content=split,
#                 metadata={
#                     "page": doc.metadata.get("page"),
#                     "file_name": FILE_PATH.name,
#                     "source": "pdf",
#                     "type": chunk_type,
#                 },
#             )
#         )
#
# # print for debugg
# # for d in documents[:800]:
# #     print(d.metadata)
# #     print(d.page_content[:300])
#
# embeddings = OpenAIEmbeddings(
#     model="text-embedding-3-large",
# )
#
# vector_store = QdrantVectorStore.from_documents(
#     documents=documents,
#     url="http://localhost:6333",
#     collection_name="lizen",
#     embedding=embeddings,
# )
#
# print(" Indexing of Documents done...")


import logging
from pathlib import Path
from typing import List, Optional

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from config import settings
from services.chunker import ChunkerService

logger = logging.getLogger(__name__)


class PDFLoaderService:
    """Service for loading and processing PDF documents."""

    def __init__(self):
        """Initialize the PDF loader service."""
        self.chunker_service = ChunkerService()

    def load_pdf(self, file_path: Path) -> List[Document]:
        """
        Load a PDF file and return documents.

        Args:
            file_path: Path to the PDF file

        Returns:
            List of documents from the PDF
        """
        try:
            loader = PyPDFLoader(str(file_path))
            documents = loader.load()

            # Add file metadata
            for doc in documents:
                doc.metadata.update(
                    {
                        "file_name": file_path.name,
                        "file_path": str(file_path),
                        "source": "pdf",
                    }
                )

            logger.info(f"Loaded {len(documents)} pages from {file_path.name}")
            return documents

        except Exception as e:
            logger.error(f"Failed to load PDF {file_path}: {e}")
            raise

    def load_and_chunk_pdf(self, file_path: Path) -> List[Document]:
        """
        Load a PDF file, chunk it, and detect content types.

        Args:
            file_path: Path to the PDF file

        Returns:
            List of chunked documents with metadata
        """
        try:
            # Load the PDF
            documents = self.load_pdf(file_path)

            # Chunk the documents
            chunked_documents = self.chunker_service.chunk_documents(documents)

            logger.info(
                f"Processed {file_path.name}: "
                f"{len(documents)} pages → {len(chunked_documents)} chunks"
            )

            return chunked_documents

        except Exception as e:
            logger.error(f"Failed to process PDF {file_path}: {e}")
            raise

    def load_all_pdfs_from_directory(
        self, directory: Optional[Path] = None
    ) -> List[Document]:
        """
        Load and process all PDF files from a directory.

        Args:
            directory: Directory path (defaults to configured PDF directory)

        Returns:
            List of all chunked documents
        """
        directory = directory or settings.PDF_DIRECTORY

        if not directory.exists():
            logger.warning(f"PDF directory does not exist: {directory}")
            return []

        all_documents = []
        pdf_files = list(directory.glob("*.pdf"))

        if not pdf_files:
            logger.warning(f"No PDF files found in {directory}")
            return []

        for pdf_file in pdf_files:
            try:
                documents = self.load_and_chunk_pdf(pdf_file)
                all_documents.extend(documents)
                logger.info(f"Processed {pdf_file.name}: {len(documents)} chunks")
            except Exception as e:
                logger.error(f"Failed to process {pdf_file.name}: {e}")
                continue

        logger.info(f"Total documents processed: {len(all_documents)}")
        return all_documents
