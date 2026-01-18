#!/usr/bin/env python3
"""
Script to initialize the vector database with existing PDF documents.
"""

import sys
from pathlib import Path

# Add parent directory to path to import our modules
sys.path.append(str(Path(__file__).parent.parent))

import logging

from services.pdf_loader import PDFLoaderService
from services.vectorstore import VectorStoreService

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    """Initialize documents in the vector database."""
    try:
        # Initialize services
        pdf_loader = PDFLoaderService()
        vector_service = VectorStoreService()

        # Load all PDFs from the pdfs directory
        logger.info("Loading PDF documents...")
        documents = pdf_loader.load_all_pdfs_from_directory()

        if not documents:
            logger.warning("No documents found to process")
            return

        # Add documents to vector store
        logger.info(f"Adding {len(documents)} document chunks to vector store...")
        document_ids = vector_service.add_documents(documents)

        logger.info(f"✅ Successfully initialized {len(document_ids)} documents")

        # Print collection info
        collection_info = vector_service.get_collection_info()
        logger.info(f"Collection info: {collection_info}")

    except Exception as e:
        logger.error(f"❌ Failed to initialize documents: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
