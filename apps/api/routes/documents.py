import logging
import shutil
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from pydantic import BaseModel

from config import settings
from services.pdf_loader import PDFLoaderService
from services.vectorstore import VectorStoreService

logger = logging.getLogger(__name__)
router = APIRouter()


class DocumentUploadResponse(BaseModel):
    """Document upload response model."""

    message: str
    filename: str
    chunks_created: int
    document_id: str


class DocumentInfo(BaseModel):
    """Document information model."""

    filename: str
    size: int
    upload_date: str
    chunks_count: int


def get_vector_service(request: Request) -> VectorStoreService:
    """Dependency to get vector service from app state."""
    return request.app.state.vector_service


@router.post("/documents/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    vector_service: VectorStoreService = Depends(get_vector_service),
) -> DocumentUploadResponse:
    """
    Upload and process a PDF document.

    Args:
        file: The PDF file to upload
        vector_service: Vector store service dependency

    Returns:
        DocumentUploadResponse with upload information
    """
    # Validate file type
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    try:
        # Save uploaded file
        pdf_directory = settings.PDF_DIRECTORY
        pdf_directory.mkdir(exist_ok=True)

        file_path = pdf_directory / file.filename

        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Process the document
        pdf_loader_service = PDFLoaderService()
        documents = pdf_loader_service.load_and_chunk_pdf(file_path)

        # Add to vector store
        document_ids = vector_service.add_documents(documents)

        logger.info(f"Successfully processed and indexed {file.filename}")

        return DocumentUploadResponse(
            message="Document uploaded and processed successfully",
            filename=file.filename,
            chunks_created=len(documents),
            document_id=document_ids[0] if document_ids else "unknown",
        )

    except Exception as e:
        logger.error(f"Document upload error: {e}")
        # Clean up file if processing failed
        if file_path.exists():
            file_path.unlink()

        raise HTTPException(
            status_code=500, detail=f"Failed to process document: {str(e)}"
        )


@router.get("/documents/list")
async def list_documents() -> Dict[str, List[str]]:
    """
    List all available documents.

    Returns:
        Dictionary with list of document filenames
    """
    try:
        pdf_directory = settings.PDF_DIRECTORY

        if not pdf_directory.exists():
            return {"documents": []}

        pdf_files = [f.name for f in pdf_directory.glob("*.pdf")]

        return {"documents": pdf_files, "count": len(pdf_files)}

    except Exception as e:
        logger.error(f"List documents error: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to list documents: {str(e)}"
        )


@router.delete("/documents/{filename}")
async def delete_document(filename: str) -> Dict[str, str]:
    """
    Delete a document (currently only removes from filesystem).

    Args:
        filename: Name of the file to delete

    Returns:
        Success message
    """
    try:
        pdf_directory = settings.PDF_DIRECTORY
        file_path = pdf_directory / filename

        if not file_path.exists():
            raise HTTPException(status_code=404, detail="Document not found")

        file_path.unlink()

        logger.info(f"Deleted document: {filename}")

        return {
            "message": f"Document {filename} deleted successfully",
            "note": "Vector store entries are not automatically removed",
        }

    except Exception as e:
        logger.error(f"Delete document error: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to delete document: {str(e)}"
        )


@router.post("/documents/reindex")
async def reindex_all_documents(
    vector_service: VectorStoreService = Depends(get_vector_service),
) -> Dict[str, Any]:
    """
    Reindex all documents in the PDF directory.

    Args:
        vector_service: Vector store service dependency

    Returns:
        Reindexing results
    """
    try:
        pdf_directory = settings.PDF_DIRECTORY

        if not pdf_directory.exists():
            return {"message": "No PDF directory found", "documents_processed": 0}

        pdf_files = list(pdf_directory.glob("*.pdf"))

        if not pdf_files:
            return {"message": "No PDF files found", "documents_processed": 0}

        # Clear existing collection and recreate
        vector_service.delete_collection()
        vector_service._initialize_vector_store()  # Recreate collection

        # Process all PDF files
        pdf_loader_service = PDFLoaderService()
        total_chunks = 0

        for pdf_file in pdf_files:
            documents = pdf_loader_service.load_and_chunk_pdf(pdf_file)
            vector_service.add_documents(documents)
            total_chunks += len(documents)
            logger.info(f"Reindexed {pdf_file.name}: {len(documents)} chunks")

        return {
            "message": "All documents reindexed successfully",
            "documents_processed": len(pdf_files),
            "total_chunks": total_chunks,
            "files": [f.name for f in pdf_files],
        }

    except Exception as e:
        logger.error(f"Reindex documents error: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to reindex documents: {str(e)}"
        )
