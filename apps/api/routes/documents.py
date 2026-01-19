# import logging
# import shutil
# from typing import Any, Dict, List

# from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
# from pydantic import BaseModel

# from config import settings
# from services.pdf_loader import PDFLoaderService
# from services.vectorstore import VectorStoreService

# logger = logging.getLogger(__name__)
# router = APIRouter()


# class DocumentUploadResponse(BaseModel):
#     """Document upload response model."""

#     message: str
#     filename: str
#     chunks_created: int
#     document_id: str


# class DocumentInfo(BaseModel):
#     """Document information model."""

#     filename: str
#     size: int
#     upload_date: str
#     chunks_count: int


# def get_vector_service(request: Request) -> VectorStoreService:
#     """Dependency to get vector service from app state."""
#     return request.app.state.vector_service


# @router.post("/documents/upload", response_model=DocumentUploadResponse)
# async def upload_document(
#     file: UploadFile = File(...),
#     vector_service: VectorStoreService = Depends(get_vector_service),
# ) -> DocumentUploadResponse:
#     """
#     Upload and process a PDF document.

#     Args:
#         file: The PDF file to upload
#         vector_service: Vector store service dependency

#     Returns:
#         DocumentUploadResponse with upload information
#     """
#     # Validate file type
#     if not file.filename.lower().endswith(".pdf"):
#         raise HTTPException(status_code=400, detail="Only PDF files are supported")

#     try:
#         # Save uploaded file
#         pdf_directory = settings.PDF_DIRECTORY
#         pdf_directory.mkdir(exist_ok=True)

#         file_path = pdf_directory / file.filename

#         with open(file_path, "wb") as buffer:
#             shutil.copyfileobj(file.file, buffer)

#         # Process the document
#         pdf_loader_service = PDFLoaderService()
#         documents = pdf_loader_service.load_and_chunk_pdf(file_path)

#         # Add to vector store
#         document_ids = vector_service.add_documents(documents)

#         logger.info(f"Successfully processed and indexed {file.filename}")

#         return DocumentUploadResponse(
#             message="Document uploaded and processed successfully",
#             filename=file.filename,
#             chunks_created=len(documents),
#             document_id=document_ids[0] if document_ids else "unknown",
#         )

#     except Exception as e:
#         logger.error(f"Document upload error: {e}")
#         # Clean up file if processing failed
#         if file_path.exists():
#             file_path.unlink()

#         raise HTTPException(
#             status_code=500, detail=f"Failed to process document: {str(e)}"
#         )


# @router.get("/documents/list")
# async def list_documents() -> Dict[str, List[str]]:
#     """
#     List all available documents.

#     Returns:
#         Dictionary with list of document filenames
#     """
#     try:
#         pdf_directory = settings.PDF_DIRECTORY

#         if not pdf_directory.exists():
#             return {"documents": []}

#         pdf_files = [f.name for f in pdf_directory.glob("*.pdf")]

#         return {"documents": pdf_files, "count": len(pdf_files)}

#     except Exception as e:
#         logger.error(f"List documents error: {e}")
#         raise HTTPException(
#             status_code=500, detail=f"Failed to list documents: {str(e)}"
#         )


# @router.delete("/documents/{filename}")
# async def delete_document(filename: str) -> Dict[str, str]:
#     """
#     Delete a document (currently only removes from filesystem).

#     Args:
#         filename: Name of the file to delete

#     Returns:
#         Success message
#     """
#     try:
#         pdf_directory = settings.PDF_DIRECTORY
#         file_path = pdf_directory / filename

#         if not file_path.exists():
#             raise HTTPException(status_code=404, detail="Document not found")

#         file_path.unlink()

#         logger.info(f"Deleted document: {filename}")

#         return {
#             "message": f"Document {filename} deleted successfully",
#             "note": "Vector store entries are not automatically removed",
#         }

#     except Exception as e:
#         logger.error(f"Delete document error: {e}")
#         raise HTTPException(
#             status_code=500, detail=f"Failed to delete document: {str(e)}"
#         )


# @router.post("/documents/reindex")
# async def reindex_all_documents(
#     vector_service: VectorStoreService = Depends(get_vector_service),
# ) -> Dict[str, Any]:
#     """
#     Reindex all documents in the PDF directory.

#     Args:
#         vector_service: Vector store service dependency

#     Returns:
#         Reindexing results
#     """
#     try:
#         pdf_directory = settings.PDF_DIRECTORY

#         if not pdf_directory.exists():
#             return {"message": "No PDF directory found", "documents_processed": 0}

#         pdf_files = list(pdf_directory.glob("*.pdf"))

#         if not pdf_files:
#             return {"message": "No PDF files found", "documents_processed": 0}

#         # Clear existing collection and recreate
#         vector_service.delete_collection()
#         vector_service._initialize_vector_store()  # Recreate collection

#         # Process all PDF files
#         pdf_loader_service = PDFLoaderService()
#         total_chunks = 0

#         for pdf_file in pdf_files:
#             documents = pdf_loader_service.load_and_chunk_pdf(pdf_file)
#             vector_service.add_documents(documents)
#             total_chunks += len(documents)
#             logger.info(f"Reindexed {pdf_file.name}: {len(documents)} chunks")

#         return {
#             "message": "All documents reindexed successfully",
#             "documents_processed": len(pdf_files),
#             "total_chunks": total_chunks,
#             "files": [f.name for f in pdf_files],
#         }

#     except Exception as e:
#         logger.error(f"Reindex documents error: {e}")
#         raise HTTPException(
#             status_code=500, detail=f"Failed to reindex documents: {str(e)}"
#         )


import logging
import shutil
from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel


from services.pdf_loader import PDFLoaderService
from services.s3 import S3Service
from services.vectorstore import VectorStoreService

logger = logging.getLogger(__name__)
router = APIRouter()


class DocumentProcessResponse(BaseModel):
    """Document processing response model."""

    message: str
    filename: str
    chunks_created: int
    document_id: str
    s3_key: str


class ProcessS3Request(BaseModel):
    """Request model for processing S3 documents."""

    s3_key: str
    filename: str


def get_vector_service(request: Request) -> VectorStoreService:
    """Dependency to get vector service from app state."""
    return request.app.state.vector_service


# @router.post("/documents/process-s3", response_model=DocumentProcessResponse)
# async def process_s3_document(
#     request: ProcessS3Request,
#     vector_service: VectorStoreService = Depends(get_vector_service),
# ) -> DocumentProcessResponse:
#     """
#     Process a document that was uploaded to S3 by the frontend.
#
#     Args:
#         request: S3 processing request with s3_key and filename
#         vector_service: Vector store service dependency
#
#     Returns:
#         DocumentProcessResponse with processing information
#     """
#     try:
#         s3_service = S3Service()
#
#         # Check if file exists in S3
#         if not s3_service.file_exists(request.s3_key):
#             raise HTTPException(
#                 status_code=404, detail=f"File not found in S3: {request.s3_key}"
#             )
#
#         # Download file from S3 to temporary location
#         temp_file_path = s3_service.download_file(request.s3_key)
#
#         try:
#             # Process the PDF
#             pdf_loader_service = PDFLoaderService()
#             documents = pdf_loader_service.load_and_chunk_pdf(temp_file_path)
#
#             # Add metadata about S3 location and filename
#             for doc in documents:
#                 doc.metadata["s3_key"] = request.s3_key
#                 doc.metadata["file_name"] = request.filename
#
#             # Add to vector store
#             document_ids = vector_service.add_documents(documents)
#
#             logger.info(
#                 f"Successfully processed S3 document: {request.filename} ({len(documents)} chunks)"
#             )
#
#             return DocumentProcessResponse(
#                 message="Document processed successfully from S3",
#                 filename=request.filename,
#                 chunks_created=len(documents),
#                 document_id=document_ids[0] if document_ids else "unknown",
#                 s3_key=request.s3_key,
#             )
#
#         finally:
#             # Clean up temporary file and directory
#             if temp_file_path.exists():
#                 temp_dir = temp_file_path.parent
#                 shutil.rmtree(temp_dir, ignore_errors=True)
#                 logger.info(f"Cleaned up temporary files for {request.filename}")
#
#     except HTTPException:
#         raise
#     except Exception as e:
#         logger.error(f"S3 document processing error: {e}")
#         raise HTTPException(
#             status_code=500, detail=f"Failed to process S3 document: {str(e)}"
#         )


@router.post("/documents/process-s3", response_model=DocumentProcessResponse)
async def process_s3_document(
    request: ProcessS3Request,
    vector_service: VectorStoreService = Depends(get_vector_service),
) -> DocumentProcessResponse:
    """
    Process a document that was uploaded to S3 by the frontend.
    """
    try:
        s3_service = S3Service()

        if not s3_service.file_exists(request.s3_key):
            raise HTTPException(
                status_code=404, detail=f"File not found in S3: {request.s3_key}"
            )

        temp_file_path = s3_service.download_file(request.s3_key)

        try:
            pdf_loader_service = PDFLoaderService()
            documents = pdf_loader_service.load_and_chunk_pdf(temp_file_path)

            # IMPORTANT: Set consistent metadata
            for doc in documents:
                doc.metadata["s3_key"] = request.s3_key
                # Use the EXACT filename that will be used for filtering
                doc.metadata["file_name"] = (
                    request.s3_key
                )  # Use s3_key as file_name for consistency
                # Or if you want to use the original filename:
                # doc.metadata["file_name"] = request.filename

                logger.info(f"Document metadata: {doc.metadata}")

            document_ids = vector_service.add_documents(documents)

            logger.info(
                f"Successfully processed S3 document: {request.filename} ({len(documents)} chunks)"
            )
            logger.info(f"Using file_name metadata: {request.s3_key}")

            return DocumentProcessResponse(
                message="Document processed successfully from S3",
                filename=request.filename,
                chunks_created=len(documents),
                document_id=document_ids[0] if document_ids else "unknown",
                s3_key=request.s3_key,
            )

        finally:
            if temp_file_path.exists():
                temp_dir = temp_file_path.parent
                shutil.rmtree(temp_dir, ignore_errors=True)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"S3 document processing error: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to process S3 document: {str(e)}"
        )


@router.get("/debug/list-documents")
async def list_all_documents(
    vector_service: VectorStoreService = Depends(get_vector_service),
) -> Dict[str, Any]:
    """
    List all documents in the collection with their metadata.
    """
    try:
        # Get collection info
        collection_info = vector_service.get_collection_info()

        # Get some sample documents (search with a very broad query)
        sample_docs = vector_service.similarity_search("the", k=10)  # Broad search

        # Extract unique file names
        file_names = set()
        doc_samples = []

        for doc in sample_docs:
            file_name = doc.metadata.get("file_name", "Unknown")
            file_names.add(file_name)

            doc_samples.append(
                {
                    "file_name": file_name,
                    "page": doc.metadata.get("page"),
                    "type": doc.metadata.get("type"),
                    "content_preview": doc.page_content[:100] + "..."
                    if len(doc.page_content) > 100
                    else doc.page_content,
                }
            )

        return {
            "collection_info": collection_info,
            "total_sample_docs": len(sample_docs),
            "unique_file_names": list(file_names),
            "sample_documents": doc_samples[:5],  # First 5 samples
        }
    except Exception as e:
        logger.error(f"Error listing documents: {e}")
        return {"error": str(e)}


@router.get("/health/s3")
async def check_s3_connection() -> Dict[str, str]:
    """Health check for S3 connectivity."""
    try:
        s3_service = S3Service()
        # Try to list bucket (this will fail if no permissions, but that's ok for health check)
        s3_service.s3_client.head_bucket(Bucket=s3_service.bucket_name)
        return {"s3_status": "connected", "bucket": s3_service.bucket_name}
    except Exception as e:
        return {"s3_status": "error", "error": str(e)}
