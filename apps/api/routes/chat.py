from fastapi import APIRouter, HTTPException, Request, Depends
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from fastapi.responses import StreamingResponse
import logging

from services.rag_chain import RAGChainService
from services.vectorstore import VectorStoreService

logger = logging.getLogger(__name__)
router = APIRouter()


class ChatMessage(BaseModel):
    """Chat message model."""

    role: str = Field(..., description="Message role: 'user' or 'assistant'")
    content: str = Field(..., description="Message content")


class ChatRequest(BaseModel):
    """Chat request model."""

    message: str = Field(..., description="User's message/question")
    chat_history: Optional[List[ChatMessage]] = Field(
        default=[], description="Previous chat messages"
    )
    k: Optional[int] = Field(
        default=4, description="Number of documents to retrieve", ge=1, le=10
    )
    filter_by_type: Optional[str] = Field(
        default=None, description="Filter by content type: 'math', 'table', or 'text'"
    )
    filter_by_file: Optional[str] = Field(
        default=None, description="Filter by file name"
    )


class ChatResponse(BaseModel):
    """Chat response model."""

    response: str = Field(..., description="AI tutor's response")
    sources: List[Dict[str, Any]] = Field(..., description="Source documents used")
    metadata: Dict[str, Any] = Field(..., description="Additional metadata")


def get_vector_service(request: Request) -> VectorStoreService:
    """Dependency to get vector service from app state."""
    return request.app.state.vector_service


@router.post("/chat", response_model=ChatResponse)
async def chat(
    chat_request: ChatRequest,
    vector_service: VectorStoreService = Depends(get_vector_service),
) -> ChatResponse:
    """
    Chat with the AI tutor.

    Args:
        chat_request: The chat request containing message and history
        vector_service: Vector store service dependency

    Returns:
        ChatResponse with AI tutor's response and sources
    """
    try:
        # Initialize RAG chain service
        rag_service = RAGChainService(vector_service)

        # Prepare filter dictionary
        filter_dict = {}
        if chat_request.filter_by_type:
            filter_dict["type"] = chat_request.filter_by_type
        if chat_request.filter_by_file:
            filter_dict["file_name"] = chat_request.filter_by_file

        # Convert chat history to the expected format
        chat_history = []
        if chat_request.chat_history:
            for msg in chat_request.chat_history:
                chat_history.append({"role": msg.role, "content": msg.content})

        # Generate response
        result = rag_service.generate_response(
            query=chat_request.message,
            chat_history=chat_history,
            k=chat_request.k,
            filter_dict=filter_dict if filter_dict else None,
        )

        return ChatResponse(
            response=result["response"],
            sources=result["sources"],
            metadata={
                "model_used": result.get("model_used"),
                "tokens_used": result.get("tokens_used"),
                "context_length": len(result.get("context_used", "")),
                "sources_count": len(result["sources"]),
            },
        )

    except Exception as e:
        logger.error(f"Chat endpoint error: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to process chat request: {str(e)}"
        )


@router.get("/chat/sources")
async def get_available_sources(
    vector_service: VectorStoreService = Depends(get_vector_service),
) -> Dict[str, Any]:
    """
    Get information about available sources in the vector database.

    Args:
        vector_service: Vector store service dependency

    Returns:
        Dictionary with source information
    """
    try:
        collection_info = vector_service.get_collection_info()
        return {
            "collection_info": collection_info,
            "available_filters": {
                "content_types": ["text", "math", "table"],
                "note": "File names depend on uploaded documents",
            },
        }
    except Exception as e:
        logger.error(f"Sources endpoint error: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to get source information: {str(e)}"
        )


@router.post("/chat/stream")
async def chat_stream(
    chat_request: ChatRequest,
    vector_service: VectorStoreService = Depends(get_vector_service),
) -> StreamingResponse:
    """
    Stream chat with the AI tutor.
    """
    try:
        rag_service = RAGChainService(vector_service)

        filter_dict = {}
        if chat_request.filter_by_type:
            filter_dict["type"] = chat_request.filter_by_type
        if chat_request.filter_by_file:
            filter_dict["file_name"] = chat_request.filter_by_file

        chat_history = []
        if chat_request.chat_history:
            for msg in chat_request.chat_history:
                chat_history.append({"role": msg.role, "content": msg.content})

        async def generate():
            async for chunk in rag_service.generate_streaming_response(
                query=chat_request.message,
                chat_history=chat_history,
                k=chat_request.k,
                filter_dict=filter_dict if filter_dict else None,
            ):
                yield f"data: {chunk}\n\n"

        return StreamingResponse(
            generate(),
            media_type="text/plain",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )

    except Exception as e:
        logger.error(f"Stream chat endpoint error: {e}")
        raise HTTPException(
            status_code=500, detail=f"Failed to process stream chat request: {str(e)}"
        )
