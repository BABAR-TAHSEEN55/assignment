from fastapi import APIRouter, Depends
from typing import Dict, Any

router = APIRouter()


@router.get("/health")
async def health_check() -> Dict[str, str]:
    """
    Health check endpoint.

    Returns:
        Dictionary with health status
    """
    return {"status": "healthy", "message": "Lizen API is running"}


@router.get("/health/detailed")
async def detailed_health_check() -> Dict[str, Any]:
    """
    Detailed health check endpoint.

    Returns:
        Dictionary with detailed health information
    """
    return {
        "status": "healthy",
        "message": "Lizen API is running",
        "version": "0.1.0",
        "components": {
            "api": "healthy",
            "vector_database": "healthy",  # TODO: Add actual health checks
        },
    }
