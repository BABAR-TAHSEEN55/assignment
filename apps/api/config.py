import os
from pathlib import Path
from dotenv import load_dotenv


load_dotenv()


# This file contains all the important configuration needed for the RAG pipeline


class Settings:
    API_TITLE: str = "Lizen"
    API_DESCRIPTION: str = "RAG-based AI tutoring system"
    API_VERSION: str = "0.1.0"

    # OpenAI Configuration
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-large"
    OPENAI_CHAT_MODEL: str = "gpt-4o-mini"

    # Qdrant Configuration
    QDRANT_URL: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    QDRANT_COLLECTION_NAME: str = os.getenv("QDRANT_COLLECTION_NAME", "lizen")

    # Document Processing
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    SIMILARITY_SEARCH_K: int = 4

    # File Paths
    PDF_DIRECTORY: Path = Path(__file__).parent / "services" / "pdfs"

    # CORS
    ALLOWED_ORIGINS: list = ["http://localhost:3000", "http://127.0.0.1:3000"]


settings = Settings()
