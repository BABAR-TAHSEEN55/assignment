from typing import List

from langchain_openai import OpenAIEmbeddings

from config import settings


class EmbeddingService:
    """Service for handling document embeddings."""

    def __init__(self):
        """Initialize the embedding service."""
        self.embeddings = OpenAIEmbeddings(
            model=settings.OPENAI_EMBEDDING_MODEL,
        )

    def embed_query(self, query: str) -> List[float]:
        """
        Embed a single query string.

        Args:
            query: The query string to embed

        Returns:
            List of floats representing the embedding
        """
        return self.embeddings.embed_query(query)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Embed multiple documents.

        Args:
            texts: List of text strings to embed

        Returns:
            List of embeddings (each embedding is a list of floats)
        """
        return self.embeddings.embed_documents(texts)

    def get_embeddings_model(self) -> OpenAIEmbeddings:
        """
        Get the embeddings model instance.

        Returns:
            OpenAIEmbeddings instance
        """
        return self.embeddings
