import logging
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from config import settings
from services.embeddings import EmbeddingService

logger = logging.getLogger(__name__)
print("This is the Logger", logger)


class VectorStoreService:
    """Service for handling vector database operations."""

    def __init__(self):
        """Initialize the vector store service."""
        self.embedding_service = EmbeddingService()
        self.qdrant_url = settings.QDRANT_URL
        self.collection_name = settings.QDRANT_COLLECTION_NAME
        self._vector_store: Optional[QdrantVectorStore] = None
        self._client: Optional[QdrantClient] = None

        # Initialize the vector store
        self._initialize_vector_store()

    def _initialize_vector_store(self) -> None:
        """Initialize the Qdrant vector store."""
        try:
            self._client = QdrantClient(url=self.qdrant_url)

            # Check if collection exists, create if it doesn't
            collections = self._client.get_collections().collections
            collection_names = [col.name for col in collections]

            if self.collection_name not in collection_names:
                logger.info(f"Creating collection: {self.collection_name}")
                self._create_collection()

            # Initialize vector store
            self._vector_store = QdrantVectorStore.from_existing_collection(
                url=self.qdrant_url,
                collection_name=self.collection_name,
                embedding=self.embedding_service.get_embeddings_model(),
            )

            logger.info("Vector store initialized successfully")

        except Exception as e:
            logger.error(f"Failed to initialize vector store: {e}")
            raise

    def _create_collection(self) -> None:
        """Create a new collection in Qdrant."""
        if not self._client:
            raise RuntimeError("Qdrant client not initialized")

        self._client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=3072,
                distance=Distance.COSINE,
            ),
        )

    def add_documents(self, documents: List[Document]) -> List[str]:
        """
        Add documents to the vector store.

        Args:
            documents: List of documents to add

        Returns:
            List of document IDs
        """
        if not self._vector_store:
            raise RuntimeError("Vector store not initialized")

        try:
            ids = self._vector_store.add_documents(documents)
            logger.info(f"Added {len(documents)} documents to vector store")
            return ids
        except Exception as e:
            logger.error(f"Failed to add documents: {e}")
            raise

    def similarity_search(
        self,
        query: str,
        k: Optional[int] = None,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> List[Document]:
        """
        Perform similarity search on the vector store.

        Args:
            query: The search query
            k: Number of results to return
            filter_dict: Optional metadata filter

        Returns:
            List of similar documents
        """
        if not self._vector_store:
            raise RuntimeError("Vector store not initialized")

        k = k or settings.SIMILARITY_SEARCH_K

        try:
            # Use similarity_search without filter parameter to avoid validation issues
            if filter_dict:
                # For now, do basic search and filter results manually
                results = self._vector_store.similarity_search(query=query, k=k * 2)
                # Filter results based on metadata
                filtered_results = []
                for doc in results:
                    match = True
                    for filter_key, filter_value in filter_dict.items():
                        if doc.metadata.get(filter_key) != filter_value:
                            match = False
                            break
                    if match:
                        filtered_results.append(doc)
                    if len(filtered_results) >= k:
                        break
                results = filtered_results[:k]
            else:
                results = self._vector_store.similarity_search(query=query, k=k)

            logger.info(f"Found {len(results)} similar documents for query")
            return results
        except Exception as e:
            logger.error(f"Similarity search failed: {e}")
            raise

    def get_collection_info(self) -> Dict[str, Any]:
        """
        Get information about the collection.

        Returns:
            Dictionary with collection information
        """
        if not self._client:
            raise RuntimeError("Qdrant client not initialized")

        try:
            info = self._client.get_collection(self.collection_name)
            return {
                "name": self.collection_name,
                "vector_size": 3072,  # text-embedding-3-large dimension
                "points_count": info.points_count
                if hasattr(info, "points_count")
                else 0,
                "status": str(info.status) if hasattr(info, "status") else "unknown",
            }
        except Exception as e:
            logger.error(f"Failed to get collection info: {e}")
            return {
                "name": self.collection_name,
                "vector_size": 3072,
                "points_count": 0,
                "status": "error",
            }

    def delete_collection(self) -> bool:
        """
        Delete the entire collection.

        Returns:
            True if successful
        """
        if not self._client:
            raise RuntimeError("Qdrant client not initialized")

        try:
            self._client.delete_collection(self.collection_name)
            logger.info(f"Deleted collection: {self.collection_name}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete collection: {e}")
            raise
