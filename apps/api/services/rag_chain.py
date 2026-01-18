import logging
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document
from openai import OpenAI

from config import settings
from services.vectorstore import VectorStoreService

logger = logging.getLogger(__name__)


class RAGChainService:
    """Service for handling RAG (Retrieval-Augmented Generation) operations."""

    def __init__(self, vector_service: Optional[VectorStoreService] = None):
        """Initialize the RAG chain service."""
        self.vector_service = vector_service or VectorStoreService()
        self.openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)
        self.chat_model = settings.OPENAI_CHAT_MODEL

    def _format_context(self, documents: List[Document]) -> str:
        """
        Format retrieved documents into context string.

        Args:
            documents: List of retrieved documents

        Returns:
            Formatted context string
        """
        context_parts = []

        for doc in documents:
            page = doc.metadata.get("page", "Unknown")
            content_type = doc.metadata.get("type", "text")
            file_name = doc.metadata.get("file_name", "Unknown")

            context_part = (
                f"[{file_name} - Page {page}] ({content_type})\n{doc.page_content}"
            )
            context_parts.append(context_part)

        return "\n\n".join(context_parts)

    def _get_system_prompt(self, context: str) -> str:
        """
        Generate system prompt with context.

        Args:
            context: The retrieved context

        Returns:
            System prompt string
        """
        return f"""You are an AI Tutor for students, specialized in helping them understand academic content.

Rules:
- Answer strictly using the provided context below.
- If mathematical equations are involved, explain step-by-step with clear reasoning.
- If tables are involved, explain them row-wise or column-wise as appropriate.
- Always mention the page number and source file where the information comes from.
- If the answer is not in the context, say "I couldn't find that information in the provided documents."
- Be encouraging and supportive in your explanations.
- Break down complex concepts into simpler parts.
- Use examples when helpful.

Context:
{context}"""

    def generate_response(
        self,
        query: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        k: Optional[int] = None,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Generate a response using RAG.

        Args:
            query: User's question
            chat_history: Previous chat messages
            k: Number of documents to retrieve
            filter_dict: Optional metadata filter for retrieval

        Returns:
            Dictionary containing response and metadata
        """
        try:
            # Retrieve relevant documents
            retrieved_docs = self.vector_service.similarity_search(
                query=query,
                k=k or settings.SIMILARITY_SEARCH_K,
                filter_dict=filter_dict,
            )

            if not retrieved_docs:
                return {
                    "response": "I couldn't find any relevant information in the documents to answer your question.",
                    "sources": [],
                    "context_used": "",
                }

            # Format context
            context = self._format_context(retrieved_docs)

            # Prepare messages
            messages = [{"role": "system", "content": self._get_system_prompt(context)}]

            # Add chat history if provided
            if chat_history:
                messages.extend(chat_history)

            # Add current query
            messages.append({"role": "user", "content": query})

            # Generate response
            response = self.openai_client.chat.completions.create(
                model=self.chat_model,
                messages=messages,  # type: ignore
                temperature=0.7,
                max_tokens=1000,
            )

            # Extract sources information
            sources = []
            for doc in retrieved_docs:
                source_info = {
                    "page": doc.metadata.get("page"),
                    "file_name": doc.metadata.get("file_name"),
                    "type": doc.metadata.get("type"),
                    "content_preview": doc.page_content[:200] + "..."
                    if len(doc.page_content) > 200
                    else doc.page_content,
                }
                sources.append(source_info)

            return {
                "response": response.choices[0].message.content,
                "sources": sources,
                "context_used": context,
                "model_used": self.chat_model,
                "tokens_used": response.usage.total_tokens if response.usage else None,
            }

        except Exception as e:
            logger.error(f"Failed to generate RAG response: {e}")
            raise

    def generate_simple_response(self, query: str) -> str:
        """
        Generate a simple response (legacy method for backwards compatibility).

        Args:
            query: User's question

        Returns:
            Response string
        """
        result = self.generate_response(query)
        return result["response"]
