import logging
import json
from typing import Any, AsyncGenerator, Dict, List, Optional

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
        """Format retrieved documents into a context string."""
        context_parts = []

        for doc in documents:
            page = doc.metadata.get("page", "Unknown")
            content_type = doc.metadata.get("type", "text")
            file_name = doc.metadata.get("file_name", "Unknown")

            context_parts.append(
                f"[{file_name} - Page {page}] ({content_type})\n{doc.page_content}"
            )

        return "\n\n".join(context_parts)

    def _get_system_prompt(self, context: str) -> str:
        """Generate system prompt with context."""
        return f"""
You are an AI Tutor for students, specialized in helping them understand academic content.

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
{context}
""".strip()

    def generate_response(
        self,
        query: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        k: Optional[int] = None,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Generate a response using RAG."""
        try:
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

            context = self._format_context(retrieved_docs)

            messages = [{"role": "system", "content": self._get_system_prompt(context)}]

            if chat_history:
                messages.extend(chat_history)

            messages.append({"role": "user", "content": query})

            response = self.openai_client.chat.completions.create(
                model=self.chat_model,
                messages=messages,  # type: ignore
                temperature=0.7,
                max_tokens=1000,
            )

            sources = [
                {
                    "page": doc.metadata.get("page"),
                    "file_name": doc.metadata.get("file_name"),
                    "type": doc.metadata.get("type"),
                    "content_preview": (
                        doc.page_content[:200] + "..."
                        if len(doc.page_content) > 200
                        else doc.page_content
                    ),
                }
                for doc in retrieved_docs
            ]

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
        """Generate a simple response (legacy)."""
        return self.generate_response(query)["response"]

    async def generate_streaming_response(
        self,
        query: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        k: Optional[int] = None,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> AsyncGenerator[str, None]:
        """
        Generate a streaming response using RAG.
        """
        try:
            logger.info(f"Starting streaming response for query: {query[:50]}...")
            logger.info(f"Filter dict: {filter_dict}")
            logger.info(f"K value: {k}")

            # Retrieve relevant documents (same as before)
            retrieved_docs = self.vector_service.similarity_search(
                query=query,
                k=k or settings.SIMILARITY_SEARCH_K,
                filter_dict=filter_dict,
            )

            logger.info(f"Retrieved {len(retrieved_docs)} documents")

            # Debug: Print first few docs if any
            for i, doc in enumerate(retrieved_docs[:2]):
                logger.info(f"Doc {i}: {doc.page_content[:100]}...")
                logger.info(f"Doc {i} metadata: {doc.metadata}")

            if not retrieved_docs:
                logger.warning("No documents found in similarity search")
                yield (
                    json.dumps(
                        {
                            "type": "error",
                            "content": "I couldn't find any relevant information in the documents to answer your question.",
                        }
                    )
                    + "\n"
                )
                return

            # Format context and prepare messages
            context = self._format_context(retrieved_docs)
            logger.info(f"Context length: {len(context)} characters")

            messages = [{"role": "system", "content": self._get_system_prompt(context)}]

            if chat_history:
                messages.extend(chat_history)
                logger.info(f"Added {len(chat_history)} chat history messages")

            messages.append({"role": "user", "content": query})

            # Send sources first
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

            yield json.dumps({"type": "sources", "content": sources}) + "\n"

            # Stream the response
            logger.info("Starting OpenAI streaming...")
            stream = self.openai_client.chat.completions.create(
                model=self.chat_model,
                messages=messages,
                temperature=0.7,
                max_tokens=1000,
                stream=True,
            )

            for chunk in stream:
                if chunk.choices[0].delta.content is not None:
                    content = chunk.choices[0].delta.content
                    yield json.dumps({"type": "content", "content": content}) + "\n"

            yield json.dumps({"type": "done"}) + "\n"
            logger.info("Streaming completed successfully")

        except Exception as e:
            logger.error(f"Failed to generate streaming RAG response: {e}")
            import traceback

            logger.error(traceback.format_exc())
            yield json.dumps({"type": "error", "content": f"Error: {str(e)}"}) + "\n"
