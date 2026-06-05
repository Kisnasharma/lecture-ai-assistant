from __future__ import annotations

import logging
from typing import Any

from config import CHROMA_DIR, settings
from utils.llm import LLMClient

logger = logging.getLogger(__name__)


class RAGError(RuntimeError):
    pass


class LectureRAG:
    def __init__(self, lecture_id: int) -> None:
        self.lecture_id = lecture_id
        self.collection_name = f"lecture_{lecture_id}"

    def _vector_store(self):
        try:
            from langchain_chroma import Chroma
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError as exc:
            raise RAGError(
                "Install langchain-chroma and langchain-huggingface for RAG search."
            ) from exc
        embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
        return Chroma(
            collection_name=self.collection_name,
            embedding_function=embeddings,
            persist_directory=str(CHROMA_DIR),
        )

    def index_transcript(self, transcript: str) -> int:
        try:
            from langchain_text_splitters import RecursiveCharacterTextSplitter
        except ImportError as exc:
            raise RAGError("Install langchain-text-splitters for transcript chunking.") from exc
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        chunks = splitter.split_text(transcript)
        if not chunks:
            raise RAGError("Transcript is empty; nothing to index.")
        store = self._vector_store()
        ids = [f"{self.lecture_id}-{index}" for index in range(len(chunks))]
        metadata = [{"lecture_id": self.lecture_id, "chunk": index} for index in range(len(chunks))]
        store.add_texts(chunks, metadatas=metadata, ids=ids)
        return len(chunks)

    def answer(self, question: str, llm: LLMClient | None = None, k: int = 5) -> dict[str, Any]:
        store = self._vector_store()
        docs = store.similarity_search(question, k=k)
        context = "\n\n".join(doc.page_content for doc in docs)
        if not context:
            return {"answer": "I could not find this in the lecture content.", "sources": []}
        client = llm or LLMClient()
        answer = client.generate_text(
            f"""
Answer the student question using only the lecture context below.
If the answer is not present, say that the lecture content does not provide enough information.

Question: {question}

Lecture context:
{context}
""",
            temperature=0.6,
        )
        return {
            "answer": answer,
            "sources": [
                {"chunk": doc.metadata.get("chunk"), "content": doc.page_content[:600]} for doc in docs
            ],
        }

    def delete_index(self) -> None:
        try:
            store = self._vector_store()
            store.delete_collection()
        except Exception as exc:
            logger.warning("Could not delete Chroma collection %s: %s", self.collection_name, exc)
