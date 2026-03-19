"""Unit tests for src/rag_pipeline.py."""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from src.rag_pipeline import (
    build_embeddings,
    build_vectorstore,
    build_rag_chain,
    _DEFAULT_EMBEDDING_MODEL,
)


_SAMPLE_DOCS = [
    Document(page_content="LangChain simplifies LLM application development."),
    Document(page_content="HuggingFace provides pre-trained transformer models."),
    Document(page_content="RAG combines retrieval with language generation."),
]


class TestBuildEmbeddings:
    @patch("src.rag_pipeline.HuggingFaceEmbeddings")
    def test_returns_embeddings_with_default_model(self, mock_cls):
        mock_cls.return_value = MagicMock()
        result = build_embeddings()
        mock_cls.assert_called_once_with(model_name=_DEFAULT_EMBEDDING_MODEL)
        assert result is mock_cls.return_value

    @patch("src.rag_pipeline.HuggingFaceEmbeddings")
    def test_returns_embeddings_with_custom_model(self, mock_cls):
        mock_cls.return_value = MagicMock()
        build_embeddings(model_name="custom/model")
        mock_cls.assert_called_once_with(model_name="custom/model")


class TestBuildVectorstore:
    @patch("src.rag_pipeline.FAISS")
    def test_creates_faiss_from_documents(self, mock_faiss_cls):
        mock_faiss_cls.from_documents.return_value = MagicMock()
        mock_embeddings = MagicMock()
        result = build_vectorstore(_SAMPLE_DOCS, mock_embeddings)
        mock_faiss_cls.from_documents.assert_called_once_with(_SAMPLE_DOCS, mock_embeddings)
        assert result is mock_faiss_cls.from_documents.return_value

    @patch("src.rag_pipeline.HuggingFaceEmbeddings")
    @patch("src.rag_pipeline.FAISS")
    def test_builds_default_embeddings_when_none_provided(self, mock_faiss_cls, mock_emb_cls):
        mock_emb_cls.return_value = MagicMock()
        mock_faiss_cls.from_documents.return_value = MagicMock()
        build_vectorstore(_SAMPLE_DOCS)
        mock_emb_cls.assert_called_once()


class TestBuildRagChain:
    def test_chain_is_created(self):
        mock_vectorstore = MagicMock()
        mock_vectorstore.as_retriever.return_value = MagicMock()
        mock_llm = MagicMock()
        chain = build_rag_chain(mock_vectorstore, mock_llm)
        assert chain is not None
        mock_vectorstore.as_retriever.assert_called_once_with(search_kwargs={"k": 4})

    def test_custom_k_is_passed_to_retriever(self):
        mock_vectorstore = MagicMock()
        mock_vectorstore.as_retriever.return_value = MagicMock()
        mock_llm = MagicMock()
        build_rag_chain(mock_vectorstore, mock_llm, k=2)
        mock_vectorstore.as_retriever.assert_called_once_with(search_kwargs={"k": 2})
