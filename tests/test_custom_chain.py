"""Unit tests for src/custom_chain.py."""

from unittest.mock import MagicMock

import pytest

from src.custom_chain import (
    build_summarisation_chain,
    build_translation_chain,
    build_parallel_chain,
    build_sentiment_chain,
)


class TestBuildSummarisationChain:
    def test_chain_is_created(self):
        mock_llm = MagicMock()
        chain = build_summarisation_chain(mock_llm)
        assert chain is not None

    def test_chain_invokes_llm(self):
        mock_llm = MagicMock(return_value="A short summary.")
        chain = build_summarisation_chain(mock_llm)
        chain.invoke({"text": "Some long text."})
        assert mock_llm.called


class TestBuildTranslationChain:
    def test_chain_is_created_with_default_language(self):
        mock_llm = MagicMock()
        chain = build_translation_chain(mock_llm)
        assert chain is not None

    def test_chain_is_created_with_custom_language(self):
        mock_llm = MagicMock()
        chain = build_translation_chain(mock_llm, target_language="German")
        assert chain is not None

    def test_chain_invokes_llm(self):
        mock_llm = MagicMock(return_value="Hola Mundo")
        chain = build_translation_chain(mock_llm, target_language="Spanish")
        chain.invoke({"text": "Hello World"})
        assert mock_llm.called


class TestBuildParallelChain:
    def test_chain_is_created(self):
        mock_llm = MagicMock()
        chain = build_parallel_chain(mock_llm)
        assert chain is not None


class TestBuildSentimentChain:
    def test_chain_is_created(self):
        mock_llm = MagicMock()
        chain = build_sentiment_chain(mock_llm)
        assert chain is not None
