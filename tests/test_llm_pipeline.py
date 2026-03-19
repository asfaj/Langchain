"""Unit tests for src/llm_pipeline.py."""

from unittest.mock import MagicMock, patch

import pytest

from src.llm_pipeline import build_llm_chain, build_endpoint_llm, build_local_llm_pipeline


class TestBuildLlmChain:
    def test_chain_is_created_with_default_prompt(self):
        mock_llm = MagicMock()
        chain = build_llm_chain(mock_llm)
        assert chain is not None

    def test_chain_is_created_with_custom_prompt(self):
        mock_llm = MagicMock()
        chain = build_llm_chain(mock_llm, prompt_template="Tell me about {question}.")
        assert chain is not None

    def test_chain_invokes_llm(self):
        mock_llm = MagicMock(return_value="LangChain is a framework.")
        chain = build_llm_chain(mock_llm)
        # The chain wraps the LLM; invoking it should call through to the LLM.
        result = chain.invoke({"question": "What is LangChain?"})
        assert mock_llm.called


class TestBuildLocalLlmPipeline:
    @patch("src.llm_pipeline.HuggingFacePipeline")
    @patch("src.llm_pipeline.AutoTokenizer.from_pretrained")
    @patch("src.llm_pipeline.AutoModelForCausalLM.from_pretrained")
    @patch("src.llm_pipeline.pipeline")
    def test_returns_huggingface_pipeline(
        self, mock_pipeline, mock_model, mock_tokenizer, mock_hf_pipeline_cls
    ):
        mock_pipeline.return_value = MagicMock()
        mock_hf_pipeline_cls.return_value = MagicMock()
        result = build_local_llm_pipeline(model_name="gpt2")
        mock_hf_pipeline_cls.assert_called_once()
        assert result is mock_hf_pipeline_cls.return_value

    @patch("src.llm_pipeline.HuggingFacePipeline")
    @patch("src.llm_pipeline.AutoTokenizer.from_pretrained")
    @patch("src.llm_pipeline.AutoModelForCausalLM.from_pretrained")
    @patch("src.llm_pipeline.pipeline")
    def test_pipeline_called_with_correct_task(
        self, mock_pipeline, mock_model, mock_tokenizer, mock_hf_pipeline_cls
    ):
        mock_pipeline.return_value = MagicMock()
        mock_hf_pipeline_cls.return_value = MagicMock()
        build_local_llm_pipeline(model_name="gpt2", max_new_tokens=50)
        mock_pipeline.assert_called_once()
        call_args = mock_pipeline.call_args
        assert call_args[0][0] == "text-generation"

    @patch("src.llm_pipeline.HuggingFacePipeline")
    @patch("src.llm_pipeline.AutoTokenizer.from_pretrained")
    @patch("src.llm_pipeline.AutoModelForCausalLM.from_pretrained")
    @patch("src.llm_pipeline.pipeline")
    def test_pipeline_uses_provided_params(
        self, mock_pipeline, mock_model, mock_tokenizer, mock_hf_pipeline_cls
    ):
        mock_pipeline.return_value = MagicMock()
        mock_hf_pipeline_cls.return_value = MagicMock()
        build_local_llm_pipeline(model_name="gpt2", max_new_tokens=128, temperature=0.9, device=0)
        _, kwargs = mock_pipeline.call_args
        assert kwargs["max_new_tokens"] == 128
        assert kwargs["temperature"] == 0.9
        assert kwargs["device"] == 0


class TestBuildEndpointLlm:
    @patch("src.llm_pipeline.HuggingFaceEndpoint")
    def test_returns_endpoint_llm(self, mock_endpoint_cls):
        mock_endpoint_cls.return_value = MagicMock()
        result = build_endpoint_llm(repo_id="test/model")
        mock_endpoint_cls.assert_called_once()
        assert result is mock_endpoint_cls.return_value

    @patch("src.llm_pipeline.HuggingFaceEndpoint")
    def test_passes_api_token_when_provided(self, mock_endpoint_cls):
        mock_endpoint_cls.return_value = MagicMock()
        build_endpoint_llm(repo_id="test/model", huggingfacehub_api_token="my_token")
        _, kwargs = mock_endpoint_cls.call_args
        assert kwargs["huggingfacehub_api_token"] == "my_token"

    @patch("src.llm_pipeline.HuggingFaceEndpoint")
    def test_no_api_token_key_when_not_provided(self, mock_endpoint_cls):
        mock_endpoint_cls.return_value = MagicMock()
        build_endpoint_llm(repo_id="test/model")
        _, kwargs = mock_endpoint_cls.call_args
        assert "huggingfacehub_api_token" not in kwargs
