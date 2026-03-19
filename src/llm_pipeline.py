from langchain_huggingface import HuggingFacePipeline, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline


def build_local_llm_pipeline(
    model_name: str = "gpt2",
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    device: int = -1,
) -> HuggingFacePipeline:
    """
    Build a local HuggingFace LLM pipeline for use with LangChain.

    Args:
        model_name: HuggingFace model identifier (default: gpt2).
        max_new_tokens: Maximum number of new tokens to generate.
        temperature: Sampling temperature for generation.
        device: Device index (-1 for CPU, 0+ for GPU).

    Returns:
        A LangChain-compatible HuggingFacePipeline LLM.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)

    hf_pipeline = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        device=device,
    )
    return HuggingFacePipeline(pipeline=hf_pipeline)


def build_endpoint_llm(
    repo_id: str = "mistralai/Mistral-7B-Instruct-v0.2",
    max_new_tokens: int = 512,
    temperature: float = 0.5,
    huggingfacehub_api_token: str | None = None,
) -> HuggingFaceEndpoint:
    """
    Build a HuggingFace Inference Endpoint LLM for use with LangChain.

    Requires a valid HuggingFace API token, either passed directly or set in
    the HUGGINGFACEHUB_API_TOKEN environment variable.

    Args:
        repo_id: HuggingFace model repository ID.
        max_new_tokens: Maximum number of new tokens to generate.
        temperature: Sampling temperature for generation.
        huggingfacehub_api_token: Optional HuggingFace API token.

    Returns:
        A LangChain-compatible HuggingFaceEndpoint LLM.
    """
    kwargs: dict = dict(
        repo_id=repo_id,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    if huggingfacehub_api_token:
        kwargs["huggingfacehub_api_token"] = huggingfacehub_api_token
    return HuggingFaceEndpoint(**kwargs)


def build_llm_chain(llm, prompt_template: str | None = None):
    """
    Build a simple LangChain LCEL chain (prompt | LLM | parser).

    Args:
        llm: A LangChain-compatible LLM instance.
        prompt_template: Optional prompt template string with {question}
            placeholder. Defaults to a generic Q&A template.

    Returns:
        A runnable LangChain chain.
    """
    if prompt_template is None:
        prompt_template = (
            "Answer the following question concisely.\n\nQuestion: {question}\n\nAnswer:"
        )
    prompt = PromptTemplate.from_template(prompt_template)
    return prompt | llm | StrOutputParser()
