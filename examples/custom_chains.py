"""
Example: Custom LangChain chains (summarisation, translation, parallel).

Run:
    python examples/custom_chains.py
"""

from src.llm_pipeline import build_local_llm_pipeline
from src.custom_chain import (
    build_summarisation_chain,
    build_translation_chain,
    build_parallel_chain,
)

_SAMPLE_TEXT = (
    "Large language models (LLMs) are a type of artificial intelligence that "
    "can generate human-like text. They are trained on vast amounts of data "
    "and can perform a wide range of natural language processing tasks such as "
    "translation, summarisation, question answering, and code generation. "
    "Models like GPT and LLaMA have demonstrated impressive capabilities across "
    "many domains."
)


def main() -> None:
    print("Loading LLM (gpt2)...")
    llm = build_local_llm_pipeline(model_name="gpt2", max_new_tokens=150, device=-1)

    print("\n--- Summarisation ---")
    summarise_chain = build_summarisation_chain(llm)
    summary = summarise_chain.invoke({"text": _SAMPLE_TEXT})
    print(summary)

    print("\n--- Translation (Spanish) ---")
    translate_chain = build_translation_chain(llm, target_language="Spanish")
    translation = translate_chain.invoke({"text": _SAMPLE_TEXT})
    print(translation)

    print("\n--- Parallel (Summary + French Translation) ---")
    parallel_chain = build_parallel_chain(llm)
    result = parallel_chain.invoke({"text": _SAMPLE_TEXT})
    print("Summary:", result["summary"])
    print("French Translation:", result["translation"])


if __name__ == "__main__":
    main()
