"""
Example: Basic LLM usage with a local HuggingFace model via LangChain.

Run:
    python examples/basic_llm.py
"""

from src.llm_pipeline import build_local_llm_pipeline, build_llm_chain


def main() -> None:
    print("Loading model (gpt2)...")
    llm = build_local_llm_pipeline(
        model_name="gpt2",
        max_new_tokens=100,
        temperature=0.7,
        device=-1,
    )

    chain = build_llm_chain(llm)

    question = "What is machine learning?"
    print(f"\nQuestion: {question}")
    response = chain.invoke({"question": question})
    print(f"Answer: {response}")


if __name__ == "__main__":
    main()
