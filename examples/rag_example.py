"""
Example: RAG (Retrieval-Augmented Generation) pipeline using HuggingFace
embeddings and a local LLM.

Run:
    python examples/rag_example.py
"""

from langchain_core.documents import Document

from src.llm_pipeline import build_local_llm_pipeline
from src.rag_pipeline import build_embeddings, build_vectorstore, build_rag_chain


_SAMPLE_DOCUMENTS = [
    Document(
        page_content=(
            "LangChain is a framework for developing applications powered by "
            "large language models. It provides tools for chaining together "
            "components like prompts, models, and output parsers."
        ),
        metadata={"source": "langchain_docs"},
    ),
    Document(
        page_content=(
            "HuggingFace is a platform that hosts thousands of pre-trained "
            "machine learning models for NLP, computer vision, and more. "
            "The transformers library simplifies model loading and inference."
        ),
        metadata={"source": "huggingface_docs"},
    ),
    Document(
        page_content=(
            "Retrieval-Augmented Generation (RAG) combines a retrieval system "
            "with a language model. Documents are embedded and stored in a "
            "vector store. At query time, relevant documents are retrieved "
            "and provided as context to the LLM."
        ),
        metadata={"source": "rag_paper"},
    ),
    Document(
        page_content=(
            "Sentence transformers produce dense vector representations of "
            "text, enabling semantic similarity search. The all-MiniLM-L6-v2 "
            "model is a popular lightweight option for embedding sentences."
        ),
        metadata={"source": "sbert_docs"},
    ),
]


def main() -> None:
    print("Building embeddings and vector store...")
    embeddings = build_embeddings()
    vectorstore = build_vectorstore(_SAMPLE_DOCUMENTS, embeddings)

    print("Loading LLM (gpt2)...")
    llm = build_local_llm_pipeline(model_name="gpt2", max_new_tokens=150, device=-1)

    chain = build_rag_chain(vectorstore, llm, k=2)

    question = "What is LangChain used for?"
    print(f"\nQuestion: {question}")
    response = chain.invoke(question)
    print(f"Answer: {response}")


if __name__ == "__main__":
    main()
