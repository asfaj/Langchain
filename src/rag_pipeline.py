from __future__ import annotations

from typing import Any

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


_DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_RAG_PROMPT_TEMPLATE = (
    "Use the following context to answer the question. "
    "If you don't know the answer, say so.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n\n"
    "Answer:"
)


def build_embeddings(model_name: str = _DEFAULT_EMBEDDING_MODEL) -> HuggingFaceEmbeddings:
    """
    Build a HuggingFace sentence-transformers embeddings model.

    Args:
        model_name: HuggingFace model identifier for embeddings.

    Returns:
        A LangChain-compatible HuggingFaceEmbeddings instance.
    """
    return HuggingFaceEmbeddings(model_name=model_name)


def build_vectorstore(
    documents: list[Document],
    embeddings: HuggingFaceEmbeddings | None = None,
) -> FAISS:
    """
    Build an in-memory FAISS vector store from a list of documents.

    Args:
        documents: List of LangChain Document objects to index.
        embeddings: Optional embeddings model. Defaults to the
            all-MiniLM-L6-v2 sentence-transformers model.

    Returns:
        A populated FAISS vector store.
    """
    if embeddings is None:
        embeddings = build_embeddings()
    return FAISS.from_documents(documents, embeddings)


def build_rag_chain(
    vectorstore: FAISS,
    llm: Any,
    k: int = 4,
    prompt_template: str | None = None,
):
    """
    Build a Retrieval-Augmented Generation (RAG) chain.

    The chain retrieves the top-k relevant documents from the vector store
    and feeds them as context to the LLM.

    Args:
        vectorstore: A populated FAISS (or any LangChain) vector store.
        llm: A LangChain-compatible LLM instance.
        k: Number of documents to retrieve per query.
        prompt_template: Optional custom prompt template with {context}
            and {question} placeholders.

    Returns:
        A runnable LangChain LCEL chain.
    """
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})

    if prompt_template is None:
        prompt_template = _RAG_PROMPT_TEMPLATE

    prompt = PromptTemplate.from_template(prompt_template)

    def _format_docs(docs: list[Document]) -> str:
        return "\n\n".join(doc.page_content for doc in docs)

    return (
        {"context": retriever | _format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
