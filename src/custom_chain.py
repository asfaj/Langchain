from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.runnables import RunnableLambda, RunnableParallel


def build_summarisation_chain(llm):
    """
    Build a text summarisation chain.

    Args:
        llm: A LangChain-compatible LLM instance.

    Returns:
        A runnable chain that accepts a ``text`` key and returns a summary.
    """
    prompt = PromptTemplate.from_template(
        "Summarise the following text in 2-3 sentences.\n\nText:\n{text}\n\nSummary:"
    )
    return prompt | llm | StrOutputParser()


def build_translation_chain(llm, target_language: str = "Spanish"):
    """
    Build a translation chain.

    Args:
        llm: A LangChain-compatible LLM instance.
        target_language: Language to translate into (default: Spanish).

    Returns:
        A runnable chain that accepts a ``text`` key and returns
        the translated text.
    """
    prompt = PromptTemplate.from_template(
        "Translate the following text to {target_language}.\n\nText:\n{text}\n\nTranslation:"
    )
    return (
        RunnableLambda(lambda inputs: {**inputs, "target_language": target_language})
        | prompt
        | llm
        | StrOutputParser()
    )


def build_parallel_chain(llm):
    """
    Build a parallel chain that simultaneously summarises and translates text.

    Args:
        llm: A LangChain-compatible LLM instance.

    Returns:
        A runnable chain that returns a dict with ``summary`` and
        ``translation`` keys.
    """
    summarise_prompt = PromptTemplate.from_template(
        "Summarise the following text in 2-3 sentences.\n\nText:\n{text}\n\nSummary:"
    )
    translate_prompt = PromptTemplate.from_template(
        "Translate the following text to French.\n\nText:\n{text}\n\nTranslation:"
    )

    summarise_chain = summarise_prompt | llm | StrOutputParser()
    translate_chain = translate_prompt | llm | StrOutputParser()

    return RunnableParallel(
        summary=summarise_chain,
        translation=translate_chain,
    )


def build_sentiment_chain(llm):
    """
    Build a sentiment analysis chain that returns JSON-formatted output.

    Args:
        llm: A LangChain-compatible LLM instance.

    Returns:
        A runnable chain that accepts a ``text`` key and returns a dict
        with ``sentiment`` (positive/negative/neutral) and ``confidence``
        (0.0–1.0) keys.
    """
    prompt = PromptTemplate.from_template(
        "Analyse the sentiment of the following text. "
        'Return a JSON object with keys "sentiment" (positive/negative/neutral) '
        'and "confidence" (a float between 0 and 1).\n\n'
        "Text:\n{text}\n\nJSON:"
    )
    return prompt | llm | JsonOutputParser()
