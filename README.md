# Langchain

A collection of GenAI application patterns built with [LangChain](https://python.langchain.com/) and [HuggingFace](https://huggingface.co/).

## Features

- **LLM pipelines** – run HuggingFace models locally or via the HuggingFace Inference API.
- **RAG pipeline** – Retrieval-Augmented Generation using HuggingFace embeddings and FAISS.
- **Custom chains** – summarisation, translation, parallel execution, and sentiment analysis chains.

## Project structure

```
.
├── requirements.txt          # Python dependencies
├── src/
│   ├── __init__.py
│   ├── llm_pipeline.py       # Local and endpoint LLM builders
│   ├── rag_pipeline.py       # Embeddings, vector store, and RAG chain
│   └── custom_chain.py       # Summarisation, translation, and more
├── examples/
│   ├── basic_llm.py          # Basic LLM chain example
│   ├── rag_example.py        # RAG pipeline example
│   └── custom_chains.py      # Custom chain examples
└── tests/
    ├── test_llm_pipeline.py
    ├── test_rag_pipeline.py
    └── test_custom_chain.py
```

## Setup

### Prerequisites

- Python 3.10+

### Install dependencies

```bash
pip install -r requirements.txt
```

### Environment variables (optional)

Create a `.env` file in the project root for the HuggingFace Inference API:

```
HUGGINGFACEHUB_API_TOKEN=your_token_here
```

## Usage

### Local LLM pipeline

```python
from src.llm_pipeline import build_local_llm_pipeline, build_llm_chain

llm = build_local_llm_pipeline(model_name="gpt2", max_new_tokens=100)
chain = build_llm_chain(llm)
response = chain.invoke({"question": "What is machine learning?"})
print(response)
```

### HuggingFace Inference Endpoint

```python
import os
from src.llm_pipeline import build_endpoint_llm, build_llm_chain

llm = build_endpoint_llm(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    huggingfacehub_api_token=os.environ["HUGGINGFACEHUB_API_TOKEN"],
)
chain = build_llm_chain(llm)
response = chain.invoke({"question": "Explain transformers in one sentence."})
print(response)
```

### RAG pipeline

```python
from langchain_core.documents import Document
from src.rag_pipeline import build_embeddings, build_vectorstore, build_rag_chain
from src.llm_pipeline import build_local_llm_pipeline

docs = [
    Document(page_content="LangChain simplifies LLM application development."),
    Document(page_content="HuggingFace hosts thousands of pre-trained models."),
]

embeddings = build_embeddings()
vectorstore = build_vectorstore(docs, embeddings)
llm = build_local_llm_pipeline(model_name="gpt2")
chain = build_rag_chain(vectorstore, llm)
print(chain.invoke("What is LangChain?"))
```

### Custom chains

```python
from src.llm_pipeline import build_local_llm_pipeline
from src.custom_chain import build_summarisation_chain, build_translation_chain

llm = build_local_llm_pipeline(model_name="gpt2")

# Summarise
summarise = build_summarisation_chain(llm)
print(summarise.invoke({"text": "Long text to summarise..."}))

# Translate
translate = build_translation_chain(llm, target_language="French")
print(translate.invoke({"text": "Hello, world!"}))
```

## Examples

Run the ready-made example scripts from the project root:

```bash
# Basic LLM
python examples/basic_llm.py

# RAG pipeline
python examples/rag_example.py

# Custom chains
python examples/custom_chains.py
```

## Tests

```bash
python -m pytest tests/ -v
```
