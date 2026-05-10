# Local RAG Pipeline using LangChain + Qwen + Ollama

A fully local Retrieval-Augmented Generation (RAG) pipeline built using:

- LangChain
- Ollama
- Qwen3
- ChromaDB
- Local embeddings

This project demonstrates how to build a private AI knowledge retrieval system without relying on OpenAI APIs.

---

# What is RAG?

RAG (Retrieval-Augmented Generation) is an architecture where:

1. Relevant information is retrieved from external documents
2. Retrieved context is injected into the LLM prompt
3. The LLM generates an answer grounded in that context

Instead of depending only on the model's pretrained knowledge, RAG allows the model to answer questions using custom/private data.

<img width="1536" height="1024" alt="ChatGPT Image May 10, 2026, 11_18_38 AM" src="https://github.com/user-attachments/assets/f7b1b3f9-a4fc-4571-bf93-c7ab96c90f2b" />

---

# Why RAG?

LLMs have limitations:

- Hallucinations
- Limited knowledge cutoff
- No access to private/internal data
- Expensive retraining

RAG solves this by:
- keeping knowledge external
- retrieving only relevant information
- injecting context dynamically

This architecture is widely used in:
- enterprise AI assistants
- internal copilots
- document Q&A systems
- AI search engines
- support systems

---

# Project Architecture

```text
Website / Documents
        ↓
Document Loader
        ↓
Chunking
        ↓
Embedding Model
        ↓
Vector Database (Chroma)
        ↓
Retriever
        ↓
Prompt Construction
        ↓
Qwen3 LLM
        ↓
Final Answer
```

---

# Why We Split Into Two Files

The project is separated into:

- `ingest.py`
- `query.py`

## ingest.py

Responsible for:
- loading documents
- splitting into chunks
- generating embeddings
- storing vectors in ChromaDB

This is called the **indexing pipeline**.

This step is computationally expensive because embeddings are generated for every chunk.

It should usually run:
- once
- offline
- during indexing time

---

## query.py

Responsible for:
- loading existing vector DB
- retrieving relevant chunks
- sending context to the LLM
- generating answers

This is called the **inference pipeline**.

Separating ingestion and querying is a common production architecture in real-world RAG systems.

---

# Why Chunking is Required

LLMs cannot efficiently process huge documents directly.

So documents are split into smaller chunks.

We use:

```python
RecursiveCharacterTextSplitter
```

Benefits:
- manageable context size
- better retrieval accuracy
- reduced token usage
- improved semantic matching

---

# Why We Use Embeddings

Embeddings convert text into vectors.

Example:

```text
"OpenAI develops AI models"
↓
[0.231, -0.992, 0.442, ...]
```

These vectors help perform semantic similarity search.

This allows retrieval based on:
- meaning
instead of
- exact keyword matching

---

# Why We Use `nomic-embed-text`

We use:

```python
OllamaEmbeddings(model="nomic-embed-text")
```

instead of using the chat model itself for embeddings.

Reason:
- embedding models are optimized for semantic search
- chat models are optimized for text generation

Using dedicated embedding models improves retrieval quality significantly.

---

# Why We Use ChromaDB

ChromaDB is used as a vector database.

Purpose:
- store embeddings
- perform similarity search
- retrieve relevant chunks quickly

Without a vector database, semantic retrieval becomes inefficient.

---

# Why We Persist the Database

We use:

```python
persist_directory="./chroma_db"
```

This avoids regenerating embeddings every execution.

Benefits:
- faster startup
- reduced compute cost
- production-style architecture

---

# Why We Use Local Models

This project uses:

- Ollama
- Qwen3
- local embeddings

instead of cloud APIs like OpenAI.

Benefits:
- privacy
- no API cost
- offline usage
- full control
- local experimentation

This is useful for:
- enterprise AI
- internal documents
- secure environments

---

# Why Retrieval Matters

In RAG systems:

retrieval quality is often more important than model size.

If retrieval returns:
- wrong chunks
- irrelevant context

even strong LLMs may produce poor answers.

This is why:
- chunking
- embeddings
- retrieval strategies

are critical parts of RAG engineering.

---

# Current Features

- Fully local RAG pipeline
- Ollama integration
- Qwen3 local inference
- Chroma vector database
- Semantic retrieval
- Persistent vector storage
- Custom prompt templates

---

# Future Improvements

Possible next steps:

- PDF ingestion
- Metadata filtering
- Hybrid search
- Reranking models
- Conversational memory
- Streaming responses
- Agentic RAG
- Multi-query retrieval
- Tool calling
- MCP integration

---

# Installation

## 1. Install Ollama

https://ollama.com

---

## 2. Pull Models

```bash
ollama pull qwen3
ollama pull nomic-embed-text
```

---

## 3. Start Ollama

```bash
ollama serve
```

---

## 4. Install Python Dependencies

```bash
pip install -r requirements.txt
```

---

# requirements.txt

```text
langchain
langchain-community
langchain-core
langchain-ollama
langchain-text-splitters
langchain-chroma
beautifulsoup4
lxml
```

---

# Run the Project

## Step 1 — Index Documents

```bash
python ingest.py
```

---

## Step 2 — Start Querying

```bash
python query.py
```

---

# Example Questions

```text
Does Microsoft plan anything alternative to OpenAI?

Who founded OpenAI?

What products are associated with OpenAI?
```

---

# Technologies Used

- LangChain
- Ollama
- Qwen3
- ChromaDB
- Python
- RAG Architecture

---

# Learning Goals

This project was created to understand:

- RAG architecture
- local LLM inference
- embeddings
- vector databases
- semantic retrieval
- context engineering
- AI systems engineering

---

# References

- [LangChain Official Website](https://www.langchain.com?utm_source=chatgpt.com)
- [Ollama Official Website](https://ollama.com?utm_source=chatgpt.com)
- [Qwen GitHub Repository](https://github.com/QwenLM/Qwen?utm_source=chatgpt.com)
- [RAG Web UI Example](https://github.com/rag-web-ui/rag-web-ui?utm_source=chatgpt.com)
