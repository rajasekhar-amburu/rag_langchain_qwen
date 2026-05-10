# ingest.py

from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings


# ----------------------------------------
# LOAD DOCUMENTS
# ----------------------------------------

print("Loading documents...")

loader = WebBaseLoader(
    web_paths=["https://en.wikipedia.org/wiki/OpenAI"]
)

docs = loader.load()

print(f"Loaded {len(docs)} documents")


# ----------------------------------------
# SPLIT DOCUMENTS
# ----------------------------------------

print("Splitting documents...")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

splits = text_splitter.split_documents(docs)

print(f"Created {len(splits)} chunks")


# ----------------------------------------
# EMBEDDING MODEL
# ----------------------------------------

print("Loading embedding model...")

embedding = OllamaEmbeddings(
    model="nomic-embed-text"
)

print("Embedding model loaded")


# ----------------------------------------
# CREATE & PERSIST VECTOR DB
# ----------------------------------------

print("Creating Chroma DB...")

vectorstore = Chroma.from_documents(
    documents=splits,
    embedding=embedding,
    persist_directory="./chroma_db"
)

print("Chroma DB created and persisted")