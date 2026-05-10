# query.py

from langchain_chroma import Chroma

from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from langchain_ollama import ChatOllama
from langchain_ollama import OllamaEmbeddings


# ----------------------------------------
# LOAD EMBEDDING MODEL
# ----------------------------------------

print("Loading embedding model...")

embedding = OllamaEmbeddings(
    model="nomic-embed-text"
)

print("Embedding model loaded")


# ----------------------------------------
# LOAD EXISTING CHROMA DB
# ----------------------------------------

print("Loading Chroma DB...")

vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embedding
)

print("Chroma DB loaded")


# ----------------------------------------
# CREATE RETRIEVER
# ----------------------------------------

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

print("Retriever ready")


# ----------------------------------------
# PROMPT TEMPLATE
# ----------------------------------------

prompt = ChatPromptTemplate.from_template("""
Answer the question using the context below.

Context:
{context}

Question:
{question}

Answer:
""")


# ----------------------------------------
# LOCAL LLM
# ----------------------------------------

print("Loading local LLM...")

llm = ChatOllama(
    model="qwen3",
    temperature=0
)

print("LLM loaded")


# ----------------------------------------
# FORMAT DOCS
# ----------------------------------------

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


# ----------------------------------------
# CREATE RAG CHAIN
# ----------------------------------------

rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)


# ----------------------------------------
# INTERACTIVE LOOP
# ----------------------------------------

print("\nRAG system ready. Type 'exit' to quit.\n")

while True:

    question = input("Question: ")

    if question.lower() == "exit":
        break

    print("\nThinking...\n")

    response = rag_chain.invoke(question)

    print("Answer:\n")
    print(response)
    print("\n" + "=" * 50 + "\n")