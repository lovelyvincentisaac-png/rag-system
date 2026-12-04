# Imports
import os
import hashlib
import argparse
from pathlib import Path

from dotenv import load_dotenv

from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    UnstructuredMarkdownLoader
)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma


# Load environment variables from .env
load_dotenv()


def run_rag_pipeline(file_path, test_queries=False):

    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("Set OPENAI_API_KEY in your .env file first.")
    if not Path(file_path).is_file():
        raise FileNotFoundError(file_path)

    # STEP 1: Load documents
    print(f"\n[1/4] Loading document: {file_path}")

    if file_path.endswith(".pdf"):
        loader = PyPDFLoader(file_path)

    elif file_path.endswith(".txt"):
        loader = TextLoader(file_path, encoding="utf-8")

    elif file_path.endswith(".md"):
        loader = UnstructuredMarkdownLoader(file_path)

    else:
        raise ValueError(f"Unsupported file type: {file_path}")

    docs = loader.load()

    print(f"✅ Loaded {len(docs)} document(s)")


    # STEP 2: Chunk documents
    print(f"\n[2/4] Chunking documents")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=50,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = text_splitter.split_documents(docs)

    if not chunks:
        raise ValueError("No text chunks were extracted from the document.")
    print(f"✅ Created {len(chunks)} chunks")


    # STEP 3: Initialize embeddings
    print(f"\n[3/4] Initializing embedding model")

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )

    print(f"✅ Embedding model ready")


    # STEP 4: Create vector store
    print(f"\n[4/4] Creating vector store")

    vectorstore = Chroma(embedding_function=embeddings, persist_directory="./chroma_db")
    ids = [hashlib.sha256(f"{Path(file_path).resolve()}:{i}:{chunk.page_content}".encode()).hexdigest()
           for i, chunk in enumerate(chunks)]
    existing = set(vectorstore.get(ids=ids)["ids"])
    missing = [(chunk, key) for chunk, key in zip(chunks, ids) if key not in existing]
    if missing:
        vectorstore.add_documents([chunk for chunk, _ in missing], ids=[key for _, key in missing])
    print(f"Added {len(missing)} new chunks; skipped {len(existing)} existing chunks.")

    print(f"✅ Vector store created with {len(chunks)} chunks")


    if not test_queries:
        return vectorstore

    # STEP 5: Test first query
    print(f"\n[TEST] Testing similarity search")

    query = "What is this document about?"

    results = vectorstore.similarity_search(
        query,
        k=3
    )

    print(f"✅ Query: '{query}'")
    print(f"✅ Found {len(results)} relevant chunks")

    for i, result in enumerate(results, 1):
        print(f"\nResult {i}:")
        print(f"{result.page_content[:150]}...")


    # STEP 6: Test green AI assistant query
    query = "Tell me about the green AI assistant"

    results = vectorstore.similarity_search(
        query,
        k=3
    )

    print(f"\nQuery: '{query}'")

    for i, result in enumerate(results, 1):
        print(f"\nResult {i}:")
        print(result.page_content)


    return vectorstore


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Index a document for RAG.")
    parser.add_argument("file", nargs="?", default="test_doc.txt")
    parser.add_argument("--test-queries", action="store_true", help="Run optional paid similarity searches")
    args = parser.parse_args()
    vectorstore = run_rag_pipeline(args.file, test_queries=args.test_queries)