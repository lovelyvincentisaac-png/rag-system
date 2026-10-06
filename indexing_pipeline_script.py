# Imports
import os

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


def run_rag_pipeline(file_path):

    # STEP 1: Load documents
    print(f"\n[1/4] Loading document: {file_path}")

    if file_path.endswith(".pdf"):
        loader = PyPDFLoader(file_path)

    elif file_path.endswith(".txt"):
        loader = TextLoader(file_path)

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

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )

    print(f"✅ Vector store created with {len(chunks)} chunks")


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

    file_path = "test_doc.txt"

    vectorstore = run_rag_pipeline(file_path)