# RAG System with LangChain, OpenAI and ChromaDB

A Retrieval-Augmented Generation (RAG) system built in Python using LangChain, OpenAI embeddings and ChromaDB.

The project demonstrates how external documents can be loaded, split into chunks, converted into embeddings, stored in a vector database and retrieved using semantic similarity. Relevant information is then provided to a large language model to generate a grounded response.

## How It Works

The RAG pipeline follows these stages:

1. Load a document
2. Split the document into smaller chunks
3. Convert the chunks into embeddings
4. Store the embeddings in ChromaDB
5. Convert the user's question into an embedding
6. Retrieve the most relevant document chunks
7. Add the retrieved information to a structured prompt
8. Generate an answer using an OpenAI language model

## Project Structure

- `indexing_pipeline_script.py` - Loads, chunks, embeds and stores documents in ChromaDB
- `rag_script.py` - Retrieves relevant chunks and generates answers using an LLM
- `inspect_chunks.py` - Allows chunking behaviour to be inspected locally without making API calls
- `test_doc.txt` - Example knowledge base used to test the RAG system
- `requirements.txt` - Python dependencies
- `.gitignore` - Prevents sensitive and unnecessary files from being committed

## Chunking Experiment

During development, different chunking strategies were tested.

The initial configuration used:

- Chunk size: 1000 characters
- Chunk overlap: 200 characters

This created only 5 chunks from the test document and caused several unrelated topics to be represented within the same chunks.

The configuration was changed to:

- Chunk size: 400 characters
- Chunk overlap: 50 characters

This created 15 more focused chunks and improved retrieval of specific information.

For example, a query asking about a "green AI assistant" successfully retrieved the relevant information about the Orion AI Assistant, allowing the generation model to produce the correct grounded answer.

## Technologies Used

- Python
- LangChain
- OpenAI API
- OpenAI Embeddings
- ChromaDB
- Vector Embeddings
- Semantic Search
- Retrieval-Augmented Generation (RAG)

## Setup

Clone the repository and install the dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file in the project directory:

```text
OPENAI_API_KEY=your_openai_api_key
OPENAI_CHAT_MODEL=gpt-4.1-mini
```

The `.env` file is excluded from Git and should never be committed to the repository. Choose a chat model available to your API account. Embedding and generation calls can incur charges; the local chunk inspection script does not use the API.

## Running the Project

First, build the vector database:

```bash
python indexing_pipeline_script.py
```

The indexing script accepts an optional document path (TXT, PDF or Markdown). It skips chunks with matching deterministic IDs on subsequent runs; optional similarity-search tests can be enabled with `--test-queries`. Existing indexes created by older versions may contain duplicate IDs, and changed documents can leave old chunks behind. To obtain a clean index, back up or rename the local `chroma_db/` directory and rebuild deliberately (this incurs new embedding charges).

Then run the RAG query system:

```bash
python rag_script.py
```

To inspect how the document is being split into chunks without making OpenAI API calls:

```bash
python inspect_chunks.py
```

## Example

Example question:

```text
Tell me about the green AI assistant
```

The system retrieves the relevant document chunk containing information about Orion and uses that context to generate a grounded answer.

## What I Learned

This project demonstrates the core components of a Retrieval-Augmented Generation system, including document loading, chunking, embeddings, vector databases, semantic search, retrieval, prompt construction and LLM-based generation.

It also demonstrates how chunk size and chunk overlap can affect retrieval quality and why testing retrieval behaviour is an important part of building a RAG system.