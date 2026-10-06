from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load the document locally
loader = TextLoader("test_doc.txt")
docs = loader.load()

# Experiment with smaller chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=50,
    length_function=len,
    separators=["\n\n", "\n", " ", ""]
)

# Split document into chunks
chunks = text_splitter.split_documents(docs)

print("\n" + "=" * 70)
print("CHUNK INSPECTION")
print("=" * 70)

print(f"\nTotal chunks: {len(chunks)}")

for i, chunk in enumerate(chunks, 1):
    print("\n" + "=" * 70)
    print(f"CHUNK {i}")
    print(f"Length: {len(chunk.page_content)} characters")
    print("=" * 70)
    print(chunk.page_content)