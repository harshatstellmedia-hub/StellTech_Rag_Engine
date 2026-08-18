import os
import time
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.lancedb import LanceDBVectorStore

# Get the absolute path to the data folder so the script runs from anywhere
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_URI = os.path.join(BASE_DIR, "lancedb_store")

def main():
    start_time = time.time()
    
    # 1. Load Documents
    print(f"Loading markdown files from {DATA_DIR}...")
    # SimpleDirectoryReader automatically loads all supported files (like .md) in the directory
    reader = SimpleDirectoryReader(input_dir=DATA_DIR, required_exts=[".md"])
    documents = reader.load_data()
    print(f"Loaded {len(documents)} files.")

    # 2. Configure Node Parser (Chunking)
    print("Configuring text chunker...")
    # SentenceSplitter uses tokens (not characters).
    # chunk_size=300 tokens (~1200 chars) keeps headings + their full description together
    # in one chunk, preventing the LLM from receiving half-thoughts.
    # chunk_overlap=30 ensures context at boundaries is not lost between adjacent chunks.
    node_parser = SentenceSplitter(chunk_size=300, chunk_overlap=30)

    # 3. Setup Embedding Model
    print("Loading local embedding model (BAAI/bge-small-en-v1.5)...")
    # This downloads and runs the embedding model locally, no API calls needed
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

    # 4. Setup LanceDB Vector Store
    print(f"Connecting to LanceDB at {DB_URI}...")
    # mode="overwrite" ensures the table is recreated idempotently each time this script runs
    vector_store = LanceDBVectorStore(
        uri=DB_URI, 
        table_name="stelltech_docs", 
        mode="overwrite"
    )
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # 5. Process and Index
    print("Chunking documents, computing embeddings, and storing in LanceDB...")
    # VectorStoreIndex takes our raw docs, chunks them, embeds them, and saves to our DB
    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        embed_model=embed_model,
        transformations=[node_parser]
    )
    
    # Calculate summary stats
    # A 'node' in LlamaIndex terminology is a text chunk
    nodes = node_parser.get_nodes_from_documents(documents)
    end_time = time.time()
    
    print("\n=== INGESTION SUMMARY ===")
    print(f"Files Processed: {len(documents)}")
    print(f"Chunks Created:  {len(nodes)}")
    print(f"Time Taken:      {end_time - start_time:.2f} seconds")
    print("=========================\n")

if __name__ == "__main__":
    main()
