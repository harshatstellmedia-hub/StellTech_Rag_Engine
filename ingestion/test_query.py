import os
from llama_index.core import VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.lancedb import LanceDBVectorStore

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_URI = os.path.join(BASE_DIR, "lancedb_store")

def main():
    # 1. Setup local embedding model (must match the one used during ingestion)
    print("Loading local embedding model (BAAI/bge-small-en-v1.5)...")
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

    # 2. Connect to the existing LanceDB table
    print(f"Connecting to LanceDB at {DB_URI}...")
    vector_store = LanceDBVectorStore(
        uri=DB_URI, 
        table_name="stelltech_docs"
    )
    
    # 3. Load the index from the vector store
    # We pass the embed_model so it knows how to embed our test query
    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        embed_model=embed_model
    )

    # 4. Setup the retriever to return top 3 similar chunks
    # We just want retrieval, not generating an LLM response yet
    retriever = index.as_retriever(similarity_top_k=3)

    query = "What is Stelltech's relationship to Stellmedia?"
    print(f"\nRunning Query: '{query}'\n")
    
    # 5. Execute retrieval
    nodes = retriever.retrieve(query)

    print("=== TOP 3 RETRIEVED CHUNKS ===")
    for i, node in enumerate(nodes, 1):
        print(f"\n--- Result {i} (Similarity Score: {node.score:.4f}) ---")
        # node.get_content() returns the text chunk that matched
        print(node.get_content().strip())
        print("-" * 50)

if __name__ == "__main__":
    main()
