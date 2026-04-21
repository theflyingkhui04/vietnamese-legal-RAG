import sys
import os
import json
from tqdm import tqdm
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
from langchain_community.embeddings import OllamaEmbeddings
from fastembed import SparseTextEmbedding

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.config import OLLAMA_BASE_URL, EMBEDDING_MODEL, QDRANT_URL, COLLECTION_NAME

def get_dense_embeddings():
    return OllamaEmbeddings(
        base_url=OLLAMA_BASE_URL.replace("/api", ""), # Langchain automatically appends API path
        model=EMBEDDING_MODEL
    )

def get_sparse_embeddings():
    # Use FastEmbed's BM25/Splade for sparse vectors
    return SparseTextEmbedding(model_name="Qdrant/bm25")

def init_qdrant_collection(client: QdrantClient):
    if not client.collection_exists(COLLECTION_NAME):
        # We configure hybrid search: a dense vector and a sparse vector
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={"dense": VectorParams(size=1024, distance=Distance.COSINE)},
            sparse_vectors_config={
                "sparse": {} # Sparse vector params
            }
        )
        print(f"Created collection {COLLECTION_NAME}")

def index_data(file_path):
    client = QdrantClient(url=QDRANT_URL)
    init_qdrant_collection(client)
    
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    dense_embedder = get_dense_embeddings()
    sparse_embedder = get_sparse_embeddings()
    
    print(f"Loaded {len(data)} chunks. Starting indexing...")
    
    batch_size = 50
    for i in tqdm(range(0, len(data), batch_size)):
        try:
            batch = data[i:i+batch_size]
            contents = [item["content"] for item in batch]
            metadatas = [item["metadata"] for item in batch]
            ids = list(range(i+1, i+1+len(batch)))
            
            # Compute dense
            dense_vectors = dense_embedder.embed_documents(contents)
            
            # Compute sparse
            sparse_generator = sparse_embedder.embed(contents)
            sparse_vectors = []
            for sparse_vec in sparse_generator:
                sparse_vectors.append({
                    "indices": sparse_vec.indices.tolist(),
                    "values": sparse_vec.values.tolist()
                })
                
            points = []
            for j in range(len(batch)):
                points.append({
                    "id": ids[j],
                    "payload": {"page_content": contents[j], "metadata": metadatas[j]},
                    "vector": {
                        "dense": dense_vectors[j],
                        "sparse": sparse_vectors[j]
                    }
                })
                
            client.upsert(
                collection_name=COLLECTION_NAME,
                points=points
            )
        except Exception as e:
            print(f"Error on batch {i}: {e}")
            break

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.dirname(__file__))
    data_path = os.path.join(current_dir, "data", "all_chunks.json")
    index_data(data_path)
    print("Indexing completed!")
