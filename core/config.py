import os

# Ollama config
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://192.168.80.54:11434")
EMBEDDING_MODEL = "bge-large:latest"
RERANKER_MODEL = "qllama/bge-reranker-large:latest"
GENERATION_MODEL = "qwen2.5:32b-instruct" # You can switch to llama3.1:8b if needed

# Qdrant config
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "legal_db"

# Hybrid search weight
DENSE_WEIGHT = 0.7
SPARSE_WEIGHT = 0.3
TOP_K_RETRIEVE = 20 # number of chunks to fetch before reranking
TOP_K_RERANK = 5 # number of chunks to keep after reranking
