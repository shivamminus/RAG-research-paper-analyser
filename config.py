"""
Configuration settings for the RAG Research Paper Analyzer.
"""
import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
CHROMA_DIR = DATA_DIR / "chroma_db"

# Create directories if they don't exist
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

# Embedding Model Configuration
EMBEDDING_CONFIG = {
    "model_name": "all-MiniLM-L6-v2",  # Fast and efficient
    # Alternative models:
    # "model_name": "all-mpnet-base-v2",  # Higher quality
    # "model_name": "multi-qa-MiniLM-L6-cos-v1",  # Optimized for QA
    "device": "cpu",  # Use "cuda" if GPU available
}

# Document Processing Configuration
DOCUMENT_CONFIG = {
    "chunk_size": 500,  # Characters per chunk
    "chunk_overlap": 50,  # Overlap between chunks
    "min_chunk_length": 50,  # Minimum chunk length to keep
}

# Vector Database Configuration
VECTOR_DB_CONFIG = {
    "collection_name": "research_papers",
    "persist_directory": str(CHROMA_DIR),
    "distance_metric": "cosine",  # cosine, l2, or ip (inner product)
}

# LLM Configuration (Ollama)
LLM_CONFIG = {
    "model": "llama3.2",  # Default model
    "base_url": "http://localhost:11434",  # Ollama server URL
    "temperature": 0.7,
    "max_tokens": 2048,
    "context_window": 4096,  # Model's context window size
}

# Alternative LLM models you can use with Ollama:
# - "llama3.2" (default, good balance)
# - "llama3.2:1b" (faster, smaller)
# - "mistral" (great for reasoning)
# - "phi3" (Microsoft's efficient model)
# - "gemma2" (Google's model)

# RAG Configuration
RAG_CONFIG = {
    "num_results": 5,  # Number of chunks to retrieve
    "similarity_threshold": 0.3,  # Minimum similarity score
    "rerank": False,  # Enable reranking (slower but better)
}

# Visualization Configuration
VISUALIZATION_CONFIG = {
    "default_method": "UMAP",  # UMAP or t-SNE
    "umap_n_neighbors": 15,
    "umap_min_dist": 0.1,
    "tsne_perplexity": 30,
    "point_size": 8,
    "colorscale": "Viridis",
}

# System Prompts
SYSTEM_PROMPTS = {
    "default": """You are a helpful research assistant analyzing academic papers. 
Your role is to:
1. Answer questions based on the provided context from research papers
2. Cite specific sections when relevant
3. Acknowledge when information is not available in the context
4. Provide clear, academic-style responses

Always base your answers on the provided context. If the context doesn't contain 
enough information to answer the question, say so clearly.""",
    
    "summarize": """You are a research paper summarizer. Provide concise, 
accurate summaries of the given text, highlighting key findings, 
methodology, and conclusions.""",
    
    "explain": """You are an expert at explaining complex research concepts. 
Break down technical terms and provide clear explanations suitable for 
a general academic audience.""",
}
