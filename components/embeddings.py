"""
Embedding Model Module

This module provides a wrapper around sentence-transformers for generating
text embeddings. It handles model loading, caching, and batch processing.
"""
import numpy as np
from typing import List, Union, Optional
from sentence_transformers import SentenceTransformer
import torch

import sys
sys.path.append("..")
from config import EMBEDDING_CONFIG


class EmbeddingModel:
    """
    Wrapper class for sentence-transformers embedding models.
    
    Provides methods for encoding text into dense vector embeddings
    suitable for semantic search and retrieval.
    """
    
    _instance = None
    _model = None
    
    def __new__(cls, model_name: Optional[str] = None):
        """Singleton pattern to avoid reloading the model."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self, model_name: Optional[str] = None):
        """
        Initialize the embedding model.
        
        Args:
            model_name: Name of the sentence-transformer model to use.
                       Defaults to config setting.
        """
        if self._model is not None:
            return
            
        self.model_name = model_name or EMBEDDING_CONFIG["model_name"]
        self.device = EMBEDDING_CONFIG.get("device", "cpu")
        
        # Check for GPU availability
        if self.device == "cuda" and not torch.cuda.is_available():
            print("CUDA not available, falling back to CPU")
            self.device = "cpu"
        
        print(f"Loading embedding model: {self.model_name}")
        self._model = SentenceTransformer(self.model_name, device=self.device)
        self.embedding_dimension = self._model.get_sentence_embedding_dimension()
        print(f"Model loaded. Embedding dimension: {self.embedding_dimension}")
    
    def encode(
        self,
        texts: Union[str, List[str]],
        batch_size: int = 32,
        show_progress: bool = True,
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Encode text(s) into embeddings.
        
        Args:
            texts: Single text string or list of texts to encode.
            batch_size: Number of texts to process at once.
            show_progress: Whether to show progress bar.
            normalize: Whether to normalize embeddings to unit length.
        
        Returns:
            numpy array of embeddings with shape (n_texts, embedding_dim)
        """
        if isinstance(texts, str):
            texts = [texts]
        
        embeddings = self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=normalize,
            convert_to_numpy=True,
        )
        
        return embeddings
    
    def encode_query(self, query: str) -> np.ndarray:
        """
        Encode a single query for retrieval.
        
        Args:
            query: The query text to encode.
        
        Returns:
            numpy array with shape (embedding_dim,)
        """
        return self.encode(query, show_progress=False, normalize=True)[0]
    
    def encode_documents(
        self,
        documents: List[str],
        batch_size: int = 32,
    ) -> np.ndarray:
        """
        Encode a batch of documents for storage.
        
        Args:
            documents: List of document texts to encode.
            batch_size: Processing batch size.
        
        Returns:
            numpy array with shape (n_documents, embedding_dim)
        """
        return self.encode(documents, batch_size=batch_size, normalize=True)
    
    def similarity(
        self,
        query_embedding: np.ndarray,
        document_embeddings: np.ndarray,
    ) -> np.ndarray:
        """
        Compute cosine similarity between query and documents.
        
        Args:
            query_embedding: Single query embedding (embedding_dim,)
            document_embeddings: Document embeddings (n_docs, embedding_dim)
        
        Returns:
            Similarity scores array (n_docs,)
        """
        # Normalized embeddings, so dot product = cosine similarity
        return np.dot(document_embeddings, query_embedding)
    
    def get_model_info(self) -> dict:
        """Return information about the loaded model."""
        return {
            "model_name": self.model_name,
            "embedding_dimension": self.embedding_dimension,
            "device": self.device,
            "max_sequence_length": self._model.max_seq_length,
        }
    
    @classmethod
    def reset(cls):
        """Reset the singleton instance (useful for testing)."""
        cls._instance = None
        cls._model = None
