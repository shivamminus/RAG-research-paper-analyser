"""
Vector Store Module

This module provides a wrapper around ChromaDB for storing and retrieving
document embeddings. It handles collection management, document storage,
and similarity search.
"""
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Optional, Any, Tuple
import numpy as np
from pathlib import Path
import uuid
import json

import sys
sys.path.append("..")
from config import VECTOR_DB_CONFIG, RAG_CONFIG


class VectorStore:
    """
    Wrapper class for ChromaDB vector database.
    
    Provides methods for storing document chunks with embeddings
    and retrieving the most similar chunks for a given query.
    """
    
    def __init__(
        self,
        collection_name: Optional[str] = None,
        persist_directory: Optional[str] = None,
    ):
        """
        Initialize the vector store.
        
        Args:
            collection_name: Name of the ChromaDB collection.
            persist_directory: Directory for persistent storage.
        """
        self.collection_name = collection_name or VECTOR_DB_CONFIG["collection_name"]
        self.persist_directory = persist_directory or VECTOR_DB_CONFIG["persist_directory"]
        
        # Initialize ChromaDB client with persistence
        self.client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True,
            )
        )
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": VECTOR_DB_CONFIG.get("distance_metric", "cosine")}
        )
        
        print(f"Vector store initialized. Collection: {self.collection_name}")
        print(f"Documents in collection: {self.collection.count()}")
    
    def add_documents(
        self,
        documents: List[str],
        embeddings: np.ndarray,
        metadatas: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None,
    ) -> List[str]:
        """
        Add documents with their embeddings to the vector store.
        
        Args:
            documents: List of document text chunks.
            embeddings: Numpy array of embeddings (n_docs, embedding_dim).
            metadatas: Optional list of metadata dicts for each document.
            ids: Optional list of unique IDs for each document.
        
        Returns:
            List of document IDs that were added.
        """
        n_docs = len(documents)
        
        # Generate IDs if not provided
        if ids is None:
            ids = [str(uuid.uuid4()) for _ in range(n_docs)]
        
        # Create default metadata if not provided
        if metadatas is None:
            metadatas = [{"chunk_index": i} for i in range(n_docs)]
        
        # Ensure metadatas are JSON serializable
        cleaned_metadatas = []
        for meta in metadatas:
            cleaned_meta = {}
            for k, v in meta.items():
                if isinstance(v, (str, int, float, bool)):
                    cleaned_meta[k] = v
                else:
                    cleaned_meta[k] = str(v)
            cleaned_metadatas.append(cleaned_meta)
        
        # Convert embeddings to list format for ChromaDB
        embeddings_list = embeddings.tolist()
        
        # Add to collection
        self.collection.add(
            documents=documents,
            embeddings=embeddings_list,
            metadatas=cleaned_metadatas,
            ids=ids,
        )
        
        print(f"Added {n_docs} documents to collection")
        return ids
    
    def query(
        self,
        query_embedding: np.ndarray,
        n_results: Optional[int] = None,
        where: Optional[Dict[str, Any]] = None,
        where_document: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Query the vector store for similar documents.
        
        Args:
            query_embedding: Query embedding vector.
            n_results: Number of results to return.
            where: Optional metadata filter.
            where_document: Optional document content filter.
        
        Returns:
            Dictionary containing ids, documents, distances, and metadatas.
        """
        n_results = n_results or RAG_CONFIG["num_results"]
        
        # Ensure we don't request more results than available
        n_results = min(n_results, self.collection.count())
        
        if n_results == 0:
            return {
                "ids": [[]],
                "documents": [[]],
                "distances": [[]],
                "metadatas": [[]],
            }
        
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=n_results,
            where=where,
            where_document=where_document,
            include=["documents", "metadatas", "distances", "embeddings"],
        )
        
        return results
    
    def search(
        self,
        query_embedding: np.ndarray,
        n_results: Optional[int] = None,
        threshold: Optional[float] = None,
    ) -> List[Tuple[str, Dict[str, Any], float]]:
        """
        Search for similar documents with optional threshold filtering.
        
        Args:
            query_embedding: Query embedding vector.
            n_results: Maximum number of results.
            threshold: Minimum similarity threshold (0-1 for cosine).
        
        Returns:
            List of tuples (document, metadata, similarity_score).
        """
        threshold = threshold or RAG_CONFIG.get("similarity_threshold", 0.0)
        
        results = self.query(query_embedding, n_results)
        
        output = []
        if results["documents"] and results["documents"][0]:
            for i, (doc, meta, dist) in enumerate(zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            )):
                # Convert distance to similarity (for cosine distance)
                similarity = 1 - dist
                if similarity >= threshold:
                    output.append((doc, meta, similarity))
        
        return output
    
    def get_all_documents(self) -> Dict[str, Any]:
        """
        Retrieve all documents from the collection.
        
        Returns:
            Dictionary containing all documents, embeddings, and metadata.
        """
        if self.collection.count() == 0:
            return {
                "ids": [],
                "documents": [],
                "embeddings": [],
                "metadatas": [],
            }
        
        return self.collection.get(
            include=["documents", "metadatas", "embeddings"]
        )
    
    def get_document_by_id(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """Get a specific document by ID."""
        result = self.collection.get(
            ids=[doc_id],
            include=["documents", "metadatas", "embeddings"]
        )
        if result["documents"]:
            return {
                "id": doc_id,
                "document": result["documents"][0],
                "metadata": result["metadatas"][0] if result["metadatas"] else {},
                "embedding": result["embeddings"][0] if result["embeddings"] else None,
            }
        return None
    
    def delete_documents(self, ids: List[str]) -> None:
        """Delete documents by ID."""
        self.collection.delete(ids=ids)
        print(f"Deleted {len(ids)} documents")
    
    def delete_by_metadata(self, where: Dict[str, Any]) -> None:
        """Delete documents matching metadata filter."""
        # Get matching IDs first
        results = self.collection.get(where=where)
        if results["ids"]:
            self.collection.delete(ids=results["ids"])
            print(f"Deleted {len(results['ids'])} documents matching filter")
    
    def clear_collection(self) -> None:
        """Delete all documents in the collection."""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": VECTOR_DB_CONFIG.get("distance_metric", "cosine")}
        )
        print("Collection cleared")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector store."""
        return {
            "collection_name": self.collection_name,
            "document_count": self.collection.count(),
            "persist_directory": self.persist_directory,
        }
    
    def get_documents_by_paper(self, paper_name: str) -> Dict[str, Any]:
        """Get all documents belonging to a specific paper."""
        return self.collection.get(
            where={"source": paper_name},
            include=["documents", "metadatas", "embeddings"]
        )
