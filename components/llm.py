"""
LLM Module

This module provides integration with Ollama for local LLM inference.
It handles model management, prompt formatting, and response streaming.
"""
import ollama
from typing import Generator, List, Dict, Optional, Any
import json

import sys
sys.path.append("..")
from config import LLM_CONFIG, SYSTEM_PROMPTS


class LLMClient:
    """
    Client for interacting with Ollama local LLM server.
    
    Provides methods for generating responses, managing context,
    and streaming output.
    """
    
    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        """
        Initialize the LLM client.
        
        Args:
            model: Name of the Ollama model to use.
            base_url: URL of the Ollama server.
        """
        self.model = model or LLM_CONFIG["model"]
        self.base_url = base_url or LLM_CONFIG["base_url"]
        self.temperature = LLM_CONFIG["temperature"]
        self.max_tokens = LLM_CONFIG["max_tokens"]
        self.context_window = LLM_CONFIG["context_window"]
        
        # Initialize Ollama client
        self.client = ollama.Client(host=self.base_url)
        
        # Track conversation history
        self.conversation_history: List[Dict[str, str]] = []
        
        # Track the last context used (for visualization)
        self.last_context_chunks: List[str] = []
        self.last_full_prompt: str = ""
    
    def check_connection(self) -> bool:
        """Check if Ollama server is running."""
        try:
            self.client.list()
            return True
        except Exception as e:
            print(f"Ollama connection error: {e}")
            return False
    
    def list_models(self) -> List[str]:
        """List available models on the Ollama server."""
        try:
            response = self.client.list()
            # Handle both old dict format and new object format
            models = response.models if hasattr(response, 'models') else response.get("models", [])
            result = []
            for model in models:
                if hasattr(model, 'model'):
                    result.append(model.model)
                elif isinstance(model, dict) and "name" in model:
                    result.append(model["name"])
            return result
        except Exception as e:
            print(f"Error listing models: {e}")
            return []
    
    def set_model(self, model: str) -> None:
        """Change the active model."""
        self.model = model
        self.clear_history()
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        context_chunks: Optional[List[str]] = None,
        stream: bool = False,
    ) -> str | Generator[str, None, None]:
        """
        Generate a response from the LLM.
        
        Args:
            prompt: The user's question or prompt.
            system_prompt: Optional system prompt override.
            context_chunks: Retrieved context chunks to include.
            stream: Whether to stream the response.
        
        Returns:
            Generated response string or generator for streaming.
        """
        # Build the full prompt with context
        full_prompt = self._build_prompt(prompt, context_chunks)
        
        # Store for visualization
        self.last_context_chunks = context_chunks or []
        self.last_full_prompt = full_prompt
        
        # Use system prompt
        system = system_prompt or SYSTEM_PROMPTS["default"]
        
        messages = [
            {"role": "system", "content": system},
            *self.conversation_history,
            {"role": "user", "content": full_prompt},
        ]
        
        if stream:
            return self._stream_response(messages)
        else:
            return self._generate_response(messages)
    
    def _build_prompt(
        self,
        query: str,
        context_chunks: Optional[List[str]] = None,
    ) -> str:
        """Build the full prompt with context."""
        if not context_chunks:
            return query
        
        context_text = "\n\n---\n\n".join([
            f"[Context {i+1}]\n{chunk}" 
            for i, chunk in enumerate(context_chunks)
        ])
        
        prompt = f"""Based on the following context from research papers, please answer the question.

CONTEXT:
{context_text}

---

QUESTION: {query}

Please provide a detailed answer based on the context above. If the context doesn't contain enough information to fully answer the question, please state that clearly."""
        
        return prompt
    
    def _generate_response(self, messages: List[Dict[str, str]]) -> str:
        """Generate a non-streaming response."""
        try:
            response = self.client.chat(
                model=self.model,
                messages=messages,
                options={
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens,
                },
            )
            
            # Handle both old dict format and new object format
            if hasattr(response, 'message'):
                assistant_message = response.message.content
            else:
                assistant_message = response["message"]["content"]
            
            # Add to conversation history
            self.conversation_history.append({
                "role": "user",
                "content": messages[-1]["content"]
            })
            self.conversation_history.append({
                "role": "assistant",
                "content": assistant_message
            })
            
            return assistant_message
            
        except Exception as e:
            return f"Error generating response: {str(e)}"
    
    def _stream_response(
        self,
        messages: List[Dict[str, str]],
    ) -> Generator[str, None, None]:
        """Generate a streaming response."""
        try:
            full_response = ""
            
            stream = self.client.chat(
                model=self.model,
                messages=messages,
                stream=True,
                options={
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens,
                },
            )
            
            for chunk in stream:
                # Handle both old dict format and new object format
                if hasattr(chunk, 'message'):
                    content = chunk.message.content
                else:
                    content = chunk["message"]["content"]
                full_response += content
                yield content
            
            # Add to conversation history after streaming completes
            self.conversation_history.append({
                "role": "user",
                "content": messages[-1]["content"]
            })
            self.conversation_history.append({
                "role": "assistant",
                "content": full_response
            })
            
        except Exception as e:
            yield f"Error: {str(e)}"
    
    def chat(
        self,
        query: str,
        context_chunks: Optional[List[str]] = None,
    ) -> str:
        """
        Simple chat interface with optional context.
        
        Args:
            query: User's question.
            context_chunks: Optional context from retrieval.
        
        Returns:
            Assistant's response.
        """
        return self.generate(query, context_chunks=context_chunks)
    
    def clear_history(self) -> None:
        """Clear the conversation history."""
        self.conversation_history = []
        self.last_context_chunks = []
        self.last_full_prompt = ""
    
    def get_context_info(self) -> Dict[str, Any]:
        """Get information about the last context used."""
        prompt_tokens = len(self.last_full_prompt.split())  # Rough estimate
        
        return {
            "num_context_chunks": len(self.last_context_chunks),
            "context_chunks": self.last_context_chunks,
            "full_prompt": self.last_full_prompt,
            "estimated_prompt_tokens": prompt_tokens,
            "context_window_size": self.context_window,
            "context_utilization": min(prompt_tokens / self.context_window, 1.0),
        }
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the current model."""
        try:
            info = self.client.show(self.model)
            # Handle both old dict format and new object format
            if hasattr(info, 'details'):
                return {
                    "model": self.model,
                    "details": info.details if hasattr(info, 'details') else {},
                    "parameters": info.parameters if hasattr(info, 'parameters') else "",
                    "template": info.template if hasattr(info, 'template') else "",
                }
            else:
                return {
                    "model": self.model,
                    "details": info.get("details", {}),
                    "parameters": info.get("parameters", ""),
                    "template": info.get("template", ""),
                }
        except Exception:
            return {
                "model": self.model,
                "error": "Could not fetch model info",
            }
    
    def estimate_tokens(self, text: str) -> int:
        """Rough estimation of token count."""
        # Simple estimation: ~4 characters per token on average
        return len(text) // 4


class RAGPipeline:
    """
    Complete RAG pipeline combining retrieval and generation.
    """
    
    def __init__(
        self,
        embedding_model,
        vector_store,
        llm_client: LLMClient,
    ):
        """
        Initialize the RAG pipeline.
        
        Args:
            embedding_model: Embedding model instance.
            vector_store: Vector store instance.
            llm_client: LLM client instance.
        """
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.llm = llm_client
    
    def query(
        self,
        question: str,
        n_results: int = 5,
        threshold: float = 0.3,
    ) -> Dict[str, Any]:
        """
        Execute a RAG query.
        
        Args:
            question: User's question.
            n_results: Number of context chunks to retrieve.
            threshold: Minimum similarity threshold.
        
        Returns:
            Dictionary with answer, sources, and context info.
        """
        # Generate query embedding
        query_embedding = self.embedding_model.encode_query(question)
        
        # Retrieve relevant chunks
        results = self.vector_store.search(
            query_embedding,
            n_results=n_results,
            threshold=threshold,
        )
        
        # Extract context chunks
        context_chunks = [doc for doc, _, _ in results]
        sources = [
            {"text": doc[:100] + "...", "metadata": meta, "score": score}
            for doc, meta, score in results
        ]
        
        # Generate response
        answer = self.llm.generate(question, context_chunks=context_chunks)
        
        # Get context info
        context_info = self.llm.get_context_info()
        
        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "context_info": context_info,
            "num_chunks_retrieved": len(context_chunks),
        }
