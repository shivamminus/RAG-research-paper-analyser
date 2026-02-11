"""
Document Processor Module

This module handles PDF parsing and text chunking for research papers.
It provides methods for extracting text, splitting into chunks,
and preparing documents for embedding.
"""
import fitz  # PyMuPDF
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
import re
from dataclasses import dataclass

import sys
sys.path.append("..")
from config import DOCUMENT_CONFIG, UPLOADS_DIR


@dataclass
class DocumentChunk:
    """Represents a chunk of document text with metadata."""
    text: str
    chunk_index: int
    page_number: int
    source: str
    start_char: int
    end_char: int
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_index": self.chunk_index,
            "page_number": self.page_number,
            "source": self.source,
            "start_char": self.start_char,
            "end_char": self.end_char,
        }


class DocumentProcessor:
    """
    Processor for PDF research papers.
    
    Handles text extraction, cleaning, and chunking with 
    configurable parameters.
    """
    
    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        min_chunk_length: Optional[int] = None,
    ):
        """
        Initialize the document processor.
        
        Args:
            chunk_size: Target size for text chunks (in characters).
            chunk_overlap: Number of overlapping characters between chunks.
            min_chunk_length: Minimum length to keep a chunk.
        """
        self.chunk_size = chunk_size or DOCUMENT_CONFIG["chunk_size"]
        self.chunk_overlap = chunk_overlap or DOCUMENT_CONFIG["chunk_overlap"]
        self.min_chunk_length = min_chunk_length or DOCUMENT_CONFIG["min_chunk_length"]
    
    def extract_text_from_pdf(self, pdf_path: str | Path) -> Tuple[str, List[Dict]]:
        """
        Extract text from a PDF file.
        
        Args:
            pdf_path: Path to the PDF file.
        
        Returns:
            Tuple of (full_text, page_info_list)
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        
        doc = fitz.open(pdf_path)
        full_text = ""
        page_info = []
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text()
            
            page_info.append({
                "page_number": page_num + 1,
                "start_char": len(full_text),
                "char_count": len(text),
            })
            
            full_text += text + "\n\n"
        
        doc.close()
        return full_text, page_info
    
    def clean_text(self, text: str) -> str:
        """
        Clean extracted text.
        
        Args:
            text: Raw extracted text.
        
        Returns:
            Cleaned text.
        """
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove page numbers (common patterns)
        text = re.sub(r'\n\s*\d+\s*\n', '\n', text)
        
        # Remove headers/footers (lines that appear to be very short)
        lines = text.split('\n')
        cleaned_lines = [
            line for line in lines 
            if len(line.strip()) > 10 or line.strip() == ''
        ]
        text = '\n'.join(cleaned_lines)
        
        # Normalize whitespace
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = text.strip()
        
        return text
    
    def chunk_text(
        self,
        text: str,
        source_name: str,
        page_info: Optional[List[Dict]] = None,
    ) -> List[DocumentChunk]:
        """
        Split text into overlapping chunks.
        
        Args:
            text: Full document text.
            source_name: Name of the source document.
            page_info: Optional page boundary information.
        
        Returns:
            List of DocumentChunk objects.
        """
        chunks = []
        
        # Split by paragraphs first, then recombine into chunks
        paragraphs = re.split(r'\n\s*\n', text)
        
        current_chunk = ""
        current_start = 0
        chunk_index = 0
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            # If adding this paragraph exceeds chunk size
            if len(current_chunk) + len(para) > self.chunk_size:
                # Save current chunk if it's long enough
                if len(current_chunk) >= self.min_chunk_length:
                    page_num = self._get_page_number(current_start, page_info)
                    chunks.append(DocumentChunk(
                        text=current_chunk.strip(),
                        chunk_index=chunk_index,
                        page_number=page_num,
                        source=source_name,
                        start_char=current_start,
                        end_char=current_start + len(current_chunk),
                    ))
                    chunk_index += 1
                
                # Start new chunk with overlap
                if self.chunk_overlap > 0 and current_chunk:
                    overlap_text = current_chunk[-self.chunk_overlap:]
                    current_chunk = overlap_text + " " + para
                    current_start = current_start + len(current_chunk) - self.chunk_overlap
                else:
                    current_chunk = para
                    current_start = current_start + len(current_chunk)
            else:
                if current_chunk:
                    current_chunk += "\n\n" + para
                else:
                    current_chunk = para
        
        # Don't forget the last chunk
        if len(current_chunk) >= self.min_chunk_length:
            page_num = self._get_page_number(current_start, page_info)
            chunks.append(DocumentChunk(
                text=current_chunk.strip(),
                chunk_index=chunk_index,
                page_number=page_num,
                source=source_name,
                start_char=current_start,
                end_char=current_start + len(current_chunk),
            ))
        
        return chunks
    
    def _get_page_number(
        self,
        char_position: int,
        page_info: Optional[List[Dict]],
    ) -> int:
        """Determine page number from character position."""
        if not page_info:
            return 1
        
        for page in page_info:
            page_end = page["start_char"] + page["char_count"]
            if char_position < page_end:
                return page["page_number"]
        
        return page_info[-1]["page_number"]
    
    def process_pdf(
        self,
        pdf_path: str | Path,
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        """
        Complete processing pipeline for a PDF.
        
        Args:
            pdf_path: Path to the PDF file.
        
        Returns:
            Tuple of (chunk_texts, chunk_metadatas)
        """
        pdf_path = Path(pdf_path)
        source_name = pdf_path.stem
        
        # Extract text
        print(f"Extracting text from: {pdf_path.name}")
        full_text, page_info = self.extract_text_from_pdf(pdf_path)
        
        # Clean text
        print("Cleaning text...")
        cleaned_text = self.clean_text(full_text)
        
        # Chunk text
        print("Chunking text...")
        chunks = self.chunk_text(cleaned_text, source_name, page_info)
        
        # Separate text and metadata
        chunk_texts = [chunk.text for chunk in chunks]
        chunk_metadatas = [chunk.to_dict() for chunk in chunks]
        
        print(f"Created {len(chunks)} chunks from {pdf_path.name}")
        
        return chunk_texts, chunk_metadatas
    
    def get_processing_stats(
        self,
        chunks: List[DocumentChunk],
    ) -> Dict[str, Any]:
        """Get statistics about processed chunks."""
        if not chunks:
            return {"num_chunks": 0}
        
        chunk_lengths = [len(c.text) for c in chunks]
        
        return {
            "num_chunks": len(chunks),
            "total_characters": sum(chunk_lengths),
            "avg_chunk_length": sum(chunk_lengths) / len(chunks),
            "min_chunk_length": min(chunk_lengths),
            "max_chunk_length": max(chunk_lengths),
            "pages_covered": max(c.page_number for c in chunks),
        }
    
    def save_uploaded_file(
        self,
        uploaded_file,
        filename: Optional[str] = None,
    ) -> Path:
        """
        Save an uploaded file to the uploads directory.
        
        Args:
            uploaded_file: Streamlit uploaded file object.
            filename: Optional custom filename.
        
        Returns:
            Path to saved file.
        """
        filename = filename or uploaded_file.name
        save_path = UPLOADS_DIR / filename
        
        with open(save_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        return save_path
