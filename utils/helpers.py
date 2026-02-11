"""
Utility Helper Functions

Common utility functions used throughout the application.
"""
import base64
from pathlib import Path
from typing import Optional
import json


def format_file_size(size_bytes: int) -> str:
    """
    Format file size in human-readable format.
    
    Args:
        size_bytes: Size in bytes.
    
    Returns:
        Formatted string (e.g., "1.5 MB").
    """
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"


def truncate_text(text: str, max_length: int = 100, suffix: str = "...") -> str:
    """
    Truncate text to maximum length.
    
    Args:
        text: Text to truncate.
        max_length: Maximum length.
        suffix: Suffix to add if truncated.
    
    Returns:
        Truncated text.
    """
    if len(text) <= max_length:
        return text
    return text[:max_length - len(suffix)] + suffix


def create_download_link(
    content: str,
    filename: str,
    link_text: str = "Download",
) -> str:
    """
    Create an HTML download link for text content.
    
    Args:
        content: Content to download.
        filename: Name for downloaded file.
        link_text: Text to display for link.
    
    Returns:
        HTML anchor tag string.
    """
    b64 = base64.b64encode(content.encode()).decode()
    return f'<a href="data:text/plain;base64,{b64}" download="{filename}">{link_text}</a>'


def estimate_reading_time(text: str, wpm: int = 200) -> int:
    """
    Estimate reading time for text.
    
    Args:
        text: Text to estimate.
        wpm: Words per minute reading speed.
    
    Returns:
        Reading time in minutes.
    """
    word_count = len(text.split())
    minutes = word_count / wpm
    return max(1, round(minutes))


def clean_filename(filename: str) -> str:
    """
    Clean filename for safe storage.
    
    Args:
        filename: Original filename.
    
    Returns:
        Cleaned filename.
    """
    import re
    # Remove or replace invalid characters
    cleaned = re.sub(r'[<>:"/\\|?*]', '_', filename)
    return cleaned


def chunk_list(lst: list, chunk_size: int) -> list:
    """
    Split a list into chunks.
    
    Args:
        lst: List to split.
        chunk_size: Size of each chunk.
    
    Returns:
        List of chunks.
    """
    return [lst[i:i + chunk_size] for i in range(0, len(lst), chunk_size)]


def safe_json_loads(text: str, default: Optional[dict] = None) -> dict:
    """
    Safely parse JSON with fallback.
    
    Args:
        text: JSON string to parse.
        default: Default value if parsing fails.
    
    Returns:
        Parsed JSON or default value.
    """
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return default or {}


def extract_keywords(text: str, max_keywords: int = 10) -> list:
    """
    Extract simple keywords from text (basic frequency-based).
    
    Args:
        text: Source text.
        max_keywords: Maximum keywords to return.
    
    Returns:
        List of keywords.
    """
    import re
    from collections import Counter
    
    # Simple stopwords
    stopwords = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'been',
        'be', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
        'could', 'should', 'may', 'might', 'must', 'shall', 'can', 'need',
        'this', 'that', 'these', 'those', 'it', 'its', 'they', 'their',
        'we', 'our', 'you', 'your', 'i', 'my', 'me', 'he', 'she', 'him',
        'her', 'his', 'which', 'who', 'whom', 'what', 'when', 'where',
        'why', 'how', 'all', 'each', 'every', 'both', 'few', 'more',
        'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only',
        'own', 'same', 'so', 'than', 'too', 'very', 'just', 'also',
    }
    
    # Extract words
    words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
    
    # Filter and count
    filtered = [w for w in words if w not in stopwords]
    counter = Counter(filtered)
    
    return [word for word, _ in counter.most_common(max_keywords)]
