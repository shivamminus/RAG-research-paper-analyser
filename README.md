# RAG Research Paper Analyzer

A Python-based Retrieval-Augmented Generation (RAG) application for analyzing research papers with local LLM support.

## Features

- 📄 **PDF Research Paper Upload** - Upload and process any research paper
- 🔢 **Vector Embeddings** - Generate embeddings using sentence-transformers
- 💾 **Vector Database** - Store embeddings in ChromaDB for efficient retrieval
- 🤖 **Local LLM** - Query papers using Ollama (Llama, Mistral, etc.)
- 📊 **Embedding Visualization** - Interactive 2D/3D visualization of document embeddings
- 🎯 **Context Window Display** - See exactly what context is sent to the LLM

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Streamlit UI                              │
├─────────────────┬─────────────────┬─────────────────────────────┤
│   Upload Page   │  Visualization  │        Chat Page            │
│                 │     Page        │                             │
└────────┬────────┴────────┬────────┴──────────────┬──────────────┘
         │                 │                        │
         ▼                 ▼                        ▼
┌─────────────────────────────────────────────────────────────────┐
│                      RAG Pipeline                                │
├─────────────────┬─────────────────┬─────────────────────────────┤
│   Document      │    Embedding    │        Retrieval            │
│   Processor     │    Generator    │        Engine               │
└────────┬────────┴────────┬────────┴──────────────┬──────────────┘
         │                 │                        │
         ▼                 ▼                        ▼
┌─────────────────┬─────────────────┬─────────────────────────────┐
│   PDF Parser    │  Sentence       │      ChromaDB               │
│   (PyMuPDF)     │  Transformers   │                             │
└─────────────────┴─────────────────┴─────────────────────────────┘
                                            │
                                            ▼
                               ┌─────────────────────┐
                               │   Ollama (Local)    │
                               │   LLM Server        │
                               └─────────────────────┘
```

## Installation

### 1. Clone and Setup

```bash
cd ragresearchpaper
python -m venv venv
venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

### 2. Install Ollama

Download and install Ollama from: https://ollama.ai/

Then pull a model:
```bash
ollama pull llama3.2
# or
ollama pull mistral
```

### 3. Run the Application

```bash
streamlit run app.py
```

## Project Structure

```
ragresearchpaper/
├── app.py                      # Main Streamlit application
├── requirements.txt            # Python dependencies
├── config.py                   # Configuration settings
├── components/
│   ├── __init__.py
│   ├── embeddings.py          # Embedding model wrapper
│   ├── vector_store.py        # ChromaDB wrapper
│   ├── llm.py                 # Ollama LLM wrapper
│   └── document_processor.py  # PDF processing
├── pages/
│   ├── __init__.py
│   ├── upload.py              # Document upload page
│   ├── visualization.py       # Embedding visualization
│   └── chat.py                # Chat interface
├── utils/
│   ├── __init__.py
│   └── helpers.py             # Utility functions
└── data/
    ├── uploads/               # Uploaded PDFs
    └── chroma_db/             # Vector database storage
```

## Usage

1. **Upload Page**: Upload a research paper PDF and watch it get processed into embeddings
2. **Visualization Page**: Explore the embedding space with interactive 2D/3D plots
3. **Chat Page**: Ask questions about your paper with full context window visibility

## Configuration

Edit `config.py` to customize:
- Embedding model (default: all-MiniLM-L6-v2)
- LLM model (default: llama3.2)
- Chunk size and overlap
- Number of retrieved contexts

## License

MIT License
