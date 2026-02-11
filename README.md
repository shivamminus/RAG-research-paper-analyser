# RAG Research Paper Analyzer

A Python-based Retrieval-Augmented Generation (RAG) application for analyzing research papers with local LLM support.

## Features

- **PDF Research Paper Upload** - Upload and process any research paper
- **Vector Embeddings** - Generate embeddings using sentence-transformers
- **Vector Database** - Store embeddings in ChromaDB for efficient retrieval
- **Local LLM** - Query papers using Ollama (Llama, Mistral, etc.)
- **Embedding Visualization** - Interactive 2D/3D visualization of document embeddings
- **Context Window Display** - See exactly what context is sent to the LLM

## How It Works (File-by-File)

### Core Application

#### `app.py` - Main Entry Point
The main Streamlit application that orchestrates everything:
- Initializes session state for components (embedding model, vector store, LLM client)
- Renders the sidebar with system status and configuration
- Contains three main tabs: Upload, Visualization, and Chat
- Loads and caches expensive resources (models, database connections)

```
User opens app → app.py loads → Initialize Components button clicked
                                        ↓
                              Load EmbeddingModel, VectorStore, LLMClient
                                        ↓
                              Display tabs for user interaction
```

#### `config.py` - Central Configuration
All settings in one place:
- **EMBEDDING_CONFIG**: Model name (`all-MiniLM-L6-v2`), device (CPU/GPU)
- **DOCUMENT_CONFIG**: Chunk size (500 chars), overlap (50 chars)
- **VECTOR_DB_CONFIG**: Collection name, persistence directory, distance metric
- **LLM_CONFIG**: Ollama model, temperature, max tokens, context window size
- **RAG_CONFIG**: Number of retrieval results, similarity threshold
- **SYSTEM_PROMPTS**: Pre-defined prompts for different tasks

---

### Components (`components/`)

#### `components/embeddings.py` - Text to Vectors
Converts text into numerical vectors for semantic search:

```python
# Singleton pattern - model loaded once and reused
class EmbeddingModel:
    def encode(texts)           # Convert text(s) to embeddings
    def encode_query(query)     # Encode a search query
    def encode_documents(docs)  # Batch encode documents
    def similarity(q, docs)     # Compute cosine similarity
```

**Flow:**
```
"What is machine learning?" → EmbeddingModel.encode_query() → [0.12, -0.34, 0.56, ...]
                                                                (384-dimensional vector)
```

#### `components/vector_store.py` - Embedding Storage & Retrieval
ChromaDB wrapper for persistent vector storage:

```python
class VectorStore:
    def add_documents(docs, embeddings, metadata)  # Store chunks + vectors
    def query(embedding, n_results)                # Find similar vectors
    def search(embedding, threshold)               # Search with filtering
    def get_all_documents()                        # Retrieve everything
    def delete_by_metadata(filter)                 # Remove documents
```

**Flow:**
```
Store: chunk_text + embedding + metadata → ChromaDB collection
Query: query_embedding → ChromaDB → Top-K similar chunks
```

#### `components/llm.py` - Local LLM Integration
Ollama client for generating responses:

```python
class LLMClient:
    def check_connection()      # Verify Ollama is running
    def list_models()           # Get available models
    def generate(prompt, context_chunks)  # Generate response with RAG
    def get_context_info()      # Return what was sent to LLM

class RAGPipeline:
    def query(question)         # Full RAG: embed → retrieve → generate
```

**Flow:**
```
User Question → Build prompt with context chunks → Send to Ollama → Stream response
```

#### `components/document_processor.py` - PDF Processing
Extracts and chunks text from PDFs:

```python
class DocumentProcessor:
    def extract_text_from_pdf(path)   # PyMuPDF extraction
    def clean_text(text)              # Remove noise, normalize
    def chunk_text(text, source)      # Split into overlapping chunks
    def process_pdf(path)             # Full pipeline: extract → clean → chunk
```

**Flow:**
```
PDF File → extract_text_from_pdf() → clean_text() → chunk_text()
                                                         ↓
                                          List[DocumentChunk] with metadata
                                          (text, page_number, chunk_index, source)
```

---

### Pages (`pages/`)

#### `pages/1_Upload.py` - Document Upload Page
Handles PDF upload and processing workflow:

1. User uploads PDF file
2. `DocumentProcessor.save_uploaded_file()` saves to `data/uploads/`
3. `DocumentProcessor.process_pdf()` extracts and chunks text
4. `EmbeddingModel.encode_documents()` generates embeddings
5. `VectorStore.add_documents()` stores everything

```
Upload PDF → Save → Extract Text → Chunk → Embed → Store in ChromaDB
```

#### `pages/2_Visualization.py` - Embedding Visualization
Interactive 2D/3D plots of the embedding space:

1. `VectorStore.get_all_documents()` retrieves all embeddings
2. User selects reduction method (UMAP, t-SNE, PCA)
3. Dimensionality reduction: 384D → 2D/3D
4. Plotly renders interactive scatter plot
5. Shows cluster analysis and statistics

```
384-D Embeddings → UMAP/t-SNE/PCA → 2D/3D coordinates → Plotly chart
```

#### `pages/3_Chat.py` - Chat Interface
RAG-powered Q&A with context visibility:

1. User enters question
2. `EmbeddingModel.encode_query()` converts to vector
3. `VectorStore.search()` finds top-K similar chunks
4. `LLMClient.generate()` builds prompt with context and gets response
5. Context window panel shows retrieved chunks and full prompt

```
Question → Embed → Retrieve chunks → Build prompt → LLM → Response
              ↓           ↓              ↓
         Show in Context Window panel (tokens, chunks, full prompt)
```

---

### Utilities (`utils/`)

#### `utils/helpers.py` - Helper Functions
Common utility functions:
- `format_file_size()` - Human-readable file sizes
- `truncate_text()` - Shorten text with ellipsis
- `estimate_reading_time()` - Word count based estimation
- `extract_keywords()` - Simple keyword extraction

---

### Data Flow Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           USER INTERACTION                               │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
        ┌───────────────────────────┼───────────────────────────┐
        ▼                           ▼                           ▼
┌───────────────┐         ┌─────────────────┐         ┌─────────────────┐
│  1_Upload.py  │         │2_Visualization.py│        │   3_Chat.py     │
│               │         │                 │         │                 │
│ Upload PDF    │         │ View Embeddings │         │ Ask Questions   │
└───────┬───────┘         └────────┬────────┘         └────────┬────────┘
        │                          │                           │
        ▼                          │                           ▼
┌───────────────┐                  │                  ┌─────────────────┐
│ document_     │                  │                  │   embeddings.py │
│ processor.py  │                  │                  │                 │
│               │                  │                  │ encode_query()  │
│ Extract/Chunk │                  │                  └────────┬────────┘
└───────┬───────┘                  │                           │
        │                          │                           ▼
        ▼                          │                  ┌─────────────────┐
┌───────────────┐                  │                  │ vector_store.py │
│ embeddings.py │                  │                  │                 │
│               │                  │                  │ search()        │
│encode_documents│                 │                  └────────┬────────┘
└───────┬───────┘                  │                           │
        │                          │                           ▼
        ▼                          ▼                  ┌─────────────────┐
┌─────────────────────────────────────────────────────│    llm.py       │
│              vector_store.py (ChromaDB)             │                 │
│                                                     │ generate()      │
│  add_documents()          get_all_documents()       └────────┬────────┘
└─────────────────────────────────────────────────────         │
        │                          │                           ▼
        ▼                          ▼                  ┌─────────────────┐
┌─────────────────────────────────────────────────────│    Ollama       │
│                   data/chroma_db/                   │  (localhost)    │
│                 (Persistent Storage)                └─────────────────┘
└─────────────────────────────────────────────────────
```

---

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

Or use the quick-start script (Windows):
```bash
run.bat
```

## Project Structure

```
ragresearchpaper/
├── app.py                      # Main Streamlit application
├── config.py                   # All configuration settings
├── requirements.txt            # Python dependencies
├── run.bat                     # Windows quick-start script
├── setup.py                    # Setup helper script
├── components/
│   ├── __init__.py
│   ├── embeddings.py          # Sentence-transformers wrapper
│   ├── vector_store.py        # ChromaDB wrapper  
│   ├── llm.py                 # Ollama LLM client + RAG pipeline
│   └── document_processor.py  # PDF extraction & chunking
├── pages/
│   ├── __init__.py
│   ├── 1_Upload.py            # Document upload page
│   ├── 2_Visualization.py     # Embedding visualization
│   └── 3_Chat.py              # Chat interface with context display
├── utils/
│   ├── __init__.py
│   └── helpers.py             # Utility functions
└── data/
    ├── uploads/               # Uploaded PDFs stored here
    └── chroma_db/             # ChromaDB persistent storage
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
