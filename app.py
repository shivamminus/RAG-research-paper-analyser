"""
RAG Research Paper Analyzer - Main Application

A Streamlit-based application for analyzing research papers using
Retrieval-Augmented Generation (RAG) with local LLM support.
"""
import streamlit as st
from pathlib import Path
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from config import (
    EMBEDDING_CONFIG,
    LLM_CONFIG,
    VECTOR_DB_CONFIG,
    UPLOADS_DIR,
)

# Page configuration
st.set_page_config(
    page_title="RAG Research Paper Analyzer",
    page_icon="books",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .stat-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    .stat-number {
        font-size: 2rem;
        font-weight: bold;
        color: #1E88E5;
    }
    .stat-label {
        color: #666;
        font-size: 0.9rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding: 0 2rem;
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize session state variables."""
    if "embedding_model" not in st.session_state:
        st.session_state.embedding_model = None
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "llm_client" not in st.session_state:
        st.session_state.llm_client = None
    if "doc_processor" not in st.session_state:
        st.session_state.doc_processor = None
    if "processed_papers" not in st.session_state:
        st.session_state.processed_papers = []
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "current_context" not in st.session_state:
        st.session_state.current_context = None


@st.cache_resource
def load_embedding_model():
    """Load and cache the embedding model."""
    from components.embeddings import EmbeddingModel
    return EmbeddingModel()


@st.cache_resource
def load_vector_store():
    """Load and cache the vector store."""
    from components.vector_store import VectorStore
    return VectorStore()


def load_llm_client():
    """Load the LLM client (not cached to allow model switching)."""
    from components.llm import LLMClient
    return LLMClient()


@st.cache_resource
def load_document_processor():
    """Load and cache the document processor."""
    from components.document_processor import DocumentProcessor
    return DocumentProcessor()


def main():
    """Main application entry point."""
    init_session_state()
    
    # Sidebar
    with st.sidebar:
        st.markdown("## RAG Paper Analyzer")
        st.markdown("---")
        
        # System Status
        st.markdown("### System Status")
        
        # Check components status
        components_loaded = {
            "Embedding Model": st.session_state.embedding_model is not None,
            "Vector Store": st.session_state.vector_store is not None,
            "LLM Client": st.session_state.llm_client is not None,
        }
        
        for component, loaded in components_loaded.items():
            status = "[OK]" if loaded else "[--]"
            st.markdown(f"{status} {component}")
        
        st.markdown("---")
        
        # Initialize button
        if st.button("Initialize Components", use_container_width=True):
            with st.spinner("Loading components..."):
                try:
                    st.session_state.embedding_model = load_embedding_model()
                    st.session_state.vector_store = load_vector_store()
                    st.session_state.llm_client = load_llm_client()
                    st.session_state.doc_processor = load_document_processor()
                    st.success("All components loaded!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error loading components: {str(e)}")
        
        st.markdown("---")
        
        # Configuration info
        with st.expander("Configuration"):
            st.markdown(f"**Embedding Model:** {EMBEDDING_CONFIG['model_name']}")
            st.markdown(f"**LLM Model:** {LLM_CONFIG['model']}")
            st.markdown(f"**Vector DB:** ChromaDB")
            st.markdown(f"**Collection:** {VECTOR_DB_CONFIG['collection_name']}")
        
        # Stats
        if st.session_state.vector_store:
            with st.expander("Database Stats"):
                stats = st.session_state.vector_store.get_stats()
                st.markdown(f"**Documents:** {stats['document_count']}")
    
    # Main content area
    st.markdown('<p class="main-header">RAG Research Paper Analyzer</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Upload research papers, visualize embeddings, and chat with your documents using local AI</p>', unsafe_allow_html=True)
    
    # Main tabs
    tab1, tab2, tab3 = st.tabs(["Upload & Process", "Visualization", "Chat"])
    
    # Tab 1: Upload & Process
    with tab1:
        upload_page()
    
    # Tab 2: Visualization
    with tab2:
        visualization_page()
    
    # Tab 3: Chat
    with tab3:
        chat_page()


def upload_page():
    """Document upload and processing page."""
    st.markdown("### Upload Research Paper")
    
    if st.session_state.embedding_model is None:
        st.warning("Please initialize components from the sidebar first.")
        return
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Upload a research paper in PDF format"
    )
    
    if uploaded_file:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown(f"**File:** {uploaded_file.name}")
            st.markdown(f"**Size:** {uploaded_file.size / 1024:.1f} KB")
        
        with col2:
            process_btn = st.button("Process Document", type="primary", use_container_width=True)
        
        if process_btn:
            process_document(uploaded_file)
    
    # Show processed documents
    st.markdown("---")
    st.markdown("### Processed Documents")
    
    if st.session_state.vector_store:
        all_docs = st.session_state.vector_store.get_all_documents()
        
        if all_docs and all_docs.get("metadatas"):
            # Get unique sources
            sources = set()
            for meta in all_docs["metadatas"]:
                if meta and "source" in meta:
                    sources.add(meta["source"])
            
            if sources:
                for source in sources:
                    with st.expander(f"{source}"):
                        # Count chunks for this source
                        chunk_count = sum(1 for m in all_docs["metadatas"] if m and m.get("source") == source)
                        st.markdown(f"**Chunks:** {chunk_count}")
                        
                        # Delete button
                        if st.button(f"Delete", key=f"delete_{source}"):
                            st.session_state.vector_store.delete_by_metadata({"source": source})
                            st.success(f"Deleted {source}")
                            st.rerun()
            else:
                st.info("No documents processed yet.")
        else:
            st.info("No documents in database. Upload a PDF to get started!")
    else:
        st.info("Initialize components to view processed documents.")


def process_document(uploaded_file):
    """Process an uploaded PDF document."""
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        # Step 1: Save file
        status_text.text("Saving uploaded file...")
        progress_bar.progress(10)
        
        file_path = st.session_state.doc_processor.save_uploaded_file(uploaded_file)
        
        # Step 2: Extract and chunk text
        status_text.text("Extracting and chunking text...")
        progress_bar.progress(30)
        
        chunk_texts, chunk_metadatas = st.session_state.doc_processor.process_pdf(file_path)
        
        if not chunk_texts:
            st.error("No text could be extracted from the PDF.")
            return
        
        # Step 3: Generate embeddings
        status_text.text(f"Generating embeddings for {len(chunk_texts)} chunks...")
        progress_bar.progress(50)
        
        embeddings = st.session_state.embedding_model.encode_documents(chunk_texts)
        
        # Step 4: Store in vector database
        status_text.text("Storing in vector database...")
        progress_bar.progress(80)
        
        st.session_state.vector_store.add_documents(
            documents=chunk_texts,
            embeddings=embeddings,
            metadatas=chunk_metadatas,
        )
        
        # Step 5: Complete
        progress_bar.progress(100)
        status_text.text("Processing complete!")
        
        # Show summary
        st.success(f"""
        **Document processed successfully!**
        - **Chunks created:** {len(chunk_texts)}
        - **Embedding dimension:** {embeddings.shape[1]}
        - **Stored in database:** Yes
        """)
        
        # Add to processed papers list
        if uploaded_file.name not in st.session_state.processed_papers:
            st.session_state.processed_papers.append(uploaded_file.name)
        
    except Exception as e:
        st.error(f"Error processing document: {str(e)}")
        import traceback
        st.code(traceback.format_exc())


def visualization_page():
    """Embedding visualization page."""
    st.markdown("### Embedding Visualization")
    
    if st.session_state.vector_store is None:
        st.warning("Please initialize components from the sidebar first.")
        return
    
    # Get all documents
    all_docs = st.session_state.vector_store.get_all_documents()
    
    embeddings_list = all_docs.get("embeddings") if all_docs else None
    if not all_docs or embeddings_list is None or len(embeddings_list) == 0:
        st.info("No embeddings to visualize. Upload and process a document first!")
        return
    
    embeddings = all_docs["embeddings"]
    documents = all_docs["documents"]
    metadatas = all_docs["metadatas"]
    
    st.markdown(f"**Total embeddings:** {len(embeddings)}")
    
    # Visualization settings
    col1, col2, col3 = st.columns(3)
    
    with col1:
        method = st.selectbox(
            "Reduction Method",
            ["UMAP", "t-SNE", "PCA"],
            help="Method for reducing embedding dimensions"
        )
    
    with col2:
        dimensions = st.radio(
            "Dimensions",
            ["2D", "3D"],
            horizontal=True
        )
    
    with col3:
        color_by = st.selectbox(
            "Color by",
            ["source", "page_number", "chunk_index"],
            help="Metadata field to use for coloring"
        )
    
    # Generate visualization
    if st.button("Generate Visualization", type="primary"):
        generate_embedding_visualization(
            embeddings, documents, metadatas,
            method, dimensions, color_by
        )


def generate_embedding_visualization(
    embeddings, documents, metadatas,
    method, dimensions, color_by
):
    """Generate and display embedding visualization."""
    import numpy as np
    import plotly.express as px
    import plotly.graph_objects as go
    
    with st.spinner(f"Computing {method} projection..."):
        embeddings_array = np.array(embeddings)
        n_components = 3 if dimensions == "3D" else 2
        n_samples = len(embeddings)
        
        # Check minimum samples for dimensionality reduction
        if n_samples < 3:
            st.warning("Need at least 3 documents for visualization. Please upload more documents.")
            return
        
        try:
            if method == "UMAP":
                from umap import UMAP
                n_neighbors = max(2, min(15, n_samples - 1))
                # Use random init for small datasets to avoid spectral layout issues
                init_method = 'random' if n_samples < 10 else 'spectral'
                reducer = UMAP(
                    n_components=n_components,
                    n_neighbors=n_neighbors,
                    min_dist=0.1,
                    random_state=42,
                    init=init_method
                )
                reduced = reducer.fit_transform(embeddings_array)
                
            elif method == "t-SNE":
                from sklearn.manifold import TSNE
                perplexity = max(5, min(30, (n_samples - 1) // 3))
                reducer = TSNE(
                    n_components=n_components,
                    perplexity=perplexity,
                    random_state=42
                )
                reduced = reducer.fit_transform(embeddings_array)
                
            else:  # PCA
                from sklearn.decomposition import PCA
                reducer = PCA(n_components=n_components)
                reduced = reducer.fit_transform(embeddings_array)
            
            # Create dataframe for plotting
            import pandas as pd
            
            # Extract color values
            color_values = []
            for meta in metadatas:
                if meta and color_by in meta:
                    color_values.append(str(meta[color_by]))
                else:
                    color_values.append("unknown")
            
            # Truncate documents for hover
            hover_texts = [doc[:200] + "..." if len(doc) > 200 else doc for doc in documents]
            
            if dimensions == "3D":
                df = pd.DataFrame({
                    'x': reduced[:, 0],
                    'y': reduced[:, 1],
                    'z': reduced[:, 2],
                    'color': color_values,
                    'text': hover_texts,
                })
                
                fig = px.scatter_3d(
                    df, x='x', y='y', z='z',
                    color='color',
                    hover_data={'text': True, 'x': False, 'y': False, 'z': False},
                    title=f"Document Embeddings ({method} 3D Projection)",
                    labels={'color': color_by},
                )
                fig.update_traces(marker=dict(size=5))
                
            else:
                df = pd.DataFrame({
                    'x': reduced[:, 0],
                    'y': reduced[:, 1],
                    'color': color_values,
                    'text': hover_texts,
                })
                
                fig = px.scatter(
                    df, x='x', y='y',
                    color='color',
                    hover_data={'text': True, 'x': False, 'y': False},
                    title=f"Document Embeddings ({method} 2D Projection)",
                    labels={'color': color_by},
                )
                fig.update_traces(marker=dict(size=8))
            
            fig.update_layout(
                height=600,
                template="plotly_white",
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Show stats
            st.markdown("#### Embedding Statistics")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Points", len(embeddings))
            with col2:
                st.metric("Dimensions", embeddings_array.shape[1])
            with col3:
                unique_sources = len(set(color_values))
                st.metric(f"Unique {color_by}s", unique_sources)
                
        except Exception as e:
            st.error(f"Error generating visualization: {str(e)}")
            import traceback
            st.code(traceback.format_exc())


def chat_page():
    """Chat interface page."""
    st.markdown("### Chat with Your Documents")
    
    if st.session_state.llm_client is None:
        st.warning("Please initialize components from the sidebar first.")
        return
    
    # Check Ollama connection
    if not st.session_state.llm_client.check_connection():
        st.error("""
        **Cannot connect to Ollama server.**
        
        Please make sure Ollama is installed and running:
        1. Download from https://ollama.ai/
        2. Run `ollama serve` in terminal
        3. Pull a model: `ollama pull llama3.2`
        """)
        return
    
    # Chat settings in sidebar-like expander
    with st.expander("Chat Settings", expanded=False):
        col1, col2 = st.columns(2)
        
        with col1:
            available_models = st.session_state.llm_client.list_models()
            if available_models:
                selected_model = st.selectbox(
                    "Model",
                    available_models,
                    index=available_models.index(st.session_state.llm_client.model) if st.session_state.llm_client.model in available_models else 0
                )
                if selected_model != st.session_state.llm_client.model:
                    st.session_state.llm_client.set_model(selected_model)
                    st.rerun()
        
        with col2:
            num_chunks = st.slider("Context Chunks", 1, 10, 5)
        
        if st.button("Clear Chat History"):
            st.session_state.chat_history = []
            st.session_state.llm_client.clear_history()
            st.session_state.current_context = None
            st.rerun()
    
    # Layout: Chat on left, Context on right
    chat_col, context_col = st.columns([2, 1])
    
    with chat_col:
        # Chat messages
        chat_container = st.container()
        
        with chat_container:
            for message in st.session_state.chat_history:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
        
        # Chat input
        if prompt := st.chat_input("Ask a question about your documents..."):
            # Add user message
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Generate response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    # Retrieve context
                    if st.session_state.vector_store.collection.count() > 0:
                        query_embedding = st.session_state.embedding_model.encode_query(prompt)
                        results = st.session_state.vector_store.search(
                            query_embedding,
                            n_results=num_chunks
                        )
                        context_chunks = [doc for doc, _, _ in results]
                        context_info = [
                            {"text": doc[:150] + "...", "score": f"{score:.3f}", "meta": meta}
                            for doc, meta, score in results
                        ]
                    else:
                        context_chunks = []
                        context_info = []
                    
                    # Generate response
                    response = st.session_state.llm_client.generate(
                        prompt,
                        context_chunks=context_chunks
                    )
                    
                    st.markdown(response)
                    
                    # Store context for display
                    st.session_state.current_context = {
                        "chunks": context_info,
                        "full_prompt": st.session_state.llm_client.last_full_prompt,
                        "token_info": st.session_state.llm_client.get_context_info(),
                    }
            
            # Add assistant message
            st.session_state.chat_history.append({"role": "assistant", "content": response})
            st.rerun()
    
    with context_col:
        st.markdown("#### Context Window")
        
        if st.session_state.current_context:
            context = st.session_state.current_context
            token_info = context.get("token_info", {})
            
            # Token usage
            st.markdown("**Token Usage**")
            utilization = token_info.get("context_utilization", 0) * 100
            st.progress(min(utilization / 100, 1.0))
            st.caption(f"{token_info.get('estimated_prompt_tokens', 0)} / {token_info.get('context_window_size', 4096)} tokens (~{utilization:.1f}%)")
            
            st.markdown("---")
            
            # Retrieved chunks
            st.markdown(f"**Retrieved Chunks ({len(context.get('chunks', []))})**")
            
            for i, chunk_info in enumerate(context.get("chunks", [])):
                with st.expander(f"Chunk {i+1} (Score: {chunk_info['score']})"):
                    st.caption(f"Source: {chunk_info['meta'].get('source', 'N/A')}")
                    st.caption(f"Page: {chunk_info['meta'].get('page_number', 'N/A')}")
                    st.text(chunk_info["text"])
            
            # Full prompt
            with st.expander("Full Prompt Sent to LLM"):
                st.text_area(
                    "Prompt",
                    context.get("full_prompt", ""),
                    height=300,
                    disabled=True
                )
        else:
            st.info("Ask a question to see the context window")


if __name__ == "__main__":
    main()
