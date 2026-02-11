"""
Upload & Process Page

This page handles document upload and processing for the RAG system.
"""
import streamlit as st
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import UPLOADS_DIR

st.set_page_config(
    page_title="Upload Documents - RAG Analyzer",
    page_icon="📄",
    layout="wide",
)

st.title("📄 Upload & Process Documents")
st.markdown("Upload research papers and process them into searchable embeddings.")

# Initialize components if not already done
if "embedding_model" not in st.session_state or st.session_state.embedding_model is None:
    st.warning("⚠️ Components not initialized. Please go to the main page and click 'Initialize Components'.")
    if st.button("Go to Main Page"):
        st.switch_page("app.py")
    st.stop()


def main():
    # File upload section
    st.markdown("### Upload New Document")
    
    uploaded_file = st.file_uploader(
        "Choose a PDF research paper",
        type=["pdf"],
        help="Supported format: PDF"
    )
    
    if uploaded_file:
        # File info
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("File Name", uploaded_file.name[:30] + "..." if len(uploaded_file.name) > 30 else uploaded_file.name)
        with col2:
            st.metric("File Size", f"{uploaded_file.size / 1024:.1f} KB")
        with col3:
            st.metric("Type", "PDF")
        
        # Process button
        if st.button("🚀 Process Document", type="primary", use_container_width=True):
            process_uploaded_document(uploaded_file)
    
    # Show existing documents
    st.markdown("---")
    st.markdown("### 📚 Processed Documents")
    
    show_processed_documents()


def process_uploaded_document(uploaded_file):
    """Process the uploaded PDF document."""
    progress = st.progress(0, text="Starting...")
    
    try:
        # Save file
        progress.progress(10, text="Saving file...")
        file_path = st.session_state.doc_processor.save_uploaded_file(uploaded_file)
        
        # Extract and chunk
        progress.progress(30, text="Extracting text and creating chunks...")
        chunk_texts, chunk_metadatas = st.session_state.doc_processor.process_pdf(file_path)
        
        if not chunk_texts:
            st.error("Could not extract any text from the PDF.")
            return
        
        # Generate embeddings
        progress.progress(60, text=f"Generating embeddings for {len(chunk_texts)} chunks...")
        embeddings = st.session_state.embedding_model.encode_documents(chunk_texts)
        
        # Store in vector DB
        progress.progress(85, text="Storing in vector database...")
        st.session_state.vector_store.add_documents(
            documents=chunk_texts,
            embeddings=embeddings,
            metadatas=chunk_metadatas,
        )
        
        progress.progress(100, text="Complete!")
        
        # Success message with stats
        st.success(f"""
        ✅ Successfully processed **{uploaded_file.name}**
        
        | Metric | Value |
        |--------|-------|
        | Chunks Created | {len(chunk_texts)} |
        | Embedding Dimension | {embeddings.shape[1]} |
        | Avg Chunk Length | {sum(len(c) for c in chunk_texts) // len(chunk_texts)} chars |
        """)
        
        # Show sample chunks
        with st.expander("📖 Preview First 3 Chunks"):
            for i, chunk in enumerate(chunk_texts[:3]):
                st.markdown(f"**Chunk {i+1}:**")
                st.text(chunk[:300] + "..." if len(chunk) > 300 else chunk)
                st.markdown("---")
                
    except Exception as e:
        st.error(f"Error processing document: {str(e)}")
        import traceback
        with st.expander("Error Details"):
            st.code(traceback.format_exc())


def show_processed_documents():
    """Display list of processed documents."""
    if st.session_state.vector_store is None:
        st.info("No documents processed yet.")
        return
    
    all_docs = st.session_state.vector_store.get_all_documents()
    
    if not all_docs or not all_docs.get("metadatas"):
        st.info("No documents in database. Upload a PDF to get started!")
        return
    
    # Group by source
    sources = {}
    for i, meta in enumerate(all_docs["metadatas"]):
        if meta and "source" in meta:
            source = meta["source"]
            if source not in sources:
                sources[source] = {"chunks": 0, "pages": set()}
            sources[source]["chunks"] += 1
            if "page_number" in meta:
                sources[source]["pages"].add(meta["page_number"])
    
    if not sources:
        st.info("No documents found in database.")
        return
    
    # Display documents
    for source, info in sources.items():
        col1, col2, col3, col4 = st.columns([3, 1, 1, 1])
        
        with col1:
            st.markdown(f"📄 **{source}**")
        with col2:
            st.caption(f"{info['chunks']} chunks")
        with col3:
            st.caption(f"{len(info['pages'])} pages")
        with col4:
            if st.button("🗑️", key=f"del_{source}", help=f"Delete {source}"):
                st.session_state.vector_store.delete_by_metadata({"source": source})
                st.success(f"Deleted {source}")
                st.rerun()


if __name__ == "__main__":
    main()
