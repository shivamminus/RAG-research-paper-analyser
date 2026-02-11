"""
Chat Page

Interactive chat interface with document retrieval and context window visualization.
"""
import streamlit as st
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

st.set_page_config(
    page_title="Chat - RAG Analyzer",
    page_icon="speech_balloon",
    layout="wide",
)

st.title("Chat with Your Documents")
st.markdown("Ask questions about your research papers with full context visibility.")


def init_chat_state():
    """Initialize chat-specific session state."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "context_display" not in st.session_state:
        st.session_state.context_display = None
    if "retrieval_results" not in st.session_state:
        st.session_state.retrieval_results = []


def main():
    init_chat_state()
    
    # Check components
    if "llm_client" not in st.session_state or st.session_state.llm_client is None:
        st.warning("Components not initialized. Please go to the main page and click 'Initialize Components'.")
        st.stop()
    
    # Check Ollama connection
    if not st.session_state.llm_client.check_connection():
        st.error("""
        **Cannot connect to Ollama**
        
        Ollama is required for the chat functionality. Please:
        
        1. **Install Ollama**: Download from [ollama.ai](https://ollama.ai/)
        2. **Start the server**: Run `ollama serve` in a terminal
        3. **Pull a model**: Run `ollama pull llama3.2`
        4. **Refresh this page**
        """)
        st.stop()
    
    # Sidebar settings
    with st.sidebar:
        st.markdown("### Chat Settings")
        
        # Model selection
        available_models = st.session_state.llm_client.list_models()
        if available_models:
            current_model = st.session_state.llm_client.model
            selected_model = st.selectbox(
                "LLM Model",
                available_models,
                index=available_models.index(current_model) if current_model in available_models else 0
            )
            if selected_model != current_model:
                st.session_state.llm_client.set_model(selected_model)
                st.toast(f"Switched to {selected_model}")
        else:
            st.warning("No models found. Pull a model with `ollama pull llama3.2`")
        
        st.markdown("---")
        
        # Retrieval settings
        st.markdown("### Retrieval Settings")
        num_chunks = st.slider(
            "Number of Context Chunks",
            min_value=1,
            max_value=10,
            value=5,
            help="More chunks = more context but longer prompts"
        )
        
        similarity_threshold = st.slider(
            "Similarity Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.3,
            step=0.05,
            help="Minimum similarity score for retrieved chunks"
        )
        
        st.markdown("---")
        
        # Actions
        if st.button("Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.context_display = None
            st.session_state.retrieval_results = []
            st.session_state.llm_client.clear_history()
            st.rerun()
        
        # Database status
        st.markdown("---")
        st.markdown("### Database Status")
        if st.session_state.vector_store:
            doc_count = st.session_state.vector_store.collection.count()
            st.metric("Documents in DB", doc_count)
            if doc_count == 0:
                st.warning("No documents! Upload a paper first.")
    
    # Main chat interface
    chat_col, context_col = st.columns([3, 2])
    
    with chat_col:
        st.markdown("### Conversation")
        
        # Chat container
        chat_container = st.container(height=500)
        
        with chat_container:
            for msg in st.session_state.messages:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
                    if msg["role"] == "assistant" and "sources" in msg:
                        with st.expander("Sources", expanded=False):
                            for i, source in enumerate(msg["sources"]):
                                st.caption(f"**[{i+1}]** {source['meta'].get('source', 'Unknown')} (p.{source['meta'].get('page_number', '?')})")
        
        # Chat input
        if prompt := st.chat_input("Ask a question about your documents..."):
            handle_chat_input(prompt, num_chunks, similarity_threshold)
    
    with context_col:
        st.markdown("### Context Window")
        render_context_window()


def handle_chat_input(prompt: str, num_chunks: int, threshold: float):
    """Handle user chat input."""
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Check if we have documents
    doc_count = st.session_state.vector_store.collection.count()
    
    if doc_count == 0:
        response = "I don't have any documents to search through. Please upload a research paper first using the Upload page."
        st.session_state.messages.append({"role": "assistant", "content": response})
        st.rerun()
        return
    
    # Retrieve context
    query_embedding = st.session_state.embedding_model.encode_query(prompt)
    results = st.session_state.vector_store.search(
        query_embedding,
        n_results=num_chunks,
        threshold=threshold
    )
    
    # Prepare context
    context_chunks = [doc for doc, _, _ in results]
    sources = [
        {
            "text": doc,
            "meta": meta,
            "score": score
        }
        for doc, meta, score in results
    ]
    
    # Store retrieval results for display
    st.session_state.retrieval_results = sources
    
    # Generate response
    response = st.session_state.llm_client.generate(prompt, context_chunks=context_chunks)
    
    # Store context info
    st.session_state.context_display = {
        "query": prompt,
        "num_chunks": len(context_chunks),
        "chunks": sources,
        "full_prompt": st.session_state.llm_client.last_full_prompt,
        "token_info": st.session_state.llm_client.get_context_info(),
    }
    
    # Add assistant message with sources
    st.session_state.messages.append({
        "role": "assistant",
        "content": response,
        "sources": sources
    })
    
    st.rerun()


def render_context_window():
    """Render the context window visualization."""
    if st.session_state.context_display is None:
        st.info("Ask a question to see how context is retrieved and sent to the LLM.")
        
        # Show sample questions
        st.markdown("#### Sample Questions")
        st.markdown("""
        - What is the main contribution of this paper?
        - What methodology was used?
        - What are the key findings?
        - What future work is suggested?
        """)
        return
    
    context = st.session_state.context_display
    token_info = context.get("token_info", {})
    
    # Token usage visualization
    st.markdown("#### Token Usage")
    
    estimated = token_info.get("estimated_prompt_tokens", 0)
    window_size = token_info.get("context_window_size", 4096)
    utilization = min(estimated / window_size, 1.0) if window_size > 0 else 0
    
    # Progress bar with color coding
    if utilization < 0.5:
        progress_color = "normal"
    elif utilization < 0.8:
        progress_color = "normal"
    else:
        st.warning("Context window nearly full!")
    
    st.progress(utilization)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Est. Tokens", f"~{estimated}")
    with col2:
        st.metric("Window Size", window_size)
    with col3:
        st.metric("Usage", f"{utilization*100:.1f}%")
    
    st.markdown("---")
    
    # Retrieved chunks
    st.markdown(f"#### Retrieved Chunks ({context.get('num_chunks', 0)})")
    
    chunks = context.get("chunks", [])
    
    if not chunks:
        st.warning("No relevant chunks found. Try adjusting the similarity threshold.")
    else:
        for i, chunk in enumerate(chunks):
            score = chunk.get("score", 0)
            meta = chunk.get("meta", {})
            text = chunk.get("text", "")
            
            # Score indicator
            if score > 0.7:
                score_indicator = "[HIGH]"
            elif score > 0.5:
                score_indicator = "[MED]"
            else:
                score_indicator = "[LOW]"
            
            with st.expander(
                f"{score_indicator} Chunk {i+1} | Score: {score:.3f} | {meta.get('source', 'Unknown')[:20]}",
                expanded=(i == 0)
            ):
                # Metadata
                st.caption(f"**Source:** {meta.get('source', 'Unknown')}")
                st.caption(f"**Page:** {meta.get('page_number', 'N/A')}")
                st.caption(f"**Chunk Index:** {meta.get('chunk_index', 'N/A')}")
                
                # Similarity bar
                st.progress(score, text=f"Similarity: {score:.1%}")
                
                # Text content
                st.markdown("**Content:**")
                st.text_area(
                    "chunk_content",
                    text,
                    height=150,
                    disabled=True,
                    label_visibility="collapsed",
                    key=f"chunk_{i}"
                )
    
    st.markdown("---")
    
    # Full prompt viewer
    st.markdown("#### Full Prompt Sent to LLM")
    
    full_prompt = context.get("full_prompt", "")
    
    with st.expander("View Complete Prompt", expanded=False):
        st.code(full_prompt, language="text")
        
        # Copy button
        if st.button("Copy Prompt"):
            st.toast("Use Ctrl+A and Ctrl+C to copy from the code block above")


def show_query_analysis(query: str, results: list):
    """Show analysis of the query and retrieval."""
    st.markdown("#### Query Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Query:**")
        st.info(query)
        
        # Simple keyword extraction
        words = query.lower().split()
        keywords = [w for w in words if len(w) > 3]
        st.markdown(f"**Key terms:** {', '.join(keywords[:5])}")
    
    with col2:
        if results:
            scores = [r["score"] for r in results]
            st.markdown("**Retrieval Stats:**")
            st.markdown(f"- Best match: {max(scores):.3f}")
            st.markdown(f"- Worst match: {min(scores):.3f}")
            st.markdown(f"- Average: {sum(scores)/len(scores):.3f}")


if __name__ == "__main__":
    main()
