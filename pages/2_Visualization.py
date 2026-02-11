"""
Embedding Visualization Page

Interactive visualization of document embeddings in 2D/3D space.
"""
import streamlit as st
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

st.set_page_config(
    page_title="Visualization - RAG Analyzer",
    page_icon="bar_chart",
    layout="wide",
)

st.title("Embedding Visualization")
st.markdown("Explore the semantic space of your research paper embeddings.")


def main():
    # Check if components are initialized
    if "vector_store" not in st.session_state or st.session_state.vector_store is None:
        st.warning("Components not initialized. Please go to the main page and click 'Initialize Components'.")
        st.stop()
    
    # Get all documents
    all_docs = st.session_state.vector_store.get_all_documents()
    
    if not all_docs or not all_docs.get("embeddings") or len(all_docs["embeddings"]) == 0:
        st.info("📭 No embeddings to visualize yet. Upload and process a document first!")
        st.markdown("Go to **Upload** page to add documents.")
        st.stop()
    
    embeddings = np.array(all_docs["embeddings"])
    documents = all_docs["documents"]
    metadatas = all_docs["metadatas"]
    
    # Stats bar
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Embeddings", len(embeddings))
    with col2:
        st.metric("Embedding Dimension", embeddings.shape[1])
    with col3:
        unique_sources = len(set(m.get("source", "unknown") for m in metadatas if m))
        st.metric("Documents", unique_sources)
    with col4:
        avg_chunk_len = int(np.mean([len(d) for d in documents]))
        st.metric("Avg Chunk Length", f"{avg_chunk_len} chars")
    
    st.markdown("---")
    
    # Visualization controls
    st.markdown("### Visualization Settings")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        method = st.selectbox(
            "Dimensionality Reduction",
            ["UMAP", "t-SNE", "PCA"],
            index=0,
            help="""
            **UMAP**: Best for preserving global structure, fast
            **t-SNE**: Good for local clusters, slower
            **PCA**: Fastest, linear projection
            """
        )
    
    with col2:
        dimensions = st.radio("Plot Dimensions", ["2D", "3D"], horizontal=True)
    
    with col3:
        # Get available metadata fields
        meta_fields = set()
        for m in metadatas:
            if m:
                meta_fields.update(m.keys())
        
        color_by = st.selectbox(
            "Color By",
            list(meta_fields) if meta_fields else ["None"],
            index=list(meta_fields).index("source") if "source" in meta_fields else 0
        )
    
    with col4:
        point_size = st.slider("Point Size", 3, 15, 8)
    
    # Advanced settings
    with st.expander("Advanced Settings"):
        adv_col1, adv_col2 = st.columns(2)
        
        with adv_col1:
            if method == "UMAP":
                n_neighbors = st.slider(
                    "UMAP n_neighbors",
                    5, min(50, len(embeddings) - 1),
                    min(15, len(embeddings) - 1),
                    help="Larger values = more global structure"
                )
                min_dist = st.slider(
                    "UMAP min_dist",
                    0.0, 1.0, 0.1,
                    help="Smaller = tighter clusters"
                )
            elif method == "t-SNE":
                perplexity = st.slider(
                    "t-SNE Perplexity",
                    5, min(50, len(embeddings) - 1),
                    min(30, len(embeddings) - 1),
                    help="Related to number of nearest neighbors"
                )
            else:
                st.info("PCA has no additional parameters")
        
        with adv_col2:
            colorscale = st.selectbox(
                "Color Scale",
                ["Viridis", "Plasma", "Inferno", "Turbo", "Rainbow", "Plotly"],
                index=0
            )
    
    # Generate button
    if st.button("Generate Visualization", type="primary", use_container_width=True):
        generate_visualization(
            embeddings, documents, metadatas,
            method, dimensions, color_by, point_size,
            locals()  # Pass all settings
        )
    
    # Embedding statistics section
    st.markdown("---")
    st.markdown("### Embedding Statistics")
    
    show_embedding_stats(embeddings, metadatas)


def generate_visualization(embeddings, documents, metadatas, method, dimensions, color_by, point_size, settings):
    """Generate and display the embedding visualization."""
    n_components = 3 if dimensions == "3D" else 2
    n_samples = len(embeddings)
    
    # Check minimum samples for dimensionality reduction
    if n_samples < 3:
        st.warning("Need at least 3 documents for visualization. Please upload more documents.")
        return
    
    with st.spinner(f"Computing {method} projection ({n_components}D)..."):
        try:
            # Perform dimensionality reduction
            if method == "UMAP":
                from umap import UMAP
                n_neighbors = max(2, settings.get("n_neighbors", min(15, n_samples - 1)))
                min_dist = settings.get("min_dist", 0.1)
                
                reducer = UMAP(
                    n_components=n_components,
                    n_neighbors=n_neighbors,
                    min_dist=min_dist,
                    random_state=42,
                    metric='cosine'
                )
                reduced = reducer.fit_transform(embeddings)
                
            elif method == "t-SNE":
                from sklearn.manifold import TSNE
                perplexity = max(5, settings.get("perplexity", min(30, (n_samples - 1) // 3)))
                
                reducer = TSNE(
                    n_components=n_components,
                    perplexity=perplexity,
                    random_state=42,
                    max_iter=1000
                )
                reduced = reducer.fit_transform(embeddings)
                
            else:  # PCA
                from sklearn.decomposition import PCA
                reducer = PCA(n_components=n_components)
                reduced = reducer.fit_transform(embeddings)
            
            # Prepare data for plotting
            color_values = []
            for meta in metadatas:
                if meta and color_by in meta:
                    color_values.append(str(meta[color_by]))
                else:
                    color_values.append("unknown")
            
            # Truncate documents for hover text
            hover_texts = []
            for i, doc in enumerate(documents):
                truncated = doc[:150].replace('\n', ' ')
                if len(doc) > 150:
                    truncated += "..."
                hover_texts.append(truncated)
            
            # Create plot
            if dimensions == "3D":
                df = pd.DataFrame({
                    'x': reduced[:, 0],
                    'y': reduced[:, 1],
                    'z': reduced[:, 2],
                    'color': color_values,
                    'text': hover_texts,
                    'index': list(range(len(documents)))
                })
                
                fig = px.scatter_3d(
                    df, x='x', y='y', z='z',
                    color='color',
                    custom_data=['text', 'index'],
                    title=f"Document Embeddings - {method} 3D Projection",
                    labels={'color': color_by},
                )
                
                fig.update_traces(
                    marker=dict(size=point_size),
                    hovertemplate="<b>%{customdata[0]}</b><br>Index: %{customdata[1]}<extra></extra>"
                )
                
            else:  # 2D
                df = pd.DataFrame({
                    'x': reduced[:, 0],
                    'y': reduced[:, 1],
                    'color': color_values,
                    'text': hover_texts,
                    'index': list(range(len(documents)))
                })
                
                fig = px.scatter(
                    df, x='x', y='y',
                    color='color',
                    custom_data=['text', 'index'],
                    title=f"Document Embeddings - {method} 2D Projection",
                    labels={'color': color_by},
                )
                
                fig.update_traces(
                    marker=dict(size=point_size),
                    hovertemplate="<b>%{customdata[0]}</b><br>Index: %{customdata[1]}<extra></extra>"
                )
            
            # Update layout
            fig.update_layout(
                height=700,
                template="plotly_white",
                legend=dict(
                    yanchor="top",
                    y=0.99,
                    xanchor="left",
                    x=1.02
                ),
                margin=dict(l=0, r=150, t=50, b=0),
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Show cluster analysis
            st.markdown("#### Cluster Analysis")
            analyze_clusters(reduced, color_values)
            
        except Exception as e:
            st.error(f"Error generating visualization: {str(e)}")
            import traceback
            with st.expander("Error Details"):
                st.code(traceback.format_exc())


def analyze_clusters(reduced_embeddings, labels):
    """Analyze and display cluster statistics."""
    from collections import Counter
    
    label_counts = Counter(labels)
    
    df = pd.DataFrame({
        'Cluster': list(label_counts.keys()),
        'Count': list(label_counts.values()),
        'Percentage': [f"{(c/len(labels)*100):.1f}%" for c in label_counts.values()]
    })
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.dataframe(df, hide_index=True, use_container_width=True)
    
    with col2:
        fig = px.pie(df, values='Count', names='Cluster', title='Distribution by Category')
        fig.update_traces(textposition='inside', textinfo='percent+label')
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)


def show_embedding_stats(embeddings, metadatas):
    """Display statistics about the embeddings."""
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Distance Distribution")
        
        # Calculate pairwise distances (sample if too many)
        if len(embeddings) > 100:
            indices = np.random.choice(len(embeddings), 100, replace=False)
            sample = embeddings[indices]
        else:
            sample = embeddings
        
        # Calculate cosine distances
        from sklearn.metrics.pairwise import cosine_distances
        distances = cosine_distances(sample).flatten()
        distances = distances[distances > 0]  # Remove self-distances
        
        fig = px.histogram(
            x=distances,
            nbins=50,
            title="Pairwise Cosine Distances",
            labels={'x': 'Distance', 'y': 'Count'}
        )
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("#### Embedding Norms")
        
        # Calculate norms
        norms = np.linalg.norm(embeddings, axis=1)
        
        fig = px.histogram(
            x=norms,
            nbins=30,
            title="Embedding L2 Norms",
            labels={'x': 'Norm', 'y': 'Count'}
        )
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
    
    # Summary stats
    st.markdown("#### Summary Statistics")
    stats_df = pd.DataFrame({
        'Metric': ['Mean Norm', 'Std Norm', 'Min Distance', 'Max Distance', 'Mean Distance'],
        'Value': [
            f"{np.mean(norms):.4f}",
            f"{np.std(norms):.4f}",
            f"{np.min(distances):.4f}",
            f"{np.max(distances):.4f}",
            f"{np.mean(distances):.4f}",
        ]
    })
    st.dataframe(stats_df, hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()
