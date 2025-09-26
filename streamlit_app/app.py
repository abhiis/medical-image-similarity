#!/usr/bin/env python3
"""
Medical Image Similarity Search - Streamlit App
Interactive web interface for medical image similarity search
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys
import time

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

# Import our modules
from src.similarity_search import MedicalImageSearchEngine, SearchQuery
from src.vector_database import MedicalImageVectorDatabase

# Page configuration
st.set_page_config(
    page_title="Medical Image Similarity Search",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .search-result {
        border: 1px solid #ddd;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 0.5rem 0;
        background-color: #fafafa;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_search_engine():
    """Load the search engine (cached)"""
    try:
        search_engine = MedicalImageSearchEngine()
        return search_engine
    except Exception as e:
        st.error(f"Error loading search engine: {e}")
        return None

@st.cache_data
def load_database_stats():
    """Load database statistics (cached)"""
    try:
        vector_db = MedicalImageVectorDatabase()
        stats = vector_db.get_collection_stats()
        return stats
    except Exception as e:
        st.error(f"Error loading database stats: {e}")
        return {}

def main():
    """Main Streamlit app"""
    
    # Header
    st.markdown('<h1 class="main-header">🏥 Medical Image Similarity Search</h1>', unsafe_allow_html=True)
    
    # Load search engine
    search_engine = load_search_engine()
    if search_engine is None:
        st.error("Failed to load search engine. Please check the database setup.")
        return
    
    # Sidebar
    with st.sidebar:
        st.header("🔧 Search Configuration")
        
        # Search parameters
        top_k = st.slider("Number of Results", min_value=1, max_value=20, value=10)
        similarity_threshold = st.slider("Similarity Threshold", min_value=0.0, max_value=1.0, value=0.3, step=0.1)
        similarity_metric = st.selectbox("Similarity Metric", ["cosine", "euclidean", "dot_product"])
        
        # Filters
        st.subheader("🎯 Filters")
        use_filters = st.checkbox("Enable Filters")
        
        if use_filters:
            image_type = st.selectbox("Image Type", ["", "xray", "mri", "ct", "ultrasound", "pathology"])
            body_part = st.selectbox("Body Part", ["", "chest", "brain", "spine", "abdomen", "heart", "lung", "liver", "kidney"])
            diagnosis = st.selectbox("Diagnosis", ["", "normal", "pneumonia", "fracture", "tumor", "inflammation", "abnormal"])
            min_quality = st.slider("Minimum Quality Score", min_value=0.0, max_value=1.0, value=0.0, step=0.1)
        else:
            image_type = body_part = diagnosis = ""
            min_quality = 0.0
    
    # Main content
    tab1, tab2, tab3, tab4 = st.tabs(["🔍 Search", "📊 Analytics", "🗄️ Database", "ℹ️ About"])
    
    with tab1:
        st.header("🔍 Image Similarity Search")
        
        # Search interface
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Upload Query Image")
            
            # File upload
            uploaded_file = st.file_uploader(
                "Choose an image file",
                type=['jpg', 'jpeg', 'png', 'tiff', 'bmp'],
                help="Upload a medical image to find similar images"
            )
            
            # Or use sample image
            use_sample = st.checkbox("Use Sample Image")
            if use_sample:
                # Create a sample medical-like image
                sample_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
                # Add some structure
                import cv2
                cv2.circle(sample_image, (112, 112), 50, (200, 200, 200), -1)
                cv2.circle(sample_image, (112, 112), 30, (150, 150, 150), -1)
                st.image(sample_image, caption="Sample Medical Image", use_column_width=True)
                query_image = sample_image
            elif uploaded_file is not None:
                query_image = Image.open(uploaded_file)
                st.image(query_image, caption="Uploaded Image", use_column_width=True)
            else:
                query_image = None
        
        with col2:
            st.subheader("Search Results")
            
            if query_image is not None:
                # Prepare search query
                filters = {}
                if use_filters:
                    if image_type:
                        filters["image_type"] = image_type
                    if body_part:
                        filters["body_part"] = body_part
                    if diagnosis:
                        filters["diagnosis"] = diagnosis
                    if min_quality > 0:
                        filters["quality_score"] = {"$gte": min_quality}
                
                # Perform search
                if st.button("🔍 Search Similar Images", type="primary"):
                    with st.spinner("Searching for similar images..."):
                        start_time = time.time()
                        
                        query = SearchQuery(
                            query_image=query_image,
                            top_k=top_k,
                            similarity_threshold=similarity_threshold,
                            filters=filters if filters else None,
                            similarity_metric=similarity_metric
                        )
                        
                        response = search_engine.search(query)
                        search_time = time.time() - start_time
                        
                        # Display results
                        if response.results:
                            st.success(f"Found {len(response.results)} similar images in {search_time:.3f}s")
                            
                            # Display top results
                            for i, result in enumerate(response.results[:5]):  # Show top 5
                                with st.expander(f"Result {i+1}: {result.image_id} (Similarity: {result.similarity_score:.3f})"):
                                    col_a, col_b = st.columns([1, 2])
                                    
                                    with col_a:
                                        # Create placeholder image (in real app, would load actual image)
                                        placeholder_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
                                        st.image(placeholder_image, caption=f"Image {result.image_id}")
                                    
                                    with col_b:
                                        st.write("**Metadata:**")
                                        for key, value in result.metadata.items():
                                            st.write(f"• **{key}**: {value}")
                                    
                                    st.write(f"**Similarity Score**: {result.similarity_score:.3f}")
                                    st.write(f"**Distance**: {result.distance:.3f}")
                            
                            # Show all results in a table
                            if len(response.results) > 5:
                                st.subheader("All Results")
                                results_data = []
                                for result in response.results:
                                    results_data.append({
                                        "Image ID": result.image_id,
                                        "Similarity": f"{result.similarity_score:.3f}",
                                        "Image Type": result.metadata.get("image_type", "N/A"),
                                        "Body Part": result.metadata.get("body_part", "N/A"),
                                        "Diagnosis": result.metadata.get("diagnosis", "N/A"),
                                        "Quality": f"{result.metadata.get('quality_score', 0):.3f}"
                                    })
                                
                                results_df = pd.DataFrame(results_data)
                                st.dataframe(results_df, use_container_width=True)
                        else:
                            st.warning("No similar images found with the current criteria.")
                            
                            # Show search metadata
                            st.info(f"Search completed in {search_time:.3f}s")
                            st.json(response.query_metadata)
            else:
                st.info("Please upload an image or use the sample image to perform a search.")
    
    with tab2:
        st.header("📊 Search Analytics")
        
        # Get analytics
        analytics = search_engine.get_search_analytics()
        
        if analytics and "error" not in analytics:
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Total Images", analytics["collection_stats"].get("total_images", 0))
            
            with col2:
                quality_stats = analytics.get("quality_statistics", {})
                st.metric("Average Quality", f"{quality_stats.get('mean', 0):.3f}")
            
            with col3:
                st.metric("Image Types", len(analytics.get("image_type_distribution", {})))
            
            # Visualizations
            col1, col2 = st.columns(2)
            
            with col1:
                # Image type distribution
                if analytics.get("image_type_distribution"):
                    fig = px.pie(
                        values=list(analytics["image_type_distribution"].values()),
                        names=list(analytics["image_type_distribution"].keys()),
                        title="Image Type Distribution"
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Body part distribution
                if analytics.get("body_part_distribution"):
                    fig = px.bar(
                        x=list(analytics["body_part_distribution"].keys()),
                        y=list(analytics["body_part_distribution"].values()),
                        title="Body Part Distribution"
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            # Quality distribution
            if analytics.get("quality_statistics"):
                quality_stats = analytics["quality_statistics"]
                st.subheader("Quality Statistics")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Mean", f"{quality_stats.get('mean', 0):.3f}")
                with col2:
                    st.metric("Std Dev", f"{quality_stats.get('std', 0):.3f}")
                with col3:
                    st.metric("Min", f"{quality_stats.get('min', 0):.3f}")
                with col4:
                    st.metric("Max", f"{quality_stats.get('max', 0):.3f}")
        else:
            st.error("No analytics data available")
    
    with tab3:
        st.header("🗄️ Database Information")
        
        # Database stats
        stats = load_database_stats()
        
        if stats and "error" not in stats:
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Database Statistics")
                st.metric("Total Images", stats.get("total_images", 0))
                st.metric("Collection Name", stats.get("collection_name", "N/A"))
                st.metric("Database Path", stats.get("database_path", "N/A"))
            
            with col2:
                st.subheader("Metadata Fields")
                if stats.get("sample_metadata_keys"):
                    for key in stats["sample_metadata_keys"]:
                        st.write(f"• {key}")
                else:
                    st.write("No metadata available")
            
            # Database operations
            st.subheader("Database Operations")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if st.button("🔄 Refresh Stats"):
                    st.rerun()
            
            with col2:
                if st.button("📊 Get Analytics"):
                    analytics = search_engine.get_search_analytics()
                    st.json(analytics)
            
            with col3:
                if st.button("⚡ Benchmark Performance"):
                    with st.spinner("Running benchmark..."):
                        benchmark = search_engine.benchmark_search_performance(n_queries=5)
                        if "error" not in benchmark:
                            st.success(f"Average search time: {benchmark['average_search_time']:.3f}s")
                        else:
                            st.error("Benchmark failed")
        else:
            st.error("No database information available")
    
    with tab4:
        st.header("ℹ️ About This Application")
        
        st.markdown("""
        ## 🏥 Medical Image Similarity Search
        
        This application demonstrates advanced vector database operations for medical image similarity search using:
        
        ### 🔧 Technology Stack
        - **Vector Database**: ChromaDB for efficient similarity search
        - **Embedding Models**: ResNet50, Vision Transformer, CLIP
        - **Image Processing**: OpenCV, PIL, scikit-image
        - **Web Interface**: Streamlit for interactive search
        - **Visualization**: Plotly for analytics and insights
        
        ### 🎯 Key Features
        - **Real-time Search**: Fast similarity search with multiple metrics
        - **Advanced Filtering**: Filter by image type, body part, diagnosis, quality
        - **Multi-modal Search**: Combine image and text queries
        - **Analytics Dashboard**: Comprehensive search and database analytics
        - **Performance Monitoring**: Search time and accuracy metrics
        
        ### 🏥 Healthcare Applications
        - **Diagnostic Support**: Find similar cases for medical diagnosis
        - **Quality Assessment**: Identify high-quality medical images
        - **Case Retrieval**: Fast retrieval of similar medical cases
        - **Research Support**: Analyze patterns in medical image datasets
        
        ### 📊 Search Metrics
        - **Cosine Similarity**: Default metric for vector comparison
        - **Euclidean Distance**: Alternative distance metric
        - **Dot Product**: For specific use cases
        - **Quality Filtering**: Filter by image quality scores
        
        ### 🚀 Performance Features
        - **Caching**: Optimized search performance
        - **Batch Processing**: Efficient bulk operations
        - **Real-time Updates**: Live database statistics
        - **Scalable Architecture**: Handles large medical image datasets
        
        ---
        
        **Built for Data Science Interview Preparation**  
        Demonstrating vector database expertise and healthcare AI applications.
        """)

if __name__ == "__main__":
    main()
