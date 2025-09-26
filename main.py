#!/usr/bin/env python3
"""
Medical Image Similarity Search - Main Pipeline
Complete pipeline: Image Generation → Embedding Generation → Vector Database → Search
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging
import warnings
import time
warnings.filterwarnings('ignore')

# Import our custom modules
from src.image_processor import MedicalImageProcessor, ImageMetadata
from src.embedding_generator import MedicalImageEmbeddingGenerator
from src.vector_database import MedicalImageVectorDatabase
from src.similarity_search import MedicalImageSearchEngine, SearchQuery

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class MedicalImageSimilarityPipeline:
    """Complete pipeline for medical image similarity search"""
    
    def __init__(self, 
                 data_dir: str = "data", 
                 models_dir: str = "models",
                 db_path: str = "data/chroma_db",
                 embedding_model: str = "resnet50"):
        """Initialize the complete pipeline"""
        self.data_dir = Path(data_dir)
        self.models_dir = Path(models_dir)
        self.db_path = db_path
        self.embedding_model = embedding_model
        
        # Create directories
        self.data_dir.mkdir(exist_ok=True)
        self.models_dir.mkdir(exist_ok=True)
        
        # Initialize components
        self.image_processor = MedicalImageProcessor()
        self.embedding_generator = MedicalImageEmbeddingGenerator(embedding_model)
        self.vector_db = MedicalImageVectorDatabase(db_path)
        self.search_engine = MedicalImageSearchEngine(db_path, embedding_model=embedding_model)
        
        # Data storage
        self.metadata_df = None
        self.embedding_results = None
        self.search_results = None
        
        logger.info("Initializing MedicalImageSimilarityPipeline...")
        logger.info(f"Data directory: {self.data_dir}")
        logger.info(f"Models directory: {self.models_dir}")
        logger.info(f"Database path: {self.db_path}")
        logger.info(f"Embedding model: {embedding_model}")
    
    def generate_synthetic_images(self, n_images: int = 100, save_data: bool = True) -> pd.DataFrame:
        """Generate synthetic medical images"""
        logger.info(f"🏥 Generating {n_images} synthetic medical images...")
        
        # Generate images and metadata
        metadata_list = self.image_processor.generate_synthetic_medical_images(
            n_images=n_images,
            output_dir=str(self.data_dir / "raw_images")
        )
        
        # Convert to DataFrame
        self.metadata_df = self.image_processor.save_metadata(
            metadata_list,
            str(self.data_dir / "metadata.csv")
        )
        
        if save_data:
            logger.info(f"💾 Images and metadata saved to {self.data_dir}")
        
        # Display summary
        self._display_image_generation_summary()
        
        return self.metadata_df
    
    def generate_embeddings(self, metadata_df: pd.DataFrame = None) -> list:
        """Generate embeddings for all images"""
        logger.info("🔮 Generating embeddings for medical images...")
        
        if metadata_df is None:
            metadata_df = self.metadata_df
        
        if metadata_df is None:
            raise ValueError("No metadata available. Please generate images first.")
        
        # Generate embeddings
        self.embedding_results = self.embedding_generator.generate_embeddings_from_metadata(
            metadata_df,
            str(self.data_dir / "raw_images")
        )
        
        # Save embeddings
        embedding_info = self.embedding_generator.save_embeddings(
            self.embedding_results,
            str(self.models_dir / "embeddings")
        )
        
        logger.info(f"💾 Embeddings saved to {embedding_info['embeddings_dir']}")
        
        # Display summary
        self._display_embedding_summary()
        
        return self.embedding_results
    
    def build_vector_database(self, embedding_results: list = None, 
                            metadata_df: pd.DataFrame = None) -> bool:
        """Build vector database from embeddings"""
        logger.info("🗄️ Building vector database...")
        
        if embedding_results is None:
            embedding_results = self.embedding_results
        
        if metadata_df is None:
            metadata_df = self.metadata_df
        
        if embedding_results is None or metadata_df is None:
            raise ValueError("No embeddings or metadata available. Please generate them first.")
        
        # Add embeddings to vector database
        success = self.vector_db.add_embeddings_from_results(embedding_results, metadata_df)
        
        if success:
            # Get database stats
            stats = self.vector_db.get_collection_stats()
            logger.info(f"✅ Vector database built successfully!")
            logger.info(f"Total images: {stats.get('total_images', 0)}")
            
            # Display summary
            self._display_database_summary(stats)
        else:
            logger.error("❌ Failed to build vector database")
        
        return success
    
    def perform_similarity_search(self, n_test_queries: int = 5) -> dict:
        """Perform similarity search tests"""
        logger.info(f"🔍 Performing {n_test_queries} similarity search tests...")
        
        # Get sample images for testing
        sample_results = self.vector_db.search_by_metadata({}, top_k=n_test_queries)
        
        if not sample_results:
            logger.warning("No images available for search testing")
            return {}
        
        search_results = {}
        
        for i, result in enumerate(sample_results[:n_test_queries]):
            try:
                # Create test query
                test_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
                query = SearchQuery(
                    query_image=test_image,
                    top_k=5,
                    similarity_threshold=0.3
                )
                
                # Perform search
                response = self.search_engine.search(query)
                
                search_results[f"query_{i}"] = {
                    "query_id": response.query_id,
                    "search_time": response.search_time,
                    "results_found": response.total_results,
                    "top_similarity": response.results[0].similarity_score if response.results else 0.0
                }
                
                logger.info(f"Query {i+1}: Found {response.total_results} results in {response.search_time:.3f}s")
                
            except Exception as e:
                logger.error(f"Error in search query {i}: {e}")
                continue
        
        self.search_results = search_results
        
        # Display summary
        self._display_search_summary()
        
        return search_results
    
    def run_complete_pipeline(self, n_images: int = 100, n_test_queries: int = 5) -> dict:
        """Run the complete medical image similarity pipeline"""
        logger.info("🚀 Starting complete medical image similarity pipeline...")
        
        start_time = time.time()
        
        try:
            # Step 1: Generate synthetic images
            metadata_df = self.generate_synthetic_images(n_images)
            
            # Step 2: Generate embeddings
            embedding_results = self.generate_embeddings(metadata_df)
            
            # Step 3: Build vector database
            db_success = self.build_vector_database(embedding_results, metadata_df)
            
            if not db_success:
                raise Exception("Failed to build vector database")
            
            # Step 4: Perform similarity search tests
            search_results = self.perform_similarity_search(n_test_queries)
            
            # Step 5: Get analytics
            analytics = self.search_engine.get_search_analytics()
            
            total_time = time.time() - start_time
            
            logger.info("✅ Complete pipeline finished successfully!")
            logger.info(f"Total execution time: {total_time:.2f}s")
            
            return {
                'metadata_df': metadata_df,
                'embedding_results': embedding_results,
                'search_results': search_results,
                'analytics': analytics,
                'execution_time': total_time
            }
            
        except Exception as e:
            logger.error(f"❌ Pipeline failed: {str(e)}")
            raise
    
    def _display_image_generation_summary(self):
        """Display image generation summary"""
        print("\n" + "="*80)
        print("🏥 IMAGE GENERATION SUMMARY")
        print("="*80)
        print(f"Total Images Generated: {len(self.metadata_df):,}")
        print(f"Image Types: {self.metadata_df['image_type'].nunique()}")
        print(f"Body Parts: {self.metadata_df['body_part'].nunique()}")
        print(f"Diagnoses: {self.metadata_df['diagnosis'].nunique()}")
        
        print(f"\n📊 Image Type Distribution:")
        type_counts = self.metadata_df['image_type'].value_counts()
        for img_type, count in type_counts.items():
            print(f"   • {img_type}: {count} ({count/len(self.metadata_df):.1%})")
        
        print(f"\n📈 Quality Statistics:")
        print(f"   • Average Quality: {self.metadata_df['quality_score'].mean():.3f}")
        print(f"   • Quality Range: {self.metadata_df['quality_score'].min():.3f} - {self.metadata_df['quality_score'].max():.3f}")
    
    def _display_embedding_summary(self):
        """Display embedding generation summary"""
        print("\n" + "="*80)
        print("🔮 EMBEDDING GENERATION SUMMARY")
        print("="*80)
        print(f"Total Embeddings: {len(self.embedding_results):,}")
        print(f"Model Used: {self.embedding_results[0].model_name if self.embedding_results else 'N/A'}")
        print(f"Embedding Dimension: {self.embedding_results[0].embedding_dim if self.embedding_results else 'N/A'}")
        
        if self.embedding_results:
            processing_times = [result.processing_time for result in self.embedding_results]
            print(f"\n⏱️ Processing Statistics:")
            print(f"   • Average Time: {np.mean(processing_times):.3f}s")
            print(f"   • Total Time: {np.sum(processing_times):.2f}s")
            print(f"   • Fastest: {np.min(processing_times):.3f}s")
            print(f"   • Slowest: {np.max(processing_times):.3f}s")
    
    def _display_database_summary(self, stats: dict):
        """Display vector database summary"""
        print("\n" + "="*80)
        print("🗄️ VECTOR DATABASE SUMMARY")
        print("="*80)
        print(f"Total Images: {stats.get('total_images', 0):,}")
        print(f"Collection: {stats.get('collection_name', 'N/A')}")
        print(f"Database Path: {stats.get('database_path', 'N/A')}")
        
        if stats.get('sample_metadata_keys'):
            print(f"\n📋 Metadata Fields:")
            for key in stats['sample_metadata_keys']:
                print(f"   • {key}")
    
    def _display_search_summary(self):
        """Display search results summary"""
        print("\n" + "="*80)
        print("🔍 SIMILARITY SEARCH SUMMARY")
        print("="*80)
        
        if not self.search_results:
            print("No search results available")
            return
        
        search_times = [result['search_time'] for result in self.search_results.values()]
        result_counts = [result['results_found'] for result in self.search_results.values()]
        top_similarities = [result['top_similarity'] for result in self.search_results.values()]
        
        print(f"Total Test Queries: {len(self.search_results)}")
        print(f"Average Search Time: {np.mean(search_times):.3f}s")
        print(f"Average Results Found: {np.mean(result_counts):.1f}")
        print(f"Average Top Similarity: {np.mean(top_similarities):.3f}")
        
        print(f"\n🎯 Search Performance:")
        print(f"   • Fastest Search: {np.min(search_times):.3f}s")
        print(f"   • Slowest Search: {np.max(search_times):.3f}s")
        print(f"   • Most Results: {np.max(result_counts)}")
        print(f"   • Highest Similarity: {np.max(top_similarities):.3f}")

def main():
    """Run the complete medical image similarity search pipeline"""
    print("🏥 MEDICAL IMAGE SIMILARITY SEARCH PIPELINE")
    print("="*80)
    print("This pipeline demonstrates:")
    print("• Vector database operations with ChromaDB")
    print("• Medical image processing and embedding generation")
    print("• Advanced similarity search algorithms")
    print("• Healthcare-specific image analysis")
    print("• Real-time search performance optimization")
    print("="*80)
    
    # Initialize pipeline
    pipeline = MedicalImageSimilarityPipeline()
    
    # Run complete pipeline
    results = pipeline.run_complete_pipeline(
        n_images=50,  # Smaller dataset for faster execution
        n_test_queries=3  # Fewer test queries for faster execution
    )
    
    print("\n🎉 PIPELINE COMPLETED SUCCESSFULLY!")
    print("📁 Check the 'data' and 'models' directories for outputs")
    print("🗄️ Vector database available for real-time search")
    print("🔍 Use the search engine for similarity queries")
    
    return results

if __name__ == "__main__":
    results = main()
