#!/usr/bin/env python3
"""
Medical Image Similarity Search Engine
Advanced similarity search with multiple algorithms and filtering options
"""

import numpy as np
import pandas as pd
from pathlib import Path
import logging
from typing import List, Dict, Tuple, Optional, Union, Any
import time
from dataclasses import dataclass
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from sklearn.neighbors import NearestNeighbors
import cv2
from PIL import Image

# Import our modules
from .vector_database import MedicalImageVectorDatabase, SearchResult
from .embedding_generator import MedicalImageEmbeddingGenerator
from .image_processor import MedicalImageProcessor

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class SearchQuery:
    """Search query parameters"""
    query_image: Union[str, Path, np.ndarray, Image.Image]
    top_k: int = 10
    similarity_threshold: float = 0.0
    filters: Dict[str, Any] = None
    similarity_metric: str = "cosine"  # cosine, euclidean, dot_product
    include_metadata: bool = True

@dataclass
class SearchResponse:
    """Response from similarity search"""
    query_id: str
    results: List[SearchResult]
    search_time: float
    total_results: int
    query_metadata: Dict[str, Any]

class MedicalImageSearchEngine:
    """Advanced medical image similarity search engine"""
    
    def __init__(self, 
                 db_path: str = "data/chroma_db",
                 collection_name: str = "medical_images",
                 embedding_model: str = "resnet50"):
        """Initialize search engine"""
        self.db_path = db_path
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        
        # Initialize components
        self.vector_db = MedicalImageVectorDatabase(db_path, collection_name)
        self.embedding_generator = MedicalImageEmbeddingGenerator(embedding_model)
        self.image_processor = MedicalImageProcessor()
        
        logger.info("Initializing MedicalImageSearchEngine...")
        logger.info(f"Database: {db_path}")
        logger.info(f"Collection: {collection_name}")
        logger.info(f"Embedding model: {embedding_model}")
    
    def search(self, query: SearchQuery) -> SearchResponse:
        """Perform similarity search"""
        start_time = time.time()
        
        try:
            logger.info(f"Starting similarity search (top_k={query.top_k}, threshold={query.similarity_threshold})")
            
            # Generate query embedding
            embedding_result = self.embedding_generator.generate_embedding(
                query.query_image, 
                f"query_{int(time.time())}"
            )
            
            # Perform vector search
            search_results = self.vector_db.search_similar(
                query_embedding=embedding_result.embedding,
                top_k=query.top_k,
                similarity_threshold=query.similarity_threshold,
                filters=query.filters
            )
            
            # Apply additional similarity metrics if needed
            if query.similarity_metric != "cosine":
                search_results = self._apply_similarity_metric(
                    search_results, 
                    embedding_result.embedding, 
                    query.similarity_metric
                )
            
            search_time = time.time() - start_time
            
            # Create response
            response = SearchResponse(
                query_id=embedding_result.image_id,
                results=search_results,
                search_time=search_time,
                total_results=len(search_results),
                query_metadata={
                    "embedding_model": embedding_result.model_name,
                    "embedding_dim": embedding_result.embedding_dim,
                    "processing_time": embedding_result.processing_time,
                    "similarity_metric": query.similarity_metric
                }
            )
            
            logger.info(f"Search completed in {search_time:.3f}s, found {len(search_results)} results")
            return response
            
        except Exception as e:
            logger.error(f"Error in similarity search: {e}")
            return SearchResponse(
                query_id=f"error_{int(time.time())}",
                results=[],
                search_time=time.time() - start_time,
                total_results=0,
                query_metadata={"error": str(e)}
            )
    
    def _apply_similarity_metric(self, results: List[SearchResult], 
                               query_embedding: np.ndarray,
                               metric: str) -> List[SearchResult]:
        """Apply additional similarity metrics"""
        try:
            if not results:
                return results
            
            # Get embeddings for all results
            result_embeddings = []
            for result in results:
                # Get embedding from database
                metadata = self.vector_db.get_image_metadata(result.image_id)
                if metadata and 'embedding' in metadata:
                    result_embeddings.append(np.array(metadata['embedding']))
                else:
                    # Fallback to dummy embedding
                    result_embeddings.append(np.random.randn(len(query_embedding)))
            
            result_embeddings = np.array(result_embeddings)
            query_embedding = query_embedding.reshape(1, -1)
            
            # Calculate similarity based on metric
            if metric == "euclidean":
                distances = euclidean_distances(query_embedding, result_embeddings)[0]
                similarities = 1.0 / (1.0 + distances)  # Convert distance to similarity
            elif metric == "dot_product":
                similarities = np.dot(query_embedding, result_embeddings.T)[0]
                # Normalize to 0-1 range
                similarities = (similarities - similarities.min()) / (similarities.max() - similarities.min())
            else:
                # Default to cosine similarity
                similarities = cosine_similarity(query_embedding, result_embeddings)[0]
            
            # Update results with new similarity scores
            for i, result in enumerate(results):
                result.similarity_score = float(similarities[i])
                result.distance = 1.0 - similarities[i]  # Convert similarity to distance
            
            # Sort by similarity score
            results.sort(key=lambda x: x.similarity_score, reverse=True)
            
            return results
            
        except Exception as e:
            logger.error(f"Error applying similarity metric: {e}")
            return results
    
    def search_by_image_type(self, query_image: Union[str, Path, np.ndarray, Image.Image],
                           image_type: str, top_k: int = 10) -> SearchResponse:
        """Search for similar images of specific type"""
        query = SearchQuery(
            query_image=query_image,
            top_k=top_k,
            filters={"image_type": image_type}
        )
        return self.search(query)
    
    def search_by_diagnosis(self, query_image: Union[str, Path, np.ndarray, Image.Image],
                          diagnosis: str, top_k: int = 10) -> SearchResponse:
        """Search for similar images with specific diagnosis"""
        query = SearchQuery(
            query_image=query_image,
            top_k=top_k,
            filters={"diagnosis": diagnosis}
        )
        return self.search(query)
    
    def search_by_body_part(self, query_image: Union[str, Path, np.ndarray, Image.Image],
                          body_part: str, top_k: int = 10) -> SearchResponse:
        """Search for similar images of specific body part"""
        query = SearchQuery(
            query_image=query_image,
            top_k=top_k,
            filters={"body_part": body_part}
        )
        return self.search(query)
    
    def search_high_quality(self, query_image: Union[str, Path, np.ndarray, Image.Image],
                          quality_threshold: float = 0.8, top_k: int = 10) -> SearchResponse:
        """Search for similar high-quality images"""
        query = SearchQuery(
            query_image=query_image,
            top_k=top_k,
            filters={"quality_score": {"$gte": quality_threshold}}
        )
        return self.search(query)
    
    def multi_modal_search(self, query_image: Union[str, Path, np.ndarray, Image.Image],
                         query_text: str = None, top_k: int = 10) -> SearchResponse:
        """Multi-modal search combining image and text"""
        try:
            # Start with image-based search
            image_query = SearchQuery(
                query_image=query_image,
                top_k=top_k * 2  # Get more results for filtering
            )
            response = self.search(image_query)
            
            # If text query provided, filter results
            if query_text:
                filtered_results = []
                for result in response.results:
                    metadata = result.metadata
                    
                    # Simple text matching (could be enhanced with NLP)
                    text_match = False
                    if query_text.lower() in metadata.get('diagnosis', '').lower():
                        text_match = True
                    elif query_text.lower() in metadata.get('body_part', '').lower():
                        text_match = True
                    elif query_text.lower() in metadata.get('image_type', '').lower():
                        text_match = True
                    
                    if text_match:
                        filtered_results.append(result)
                
                # Update response with filtered results
                response.results = filtered_results[:top_k]
                response.total_results = len(filtered_results)
            
            return response
            
        except Exception as e:
            logger.error(f"Error in multi-modal search: {e}")
            return SearchResponse(
                query_id=f"error_{int(time.time())}",
                results=[],
                search_time=0.0,
                total_results=0,
                query_metadata={"error": str(e)}
            )
    
    def get_search_analytics(self, limit: int = 100) -> Dict[str, Any]:
        """Get search analytics and statistics"""
        try:
            # Get collection stats
            stats = self.vector_db.get_collection_stats()
            
            # Get sample of images for analysis
            sample_results = self.vector_db.search_by_metadata({}, top_k=limit)
            
            if not sample_results:
                return {"error": "No data available for analytics"}
            
            # Analyze image types
            image_types = {}
            body_parts = {}
            diagnoses = {}
            quality_scores = []
            
            for result in sample_results:
                metadata = result['metadata']
                
                # Count image types
                img_type = metadata.get('image_type', 'unknown')
                image_types[img_type] = image_types.get(img_type, 0) + 1
                
                # Count body parts
                body_part = metadata.get('body_part', 'unknown')
                body_parts[body_part] = body_parts.get(body_part, 0) + 1
                
                # Count diagnoses
                diagnosis = metadata.get('diagnosis', 'unknown')
                diagnoses[diagnosis] = diagnoses.get(diagnosis, 0) + 1
                
                # Collect quality scores
                quality_score = metadata.get('quality_score', 0.0)
                if isinstance(quality_score, (int, float)):
                    quality_scores.append(quality_score)
            
            analytics = {
                "collection_stats": stats,
                "image_type_distribution": image_types,
                "body_part_distribution": body_parts,
                "diagnosis_distribution": diagnoses,
                "quality_statistics": {
                    "mean": np.mean(quality_scores) if quality_scores else 0.0,
                    "std": np.std(quality_scores) if quality_scores else 0.0,
                    "min": np.min(quality_scores) if quality_scores else 0.0,
                    "max": np.max(quality_scores) if quality_scores else 0.0,
                    "count": len(quality_scores)
                },
                "total_analyzed": len(sample_results)
            }
            
            return analytics
            
        except Exception as e:
            logger.error(f"Error getting search analytics: {e}")
            return {"error": str(e)}
    
    def benchmark_search_performance(self, n_queries: int = 10) -> Dict[str, Any]:
        """Benchmark search performance"""
        try:
            logger.info(f"Benchmarking search performance with {n_queries} queries...")
            
            # Get sample images for benchmarking
            sample_results = self.vector_db.search_by_metadata({}, top_k=n_queries)
            
            if not sample_results:
                return {"error": "No data available for benchmarking"}
            
            search_times = []
            result_counts = []
            
            for i, result in enumerate(sample_results[:n_queries]):
                # Create test query
                test_image = np.random.randn(224, 224, 3)  # Dummy image
                query = SearchQuery(
                    query_image=test_image,
                    top_k=10
                )
                
                # Perform search and measure time
                start_time = time.time()
                response = self.search(query)
                search_time = time.time() - start_time
                
                search_times.append(search_time)
                result_counts.append(response.total_results)
                
                if (i + 1) % 5 == 0:
                    logger.info(f"Completed {i + 1}/{n_queries} benchmark queries")
            
            benchmark_results = {
                "total_queries": n_queries,
                "average_search_time": np.mean(search_times),
                "median_search_time": np.median(search_times),
                "min_search_time": np.min(search_times),
                "max_search_time": np.max(search_times),
                "std_search_time": np.std(search_times),
                "average_results_per_query": np.mean(result_counts),
                "search_times": search_times,
                "result_counts": result_counts
            }
            
            logger.info(f"Benchmark completed. Average search time: {benchmark_results['average_search_time']:.3f}s")
            return benchmark_results
            
        except Exception as e:
            logger.error(f"Error in benchmark: {e}")
            return {"error": str(e)}

def main():
    """Test the similarity search engine"""
    # Initialize search engine
    search_engine = MedicalImageSearchEngine()
    
    # Create test query
    test_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    query = SearchQuery(
        query_image=test_image,
        top_k=5,
        similarity_threshold=0.5
    )
    
    # Perform search
    response = search_engine.search(query)
    
    print("✅ Similarity search test completed!")
    print(f"Query ID: {response.query_id}")
    print(f"Search time: {response.search_time:.3f}s")
    print(f"Results found: {response.total_results}")
    print(f"Query metadata: {response.query_metadata}")
    
    # Test analytics
    analytics = search_engine.get_search_analytics()
    print(f"Analytics: {analytics}")

if __name__ == "__main__":
    main()
