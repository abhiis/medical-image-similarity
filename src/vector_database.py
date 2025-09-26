#!/usr/bin/env python3
"""
Medical Image Vector Database
Manages ChromaDB operations for medical image similarity search
"""

import chromadb
from chromadb.config import Settings
import numpy as np
import pandas as pd
from pathlib import Path
import logging
from typing import List, Dict, Tuple, Optional, Union, Any
import json
import pickle
from dataclasses import dataclass
import uuid
from datetime import datetime

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class SearchResult:
    """Result of similarity search"""
    image_id: str
    similarity_score: float
    metadata: Dict[str, Any]
    distance: float

class MedicalImageVectorDatabase:
    """Manages vector database operations for medical images"""
    
    def __init__(self, db_path: str = "data/chroma_db", collection_name: str = "medical_images"):
        """Initialize vector database"""
        self.db_path = Path(db_path)
        self.collection_name = collection_name
        self.client = None
        self.collection = None
        
        logger.info(f"Initializing MedicalImageVectorDatabase")
        logger.info(f"Database path: {self.db_path}")
        logger.info(f"Collection name: {collection_name}")
        
        self._initialize_database()
    
    def _initialize_database(self):
        """Initialize ChromaDB client and collection"""
        try:
            # Create database directory
            self.db_path.mkdir(parents=True, exist_ok=True)
            
            # Initialize ChromaDB client
            self.client = chromadb.PersistentClient(
                path=str(self.db_path),
                settings=Settings(
                    anonymized_telemetry=False,
                    allow_reset=True
                )
            )
            
            # Get or create collection
            try:
                self.collection = self.client.get_collection(name=self.collection_name)
                logger.info(f"Loaded existing collection: {self.collection_name}")
            except:
                self.collection = self.client.create_collection(
                    name=self.collection_name,
                    metadata={"description": "Medical image embeddings for similarity search"}
                )
                logger.info(f"Created new collection: {self.collection_name}")
            
            logger.info("✅ Vector database initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing vector database: {e}")
            raise
    
    def add_embeddings(self, embeddings: List[np.ndarray], 
                      image_ids: List[str],
                      metadata_list: List[Dict[str, Any]] = None) -> bool:
        """Add embeddings to the vector database"""
        try:
            logger.info(f"Adding {len(embeddings)} embeddings to database...")
            
            # Prepare data
            if metadata_list is None:
                metadata_list = [{} for _ in range(len(embeddings))]
            
            # Convert embeddings to lists (ChromaDB requirement)
            embeddings_list = [embedding.tolist() for embedding in embeddings]
            
            # Generate IDs if not provided
            if not image_ids:
                image_ids = [str(uuid.uuid4()) for _ in range(len(embeddings))]
            
            # Add to collection
            self.collection.add(
                embeddings=embeddings_list,
                ids=image_ids,
                metadatas=metadata_list
            )
            
            logger.info(f"✅ Successfully added {len(embeddings)} embeddings")
            return True
            
        except Exception as e:
            logger.error(f"Error adding embeddings: {e}")
            return False
    
    def add_embeddings_from_results(self, embedding_results: List[Any], 
                                   metadata_df: pd.DataFrame = None) -> bool:
        """Add embeddings from embedding generation results"""
        try:
            logger.info(f"Adding {len(embedding_results)} embedding results to database...")
            
            # Extract embeddings and IDs
            embeddings = [result.embedding for result in embedding_results]
            image_ids = [result.image_id for result in embedding_results]
            
            # Prepare metadata
            metadata_list = []
            for i, result in enumerate(embedding_results):
                metadata = {
                    "model_name": result.model_name,
                    "embedding_dim": result.embedding_dim,
                    "processing_time": result.processing_time,
                    "timestamp": datetime.now().isoformat()
                }
                
                # Add additional metadata if available
                if metadata_df is not None and i < len(metadata_df):
                    row = metadata_df.iloc[i]
                    metadata.update({
                        "patient_id": row.get('patient_id', ''),
                        "image_type": row.get('image_type', ''),
                        "body_part": row.get('body_part', ''),
                        "diagnosis": row.get('diagnosis', ''),
                        "quality_score": row.get('quality_score', 0.0),
                        "file_path": row.get('file_path', '')
                    })
                
                metadata_list.append(metadata)
            
            return self.add_embeddings(embeddings, image_ids, metadata_list)
            
        except Exception as e:
            logger.error(f"Error adding embedding results: {e}")
            return False
    
    def search_similar(self, query_embedding: np.ndarray,
                      top_k: int = 10,
                      similarity_threshold: float = 0.0,
                      filters: Dict[str, Any] = None) -> List[SearchResult]:
        """Search for similar images"""
        try:
            logger.info(f"Searching for similar images (top_k={top_k}, threshold={similarity_threshold})")
            
            # Convert query embedding to list
            query_embedding_list = query_embedding.tolist()
            
            # Perform search
            results = self.collection.query(
                query_embeddings=[query_embedding_list],
                n_results=top_k,
                where=filters
            )
            
            # Process results
            search_results = []
            if results['ids'] and results['ids'][0]:
                for i, (image_id, distance, metadata) in enumerate(zip(
                    results['ids'][0],
                    results['distances'][0],
                    results['metadatas'][0]
                )):
                    # Convert distance to similarity score (ChromaDB uses cosine distance)
                    similarity_score = 1.0 - distance
                    
                    # Filter by similarity threshold
                    if similarity_score >= similarity_threshold:
                        search_result = SearchResult(
                            image_id=image_id,
                            similarity_score=similarity_score,
                            metadata=metadata or {},
                            distance=distance
                        )
                        search_results.append(search_result)
            
            logger.info(f"Found {len(search_results)} similar images")
            return search_results
            
        except Exception as e:
            logger.error(f"Error searching similar images: {e}")
            return []
    
    def search_by_metadata(self, filters: Dict[str, Any],
                          top_k: int = 100) -> List[Dict[str, Any]]:
        """Search images by metadata filters"""
        try:
            logger.info(f"Searching by metadata filters: {filters}")
            
            # Get all results matching filters
            if filters:
                results = self.collection.get(
                    where=filters,
                    limit=top_k
                )
            else:
                # Get all results if no filters
                results = self.collection.get(limit=top_k)
            
            # Process results
            search_results = []
            if results['ids']:
                for i, (image_id, embedding, metadata) in enumerate(zip(
                    results['ids'],
                    results['embeddings'],
                    results['metadatas']
                )):
                    search_results.append({
                        'image_id': image_id,
                        'embedding': np.array(embedding),
                        'metadata': metadata or {}
                    })
            
            logger.info(f"Found {len(search_results)} images matching filters")
            return search_results
            
        except Exception as e:
            logger.error(f"Error searching by metadata: {e}")
            return []
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get collection statistics"""
        try:
            # Get collection count
            count = self.collection.count()
            
            # Get sample metadata to understand structure
            sample_results = self.collection.get(limit=1)
            sample_metadata = sample_results['metadatas'][0] if sample_results['metadatas'] else {}
            
            stats = {
                'total_images': count,
                'collection_name': self.collection_name,
                'database_path': str(self.db_path),
                'sample_metadata_keys': list(sample_metadata.keys()) if sample_metadata else [],
                'last_updated': datetime.now().isoformat()
            }
            
            return stats
            
        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            return {'error': str(e)}
    
    def get_image_metadata(self, image_id: str) -> Optional[Dict[str, Any]]:
        """Get metadata for a specific image"""
        try:
            results = self.collection.get(ids=[image_id])
            
            if results['ids']:
                return results['metadatas'][0]
            else:
                logger.warning(f"Image {image_id} not found")
                return None
                
        except Exception as e:
            logger.error(f"Error getting image metadata: {e}")
            return None
    
    def update_image_metadata(self, image_id: str, 
                            new_metadata: Dict[str, Any]) -> bool:
        """Update metadata for a specific image"""
        try:
            # Get existing metadata
            existing_metadata = self.get_image_metadata(image_id)
            if existing_metadata is None:
                logger.warning(f"Image {image_id} not found for update")
                return False
            
            # Merge with new metadata
            updated_metadata = {**existing_metadata, **new_metadata}
            
            # Update in collection
            self.collection.update(
                ids=[image_id],
                metadatas=[updated_metadata]
            )
            
            logger.info(f"Updated metadata for image {image_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error updating image metadata: {e}")
            return False
    
    def delete_image(self, image_id: str) -> bool:
        """Delete an image from the database"""
        try:
            self.collection.delete(ids=[image_id])
            logger.info(f"Deleted image {image_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting image {image_id}: {e}")
            return False
    
    def reset_collection(self) -> bool:
        """Reset the entire collection"""
        try:
            logger.warning("Resetting entire collection...")
            
            # Delete collection
            self.client.delete_collection(name=self.collection_name)
            
            # Recreate collection
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"description": "Medical image embeddings for similarity search"}
            )
            
            logger.info("✅ Collection reset successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error resetting collection: {e}")
            return False
    
    def export_collection(self, output_path: str = "data/collection_export.json") -> bool:
        """Export collection data to JSON file"""
        try:
            logger.info(f"Exporting collection to {output_path}")
            
            # Get all data
            results = self.collection.get()
            
            # Prepare export data
            export_data = {
                'collection_name': self.collection_name,
                'total_images': len(results['ids']),
                'export_timestamp': datetime.now().isoformat(),
                'images': []
            }
            
            # Process each image
            for i, (image_id, embedding, metadata) in enumerate(zip(
                results['ids'],
                results['embeddings'],
                results['metadatas']
            )):
                image_data = {
                    'image_id': image_id,
                    'embedding': embedding,
                    'metadata': metadata or {}
                }
                export_data['images'].append(image_data)
            
            # Save to file
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, 'w') as f:
                json.dump(export_data, f, indent=2)
            
            logger.info(f"✅ Exported {len(export_data['images'])} images to {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error exporting collection: {e}")
            return False
    
    def import_collection(self, import_path: str) -> bool:
        """Import collection data from JSON file"""
        try:
            logger.info(f"Importing collection from {import_path}")
            
            # Load data
            with open(import_path, 'r') as f:
                import_data = json.load(f)
            
            # Extract data
            images = import_data.get('images', [])
            if not images:
                logger.warning("No images found in import file")
                return False
            
            # Prepare data for import
            embeddings = []
            image_ids = []
            metadata_list = []
            
            for image_data in images:
                embeddings.append(image_data['embedding'])
                image_ids.append(image_data['image_id'])
                metadata_list.append(image_data['metadata'])
            
            # Add to collection
            success = self.add_embeddings(embeddings, image_ids, metadata_list)
            
            if success:
                logger.info(f"✅ Imported {len(images)} images successfully")
            else:
                logger.error("Failed to import images")
            
            return success
            
        except Exception as e:
            logger.error(f"Error importing collection: {e}")
            return False

def main():
    """Test the vector database"""
    # Initialize database
    db = MedicalImageVectorDatabase()
    
    # Create test data
    test_embeddings = [np.random.randn(2048) for _ in range(5)]
    test_ids = [f"test_img_{i}" for i in range(5)]
    test_metadata = [
        {"image_type": "xray", "body_part": "chest", "diagnosis": "normal"}
        for _ in range(5)
    ]
    
    # Add embeddings
    success = db.add_embeddings(test_embeddings, test_ids, test_metadata)
    
    if success:
        # Test search
        query_embedding = np.random.randn(2048)
        results = db.search_similar(query_embedding, top_k=3)
        
        print("✅ Vector database test completed!")
        print(f"Added {len(test_embeddings)} embeddings")
        print(f"Found {len(results)} similar images")
        
        # Get stats
        stats = db.get_collection_stats()
        print(f"Collection stats: {stats}")
    else:
        print("❌ Vector database test failed")

if __name__ == "__main__":
    main()
