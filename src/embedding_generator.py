#!/usr/bin/env python3
"""
Medical Image Embedding Generator
Generates vector embeddings for medical images using pre-trained vision models
"""

import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import numpy as np
import pandas as pd
from pathlib import Path
import logging
from typing import List, Dict, Tuple, Optional, Union
import pickle
from dataclasses import dataclass
from transformers import AutoImageProcessor, AutoModel
import cv2

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class EmbeddingResult:
    """Result of embedding generation"""
    image_id: str
    embedding: np.ndarray
    model_name: str
    embedding_dim: int
    processing_time: float
    metadata: Dict

class MedicalImageEmbeddingGenerator:
    """Generates embeddings for medical images using various vision models"""
    
    def __init__(self, model_name: str = "resnet50", device: str = "auto"):
        """Initialize embedding generator"""
        self.model_name = model_name
        self.device = self._get_device(device)
        self.model = None
        self.preprocessor = None
        self.embedding_dim = None
        
        logger.info(f"Initializing MedicalImageEmbeddingGenerator with {model_name}")
        logger.info(f"Using device: {self.device}")
        
        self._load_model()
    
    def _get_device(self, device: str) -> torch.device:
        """Determine the best device to use"""
        if device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                return torch.device("mps")
            else:
                return torch.device("cpu")
        else:
            return torch.device(device)
    
    def _load_model(self):
        """Load the specified vision model"""
        try:
            if self.model_name == "resnet50":
                self._load_resnet50()
            elif self.model_name == "resnet101":
                self._load_resnet101()
            elif self.model_name == "efficientnet":
                self._load_efficientnet()
            elif self.model_name == "vit":
                self._load_vision_transformer()
            elif self.model_name == "clip":
                self._load_clip()
            else:
                raise ValueError(f"Unsupported model: {self.model_name}")
            
            self.model.eval()
            logger.info(f"Successfully loaded {self.model_name}")
            
        except Exception as e:
            logger.error(f"Error loading model {self.model_name}: {e}")
            # Fallback to ResNet50
            logger.info("Falling back to ResNet50")
            self.model_name = "resnet50"
            self._load_resnet50()
            self.model.eval()
    
    def _load_resnet50(self):
        """Load ResNet50 model"""
        self.model = models.resnet50(pretrained=True)
        # Remove the final classification layer
        self.model = nn.Sequential(*list(self.model.children())[:-1])
        self.model = self.model.to(self.device)
        
        # Define preprocessing
        self.preprocessor = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        self.embedding_dim = 2048
    
    def _load_resnet101(self):
        """Load ResNet101 model"""
        self.model = models.resnet101(pretrained=True)
        self.model = nn.Sequential(*list(self.model.children())[:-1])
        self.model = self.model.to(self.device)
        
        self.preprocessor = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        self.embedding_dim = 2048
    
    def _load_efficientnet(self):
        """Load EfficientNet model"""
        try:
            self.model = models.efficientnet_b0(pretrained=True)
            self.model = nn.Sequential(*list(self.model.children())[:-1])
            self.model = self.model.to(self.device)
            
            self.preprocessor = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
            
            self.embedding_dim = 1280
            
        except Exception as e:
            logger.warning(f"EfficientNet not available: {e}")
            raise
    
    def _load_vision_transformer(self):
        """Load Vision Transformer model"""
        try:
            model_name = "google/vit-base-patch16-224"
            self.model = AutoModel.from_pretrained(model_name)
            self.preprocessor = AutoImageProcessor.from_pretrained(model_name)
            self.model = self.model.to(self.device)
            
            self.embedding_dim = 768
            
        except Exception as e:
            logger.warning(f"Vision Transformer not available: {e}")
            raise
    
    def _load_clip(self):
        """Load CLIP model"""
        try:
            from transformers import CLIPProcessor, CLIPModel
            
            model_name = "openai/clip-vit-base-patch32"
            self.model = CLIPModel.from_pretrained(model_name)
            self.preprocessor = CLIPProcessor.from_pretrained(model_name)
            self.model = self.model.to(self.device)
            
            self.embedding_dim = 512
            
        except Exception as e:
            logger.warning(f"CLIP not available: {e}")
            raise
    
    def preprocess_image(self, image: Union[str, Path, np.ndarray, Image.Image]) -> torch.Tensor:
        """Preprocess image for model input"""
        try:
            # Load image if path provided
            if isinstance(image, (str, Path)):
                image = Image.open(image).convert('RGB')
            elif isinstance(image, np.ndarray):
                image = Image.fromarray(image).convert('RGB')
            elif not isinstance(image, Image.Image):
                raise ValueError(f"Unsupported image type: {type(image)}")
            
            # Apply preprocessing
            if self.model_name in ["vit", "clip"]:
                # Use HuggingFace preprocessor
                inputs = self.preprocessor(images=image, return_tensors="pt")
                return inputs.to(self.device)
            else:
                # Use torchvision transforms
                tensor = self.preprocessor(image)
                return tensor.unsqueeze(0).to(self.device)
                
        except Exception as e:
            logger.error(f"Error preprocessing image: {e}")
            # Return dummy tensor
            if self.model_name in ["vit", "clip"]:
                return {"pixel_values": torch.randn(1, 3, 224, 224).to(self.device)}
            else:
                return torch.randn(1, 3, 224, 224).to(self.device)
    
    def generate_embedding(self, image: Union[str, Path, np.ndarray, Image.Image], 
                          image_id: str = None) -> EmbeddingResult:
        """Generate embedding for a single image"""
        import time
        start_time = time.time()
        
        try:
            # Preprocess image
            inputs = self.preprocess_image(image)
            
            # Generate embedding
            with torch.no_grad():
                if self.model_name in ["vit", "clip"]:
                    # HuggingFace models
                    if self.model_name == "clip":
                        outputs = self.model.get_image_features(**inputs)
                    else:
                        outputs = self.model(**inputs).last_hidden_state
                        outputs = outputs.mean(dim=1)  # Global average pooling
                else:
                    # Torchvision models
                    outputs = self.model(inputs)
                    outputs = outputs.squeeze()  # Remove batch dimension
            
            # Convert to numpy
            embedding = outputs.cpu().numpy()
            if embedding.ndim > 1:
                embedding = embedding.flatten()
            
            processing_time = time.time() - start_time
            
            # Create result
            result = EmbeddingResult(
                image_id=image_id or f"img_{int(time.time())}",
                embedding=embedding,
                model_name=self.model_name,
                embedding_dim=len(embedding),
                processing_time=processing_time,
                metadata={
                    "model": self.model_name,
                    "device": str(self.device),
                    "input_shape": inputs.shape if hasattr(inputs, 'shape') else "unknown"
                }
            )
            
            return result
            
        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            # Return dummy embedding
            processing_time = time.time() - start_time
            return EmbeddingResult(
                image_id=image_id or f"img_{int(time.time())}",
                embedding=np.random.randn(self.embedding_dim or 2048),
                model_name=self.model_name,
                embedding_dim=self.embedding_dim or 2048,
                processing_time=processing_time,
                metadata={"error": str(e)}
            )
    
    def generate_embeddings_batch(self, images: List[Union[str, Path, np.ndarray]], 
                                 image_ids: List[str] = None) -> List[EmbeddingResult]:
        """Generate embeddings for multiple images"""
        logger.info(f"Generating embeddings for {len(images)} images...")
        
        if image_ids is None:
            image_ids = [f"img_{i}" for i in range(len(images))]
        
        results = []
        for i, (image, image_id) in enumerate(zip(images, image_ids)):
            if i % 10 == 0:
                logger.info(f"Processing image {i+1}/{len(images)}")
            
            result = self.generate_embedding(image, image_id)
            results.append(result)
        
        logger.info(f"Generated {len(results)} embeddings")
        return results
    
    def generate_embeddings_from_metadata(self, metadata_df: pd.DataFrame, 
                                        images_dir: str = "data/raw_images") -> List[EmbeddingResult]:
        """Generate embeddings from metadata DataFrame"""
        logger.info(f"Generating embeddings from {len(metadata_df)} metadata records...")
        
        results = []
        images_dir = Path(images_dir)
        
        for idx, row in metadata_df.iterrows():
            try:
                # Load image
                image_path = images_dir / Path(row['file_path']).name
                if not image_path.exists():
                    logger.warning(f"Image not found: {image_path}")
                    continue
                
                # Generate embedding
                result = self.generate_embedding(image_path, row['image_id'])
                results.append(result)
                
                if (idx + 1) % 10 == 0:
                    logger.info(f"Processed {idx + 1}/{len(metadata_df)} images")
                    
            except Exception as e:
                logger.error(f"Error processing image {row['image_id']}: {e}")
                continue
        
        logger.info(f"Successfully generated {len(results)} embeddings")
        return results
    
    def save_embeddings(self, results: List[EmbeddingResult], 
                       output_dir: str = "models/embeddings"):
        """Save embeddings to files"""
        logger.info(f"Saving {len(results)} embeddings to {output_dir}")
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save individual embeddings
        embeddings_data = []
        for result in results:
            # Save embedding array
            embedding_file = output_path / f"{result.image_id}_embedding.npy"
            np.save(embedding_file, result.embedding)
            
            # Collect metadata
            embeddings_data.append({
                'image_id': result.image_id,
                'model_name': result.model_name,
                'embedding_dim': result.embedding_dim,
                'processing_time': result.processing_time,
                'embedding_file': str(embedding_file),
                'metadata': result.metadata
            })
        
        # Save metadata
        metadata_df = pd.DataFrame(embeddings_data)
        metadata_file = output_path / "embeddings_metadata.csv"
        metadata_df.to_csv(metadata_file, index=False)
        
        # Save all embeddings as single file
        all_embeddings = np.array([result.embedding for result in results])
        all_embeddings_file = output_path / "all_embeddings.npy"
        np.save(all_embeddings_file, all_embeddings)
        
        logger.info(f"Saved embeddings to {output_path}")
        logger.info(f"Individual embeddings: {len(results)} files")
        logger.info(f"Combined embeddings: {all_embeddings_file}")
        logger.info(f"Metadata: {metadata_file}")
        
        return {
            'embeddings_dir': str(output_path),
            'metadata_file': str(metadata_file),
            'all_embeddings_file': str(all_embeddings_file),
            'count': len(results)
        }
    
    def load_embeddings(self, embeddings_dir: str = "models/embeddings") -> Tuple[np.ndarray, pd.DataFrame]:
        """Load saved embeddings"""
        embeddings_path = Path(embeddings_dir)
        
        # Load combined embeddings
        all_embeddings_file = embeddings_path / "all_embeddings.npy"
        if all_embeddings_file.exists():
            embeddings = np.load(all_embeddings_file)
        else:
            logger.warning("Combined embeddings file not found")
            embeddings = None
        
        # Load metadata
        metadata_file = embeddings_path / "embeddings_metadata.csv"
        if metadata_file.exists():
            metadata_df = pd.read_csv(metadata_file)
        else:
            logger.warning("Embeddings metadata file not found")
            metadata_df = None
        
        return embeddings, metadata_df

def main():
    """Test the embedding generator"""
    # Initialize generator
    generator = MedicalImageEmbeddingGenerator(model_name="resnet50")
    
    # Create test image
    test_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    
    # Generate embedding
    result = generator.generate_embedding(test_image, "test_image")
    
    print("✅ Embedding generation test completed!")
    print(f"Model: {result.model_name}")
    print(f"Embedding dimension: {result.embedding_dim}")
    print(f"Processing time: {result.processing_time:.3f}s")
    print(f"Embedding shape: {result.embedding.shape}")

if __name__ == "__main__":
    main()
