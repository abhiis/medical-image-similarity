#!/usr/bin/env python3
"""
Medical Image Processor
Handles image preprocessing, augmentation, and quality assessment for medical images
"""

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance
from pathlib import Path
import logging
from typing import List, Dict, Tuple, Optional, Union
import json
from dataclasses import dataclass
from skimage import exposure, filters, measure
from skimage.metrics import structural_similarity as ssim

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ImageMetadata:
    """Metadata for medical images"""
    image_id: str
    patient_id: str
    image_type: str  # xray, mri, ct, ultrasound, pathology
    body_part: str
    diagnosis: str
    image_size: Tuple[int, int]
    quality_score: float
    timestamp: str
    file_path: str

class MedicalImageProcessor:
    """Processes medical images for similarity search"""
    
    def __init__(self, target_size: Tuple[int, int] = (224, 224)):
        """Initialize image processor"""
        self.target_size = target_size
        self.supported_formats = {'.jpg', '.jpeg', '.png', '.tiff', '.bmp', '.dcm'}
        
        logger.info("Initializing MedicalImageProcessor...")
        logger.info(f"Target size: {target_size}")
    
    def load_image(self, image_path: Union[str, Path]) -> np.ndarray:
        """Load image from file path"""
        try:
            image_path = Path(image_path)
            
            if image_path.suffix.lower() == '.dcm':
                # Handle DICOM files (simplified - would need pydicom in production)
                logger.warning("DICOM support not implemented, using placeholder")
                return self._create_placeholder_image()
            
            # Load regular image formats
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            # Convert BGR to RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            return image
            
        except Exception as e:
            logger.error(f"Error loading image {image_path}: {e}")
            return self._create_placeholder_image()
    
    def _create_placeholder_image(self) -> np.ndarray:
        """Create placeholder image for testing"""
        # Create a synthetic medical-like image
        image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        
        # Add some structure to make it look more medical
        center = (112, 112)
        cv2.circle(image, center, 50, (200, 200, 200), -1)
        cv2.circle(image, center, 30, (150, 150, 150), -1)
        
        return image
    
    def preprocess_image(self, image: np.ndarray, 
                        normalize: bool = True,
                        enhance_contrast: bool = True) -> np.ndarray:
        """Preprocess medical image for analysis"""
        try:
            # Resize to target size
            processed = cv2.resize(image, self.target_size)
            
            # Convert to grayscale if needed (for some medical images)
            if len(processed.shape) == 3 and processed.shape[2] == 3:
                # Keep color for now, but could convert to grayscale
                pass
            
            # Enhance contrast
            if enhance_contrast:
                processed = self._enhance_contrast(processed)
            
            # Normalize pixel values
            if normalize:
                processed = processed.astype(np.float32) / 255.0
            
            return processed
            
        except Exception as e:
            logger.error(f"Error preprocessing image: {e}")
            return image
    
    def _enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """Enhance image contrast using CLAHE"""
        try:
            if len(image.shape) == 3:
                # Convert to LAB color space
                lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
                l, a, b = cv2.split(lab)
                
                # Apply CLAHE to L channel
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                l = clahe.apply(l)
                
                # Merge channels and convert back
                enhanced = cv2.merge([l, a, b])
                enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)
                return enhanced
            else:
                # Grayscale image
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                return clahe.apply(image)
                
        except Exception as e:
            logger.warning(f"Contrast enhancement failed: {e}")
            return image
    
    def assess_image_quality(self, image: np.ndarray) -> Dict[str, float]:
        """Assess medical image quality metrics"""
        try:
            # Convert to grayscale for quality assessment
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            else:
                gray = image
            
            # Calculate quality metrics
            quality_metrics = {}
            
            # 1. Sharpness (Laplacian variance)
            quality_metrics['sharpness'] = cv2.Laplacian(gray, cv2.CV_64F).var()
            
            # 2. Contrast (standard deviation)
            quality_metrics['contrast'] = np.std(gray)
            
            # 3. Brightness (mean intensity)
            quality_metrics['brightness'] = np.mean(gray)
            
            # 4. Noise level (using high-frequency content)
            quality_metrics['noise'] = self._estimate_noise(gray)
            
            # 5. Overall quality score (0-1)
            quality_metrics['overall_score'] = self._calculate_overall_quality(quality_metrics)
            
            return quality_metrics
            
        except Exception as e:
            logger.error(f"Error assessing image quality: {e}")
            return {'overall_score': 0.5, 'sharpness': 0, 'contrast': 0, 'brightness': 0, 'noise': 0}
    
    def _estimate_noise(self, image: np.ndarray) -> float:
        """Estimate noise level in image"""
        try:
            # Use median filter to estimate noise
            median = cv2.medianBlur(image, 5)
            noise = np.abs(image.astype(np.float32) - median.astype(np.float32))
            return np.mean(noise)
        except:
            return 0.0
    
    def _calculate_overall_quality(self, metrics: Dict[str, float]) -> float:
        """Calculate overall quality score from individual metrics"""
        try:
            # Normalize metrics to 0-1 scale
            sharpness_score = min(metrics['sharpness'] / 1000, 1.0)  # Normalize sharpness
            contrast_score = min(metrics['contrast'] / 100, 1.0)     # Normalize contrast
            brightness_score = 1.0 - abs(metrics['brightness'] - 128) / 128  # Optimal around 128
            noise_score = max(0, 1.0 - metrics['noise'] / 50)       # Lower noise is better
            
            # Weighted combination
            overall = (0.3 * sharpness_score + 
                      0.3 * contrast_score + 
                      0.2 * brightness_score + 
                      0.2 * noise_score)
            
            return max(0.0, min(1.0, overall))
            
        except:
            return 0.5
    
    def generate_synthetic_medical_images(self, n_images: int = 100, 
                                        output_dir: str = "data/raw_images") -> List[ImageMetadata]:
        """Generate synthetic medical images for testing"""
        logger.info(f"Generating {n_images} synthetic medical images...")
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Medical image types and characteristics
        image_types = ['xray', 'mri', 'ct', 'ultrasound', 'pathology']
        body_parts = ['chest', 'brain', 'spine', 'abdomen', 'heart', 'lung', 'liver', 'kidney']
        diagnoses = ['normal', 'pneumonia', 'fracture', 'tumor', 'inflammation', 'abnormal']
        
        metadata_list = []
        
        for i in range(n_images):
            # Generate random characteristics
            image_type = np.random.choice(image_types)
            body_part = np.random.choice(body_parts)
            diagnosis = np.random.choice(diagnoses)
            
            # Generate synthetic image
            image = self._generate_synthetic_image(image_type, body_part)
            
            # Save image
            image_id = f"img_{i:06d}"
            filename = f"{image_id}_{image_type}_{body_part}.jpg"
            filepath = output_path / filename
            
            # Convert to PIL and save
            pil_image = Image.fromarray(image)
            pil_image.save(filepath, quality=95)
            
            # Assess quality
            quality_metrics = self.assess_image_quality(image)
            
            # Create metadata
            metadata = ImageMetadata(
                image_id=image_id,
                patient_id=f"patient_{i:06d}",
                image_type=image_type,
                body_part=body_part,
                diagnosis=diagnosis,
                image_size=image.shape[:2],
                quality_score=quality_metrics['overall_score'],
                timestamp=f"2024-01-{(i % 28) + 1:02d}T{np.random.randint(0, 24):02d}:00:00Z",
                file_path=str(filepath)
            )
            
            metadata_list.append(metadata)
        
        logger.info(f"Generated {len(metadata_list)} synthetic medical images")
        return metadata_list
    
    def _generate_synthetic_image(self, image_type: str, body_part: str) -> np.ndarray:
        """Generate synthetic medical image based on type and body part"""
        # Base image
        image = np.random.randint(0, 50, (224, 224, 3), dtype=np.uint8)
        
        if image_type == 'xray':
            # X-ray characteristics: high contrast, bone-like structures
            image = self._add_xray_features(image, body_part)
        elif image_type == 'mri':
            # MRI characteristics: soft tissue contrast, different intensities
            image = self._add_mri_features(image, body_part)
        elif image_type == 'ct':
            # CT characteristics: cross-sectional, high detail
            image = self._add_ct_features(image, body_part)
        elif image_type == 'ultrasound':
            # Ultrasound characteristics: grainy texture, wave patterns
            image = self._add_ultrasound_features(image, body_part)
        else:  # pathology
            # Pathology characteristics: cellular structures, staining patterns
            image = self._add_pathology_features(image, body_part)
        
        return image
    
    def _add_xray_features(self, image: np.ndarray, body_part: str) -> np.ndarray:
        """Add X-ray-like features to image"""
        # Add bone-like structures
        if body_part in ['chest', 'lung']:
            # Rib cage
            for i in range(5):
                y = 50 + i * 20
                cv2.line(image, (20, y), (200, y), (200, 200, 200), 2)
            
            # Heart shadow
            cv2.ellipse(image, (120, 100), (40, 30), 0, 0, 360, (150, 150, 150), -1)
        
        elif body_part == 'brain':
            # Skull outline
            cv2.circle(image, (112, 112), 80, (180, 180, 180), 3)
            # Brain structures
            cv2.circle(image, (112, 112), 60, (120, 120, 120), -1)
        
        return image
    
    def _add_mri_features(self, image: np.ndarray, body_part: str) -> np.ndarray:
        """Add MRI-like features to image"""
        # MRI has different tissue contrasts
        if body_part == 'brain':
            # Brain structures with different intensities
            cv2.circle(image, (112, 112), 80, (80, 80, 80), -1)  # Skull
            cv2.circle(image, (112, 112), 70, (120, 120, 120), -1)  # Brain tissue
            cv2.circle(image, (112, 112), 50, (160, 160, 160), -1)  # White matter
            cv2.circle(image, (112, 112), 30, (200, 200, 200), -1)  # Gray matter
        
        return image
    
    def _add_ct_features(self, image: np.ndarray, body_part: str) -> np.ndarray:
        """Add CT-like features to image"""
        # CT has high detail and cross-sectional view
        if body_part == 'chest':
            # Detailed chest structures
            cv2.ellipse(image, (112, 100), (60, 40), 0, 0, 360, (100, 100, 100), -1)  # Chest cavity
            cv2.ellipse(image, (80, 120), (25, 35), 0, 0, 360, (150, 150, 150), -1)   # Left lung
            cv2.ellipse(image, (144, 120), (25, 35), 0, 0, 360, (150, 150, 150), -1)  # Right lung
        
        return image
    
    def _add_ultrasound_features(self, image: np.ndarray, body_part: str) -> np.ndarray:
        """Add ultrasound-like features to image"""
        # Ultrasound has grainy texture and wave patterns
        # Add noise for grainy texture
        noise = np.random.randint(-30, 30, image.shape, dtype=np.int16)
        image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        # Add wave-like patterns
        for i in range(10):
            y = 20 + i * 20
            cv2.line(image, (0, y), (224, y), (100, 100, 100), 1)
        
        return image
    
    def _add_pathology_features(self, image: np.ndarray, body_part: str) -> np.ndarray:
        """Add pathology-like features to image"""
        # Pathology has cellular structures and staining patterns
        # Add cellular-like structures
        for _ in range(50):
            x = np.random.randint(0, 224)
            y = np.random.randint(0, 224)
            radius = np.random.randint(2, 8)
            color = np.random.randint(100, 200)
            cv2.circle(image, (x, y), radius, (color, color, color), -1)
        
        return image
    
    def save_metadata(self, metadata_list: List[ImageMetadata], 
                     output_path: str = "data/metadata.csv"):
        """Save image metadata to CSV"""
        logger.info(f"Saving metadata to {output_path}")
        
        # Convert to DataFrame
        data = []
        for metadata in metadata_list:
            data.append({
                'image_id': metadata.image_id,
                'patient_id': metadata.patient_id,
                'image_type': metadata.image_type,
                'body_part': metadata.body_part,
                'diagnosis': metadata.diagnosis,
                'image_width': metadata.image_size[1],
                'image_height': metadata.image_size[0],
                'quality_score': metadata.quality_score,
                'timestamp': metadata.timestamp,
                'file_path': metadata.file_path
            })
        
        df = pd.DataFrame(data)
        df.to_csv(output_path, index=False)
        logger.info(f"Saved {len(df)} metadata records")
        
        return df

def main():
    """Test the image processor"""
    processor = MedicalImageProcessor()
    
    # Generate synthetic images
    metadata_list = processor.generate_synthetic_medical_images(n_images=50)
    
    # Save metadata
    df = processor.save_metadata(metadata_list)
    
    print("✅ Image processing test completed!")
    print(f"Generated {len(metadata_list)} synthetic medical images")
    print(f"Metadata saved with {len(df)} records")

if __name__ == "__main__":
    main()
