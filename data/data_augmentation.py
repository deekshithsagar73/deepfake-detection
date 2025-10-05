"""
Data augmentation utilities for deepfake detection.
"""

import torch
import torchvision.transforms as transforms
import cv2
import numpy as np
from typing import List, Tuple, Optional
import random


class DataAugmentation:
    """
    Data augmentation utilities for deepfake detection training.
    """
    
    def __init__(self, target_size: Tuple[int, int] = (224, 224)):
        """
        Initialize data augmentation.
        
        Args:
            target_size: Target image size
        """
        self.target_size = target_size
        
        # Define augmentation transforms
        self.train_transforms = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(target_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        self.val_transforms = transforms.Compose([
            transforms.Resize(target_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def apply_temporal_augmentation(self, frames: List[np.ndarray]) -> List[np.ndarray]:
        """
        Apply temporal augmentation to video frames.
        
        Args:
            frames: List of video frames
            
        Returns:
            Augmented frames
        """
        if len(frames) < 2:
            return frames
        
        # Random temporal jittering
        if random.random() < 0.3:
            # Randomly skip some frames
            skip_prob = random.uniform(0.1, 0.3)
            frames = [f for i, f in enumerate(frames) if random.random() > skip_prob]
        
        # Random frame order shuffling (light)
        if random.random() < 0.2 and len(frames) > 3:
            # Shuffle a small portion of frames
            shuffle_indices = random.sample(range(len(frames)), min(3, len(frames)))
            for i in range(0, len(shuffle_indices), 2):
                if i + 1 < len(shuffle_indices):
                    idx1, idx2 = shuffle_indices[i], shuffle_indices[i + 1]
                    frames[idx1], frames[idx2] = frames[idx2], frames[idx1]
        
        return frames
    
    def apply_geometric_augmentation(self, frame: np.ndarray) -> np.ndarray:
        """
        Apply geometric augmentation to a single frame.
        
        Args:
            frame: Input frame
            
        Returns:
            Augmented frame
        """
        # Random rotation
        if random.random() < 0.3:
            angle = random.uniform(-15, 15)
            h, w = frame.shape[:2]
            center = (w // 2, h // 2)
            matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            frame = cv2.warpAffine(frame, matrix, (w, h))
        
        # Random perspective transformation
        if random.random() < 0.2:
            h, w = frame.shape[:2]
            pts1 = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
            offset = random.uniform(-0.1, 0.1) * min(w, h)
            pts2 = np.float32([
                [offset, offset],
                [w - offset, offset],
                [offset, h - offset],
                [w - offset, h - offset]
            ])
            matrix = cv2.getPerspectiveTransform(pts1, pts2)
            frame = cv2.warpPerspective(frame, matrix, (w, h))
        
        # Random cropping and resizing
        if random.random() < 0.4:
            h, w = frame.shape[:2]
            crop_ratio = random.uniform(0.8, 1.0)
            new_h, new_w = int(h * crop_ratio), int(w * crop_ratio)
            
            # Random crop position
            y = random.randint(0, h - new_h)
            x = random.randint(0, w - new_w)
            
            frame = frame[y:y+new_h, x:x+new_w]
            frame = cv2.resize(frame, (w, h))
        
        return frame
    
    def apply_color_augmentation(self, frame: np.ndarray) -> np.ndarray:
        """
        Apply color augmentation to a single frame.
        
        Args:
            frame: Input frame
            
        Returns:
            Augmented frame
        """
        # Brightness adjustment
        if random.random() < 0.3:
            brightness = random.uniform(0.8, 1.2)
            frame = cv2.convertScaleAbs(frame, alpha=brightness, beta=0)
        
        # Contrast adjustment
        if random.random() < 0.3:
            contrast = random.uniform(0.8, 1.2)
            frame = cv2.convertScaleAbs(frame, alpha=contrast, beta=0)
        
        # Saturation adjustment
        if random.random() < 0.2:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            hsv[:, :, 1] = hsv[:, :, 1] * random.uniform(0.8, 1.2)
            frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        
        # Gaussian noise
        if random.random() < 0.2:
            noise = np.random.normal(0, 10, frame.shape).astype(np.uint8)
            frame = cv2.add(frame, noise)
        
        return frame
    
    def apply_advanced_augmentation(self, frame: np.ndarray) -> np.ndarray:
        """
        Apply advanced augmentation techniques.
        
        Args:
            frame: Input frame
            
        Returns:
            Augmented frame
        """
        # Motion blur
        if random.random() < 0.1:
            kernel_size = random.choice([3, 5, 7])
            angle = random.uniform(0, 180)
            kernel = np.zeros((kernel_size, kernel_size))
            kernel[int((kernel_size-1)/2), :] = np.ones(kernel_size)
            kernel = cv2.warpAffine(kernel, cv2.getRotationMatrix2D((kernel_size//2, kernel_size//2), angle, 1.0), (kernel_size, kernel_size))
            kernel = kernel / kernel_size
            frame = cv2.filter2D(frame, -1, kernel)
        
        # Gaussian blur
        if random.random() < 0.2:
            blur_kernel = random.choice([3, 5])
            frame = cv2.GaussianBlur(frame, (blur_kernel, blur_kernel), 0)
        
        # JPEG compression artifacts
        if random.random() < 0.1:
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), random.randint(60, 90)]
            _, encimg = cv2.imencode('.jpg', frame, encode_param)
            frame = cv2.imdecode(encimg, 1)
        
        return frame
    
    def augment_frame(self, frame: np.ndarray, augmentation_level: str = 'medium') -> np.ndarray:
        """
        Apply comprehensive augmentation to a frame.
        
        Args:
            frame: Input frame
            augmentation_level: Level of augmentation ('light', 'medium', 'heavy')
            
        Returns:
            Augmented frame
        """
        # Apply geometric augmentation
        if augmentation_level in ['medium', 'heavy']:
            frame = self.apply_geometric_augmentation(frame)
        
        # Apply color augmentation
        if augmentation_level in ['medium', 'heavy']:
            frame = self.apply_color_augmentation(frame)
        
        # Apply advanced augmentation
        if augmentation_level == 'heavy':
            frame = self.apply_advanced_augmentation(frame)
        
        return frame
    
    def create_augmented_dataset(self, frames: List[np.ndarray], 
                               num_augmentations: int = 3) -> List[np.ndarray]:
        """
        Create augmented dataset from original frames.
        
        Args:
            frames: List of original frames
            num_augmentations: Number of augmented versions per frame
            
        Returns:
            List of augmented frames
        """
        augmented_frames = []
        
        for frame in frames:
            # Add original frame
            augmented_frames.append(frame)
            
            # Create augmented versions
            for _ in range(num_augmentations):
                aug_frame = self.augment_frame(frame, 'medium')
                augmented_frames.append(aug_frame)
        
        return augmented_frames
