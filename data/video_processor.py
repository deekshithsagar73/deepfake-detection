"""
Video processing utilities for deepfake detection.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
import torch
from torchvision import transforms
from PIL import Image


class VideoProcessor:
    """
    Video processing utilities for deepfake detection.
    """
    
    def __init__(self, target_size: Tuple[int, int] = (224, 224), 
                 fps: int = 30, max_frames: int = 100):
        """
        Initialize video processor.
        
        Args:
            target_size: Target frame size (width, height)
            fps: Target frames per second
            max_frames: Maximum number of frames to process
        """
        self.target_size = target_size
        self.fps = fps
        self.max_frames = max_frames
        
        # Image preprocessing transforms
        self.transform = transforms.Compose([
            transforms.Resize(target_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def extract_frames(self, video_path: str) -> List[np.ndarray]:
        """
        Extract frames from video.
        
        Args:
            video_path: Path to video file
            
        Returns:
            List of extracted frames
        """
        cap = cv2.VideoCapture(video_path)
        frames = []
        frame_count = 0
        
        # Calculate frame skip based on target FPS
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        frame_skip = max(1, int(original_fps / self.fps))
        
        while cap.isOpened() and frame_count < self.max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Skip frames to match target FPS
            if frame_count % frame_skip == 0:
                # Resize frame
                frame_resized = cv2.resize(frame, self.target_size)
                frames.append(frame_resized)
            
            frame_count += 1
        
        cap.release()
        return frames
    
    def preprocess_frames(self, frames: List[np.ndarray]) -> List[torch.Tensor]:
        """
        Preprocess frames for model input.
        
        Args:
            frames: List of raw frames
            
        Returns:
            List of preprocessed tensors
        """
        processed_frames = []
        
        for frame in frames:
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Convert to PIL Image
            frame_pil = Image.fromarray(frame_rgb)
            
            # Apply transforms
            frame_tensor = self.transform(frame_pil)
            processed_frames.append(frame_tensor)
        
        return processed_frames
    
    def detect_faces(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces in frame.
        
        Args:
            frame: Input frame
            
        Returns:
            List of face bounding boxes (x, y, w, h)
        """
        # Load face cascade classifier
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        return faces.tolist()
    
    def extract_face_regions(self, frames: List[np.ndarray]) -> List[np.ndarray]:
        """
        Extract face regions from frames.
        
        Args:
            frames: List of frames
            
        Returns:
            List of face region frames
        """
        face_frames = []
        
        for frame in frames:
            faces = self.detect_faces(frame)
            
            if faces:
                # Use the largest face
                largest_face = max(faces, key=lambda x: x[2] * x[3])
                x, y, w, h = largest_face
                
                # Extract face region
                face_region = frame[y:y+h, x:x+w]
                
                # Resize to target size
                face_resized = cv2.resize(face_region, self.target_size)
                face_frames.append(face_resized)
            else:
                # If no face detected, use the whole frame
                face_resized = cv2.resize(frame, self.target_size)
                face_frames.append(face_resized)
        
        return face_frames
    
    def analyze_video_metadata(self, video_path: str) -> Dict[str, any]:
        """
        Analyze video metadata.
        
        Args:
            video_path: Path to video file
            
        Returns:
            Video metadata
        """
        cap = cv2.VideoCapture(video_path)
        
        metadata = {
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'duration': cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
        }
        
        cap.release()
        return metadata
    
    def create_video_summary(self, frames: List[np.ndarray], 
                           output_path: str, fps: int = 10) -> bool:
        """
        Create a summary video from frames.
        
        Args:
            frames: List of frames
            output_path: Output video path
            fps: Output video FPS
            
        Returns:
            Success status
        """
        if not frames:
            return False
        
        height, width = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        for frame in frames:
            out.write(frame)
        
        out.release()
        return True
