"""
Frame extraction utilities for deepfake detection.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
import torch
from torch.utils.data import Dataset, DataLoader


class FrameExtractor:
    """
    Frame extraction utilities for video processing.
    """
    
    def __init__(self, target_size: Tuple[int, int] = (224, 224)):
        """
        Initialize frame extractor.
        
        Args:
            target_size: Target frame size (width, height)
        """
        self.target_size = target_size
    
    def extract_uniform_frames(self, video_path: str, num_frames: int = 10) -> List[np.ndarray]:
        """
        Extract frames uniformly distributed across video.
        
        Args:
            video_path: Path to video file
            num_frames: Number of frames to extract
            
        Returns:
            List of extracted frames
        """
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames == 0:
            cap.release()
            return []
        
        # Calculate frame indices
        frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
        
        frames = []
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                # Resize frame
                frame_resized = cv2.resize(frame, self.target_size)
                frames.append(frame_resized)
        
        cap.release()
        return frames
    
    def extract_key_frames(self, video_path: str, threshold: float = 0.3) -> List[np.ndarray]:
        """
        Extract key frames based on scene changes.
        
        Args:
            video_path: Path to video file
            threshold: Threshold for scene change detection
            
        Returns:
            List of key frames
        """
        cap = cv2.VideoCapture(video_path)
        frames = []
        prev_frame = None
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert to grayscale
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            if prev_frame is not None:
                # Calculate frame difference
                diff = cv2.absdiff(prev_frame, gray)
                diff_score = np.mean(diff) / 255.0
                
                # If significant change, add frame
                if diff_score > threshold:
                    frame_resized = cv2.resize(frame, self.target_size)
                    frames.append(frame_resized)
            
            prev_frame = gray
        
        cap.release()
        return frames
    
    def extract_face_frames(self, video_path: str, min_face_size: int = 50) -> List[np.ndarray]:
        """
        Extract frames containing faces.
        
        Args:
            video_path: Path to video file
            min_face_size: Minimum face size to consider
            
        Returns:
            List of frames with faces
        """
        cap = cv2.VideoCapture(video_path)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        frames = []
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect faces
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            
            # Check if any face is large enough
            for (x, y, w, h) in faces:
                if w >= min_face_size and h >= min_face_size:
                    frame_resized = cv2.resize(frame, self.target_size)
                    frames.append(frame_resized)
                    break
        
        cap.release()
        return frames
    
    def extract_temporal_windows(self, video_path: str, window_size: int = 10, 
                               overlap: float = 0.5) -> List[List[np.ndarray]]:
        """
        Extract temporal windows of frames.
        
        Args:
            video_path: Path to video file
            window_size: Size of temporal window
            overlap: Overlap between windows
            
        Returns:
            List of temporal windows (each window is a list of frames)
        """
        cap = cv2.VideoCapture(video_path)
        all_frames = []
        
        # Extract all frames
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_resized = cv2.resize(frame, self.target_size)
            all_frames.append(frame_resized)
        
        cap.release()
        
        # Create temporal windows
        windows = []
        step_size = int(window_size * (1 - overlap))
        
        for i in range(0, len(all_frames) - window_size + 1, step_size):
            window = all_frames[i:i + window_size]
            windows.append(window)
        
        return windows


class VideoDataset(Dataset):
    """
    PyTorch dataset for video processing.
    """
    
    def __init__(self, video_paths: List[str], labels: List[int], 
                 frame_extractor: FrameExtractor, num_frames: int = 10):
        """
        Initialize video dataset.
        
        Args:
            video_paths: List of video file paths
            labels: List of corresponding labels
            frame_extractor: Frame extractor instance
            num_frames: Number of frames to extract per video
        """
        self.video_paths = video_paths
        self.labels = labels
        self.frame_extractor = frame_extractor
        self.num_frames = num_frames
    
    def __len__(self):
        return len(self.video_paths)
    
    def __getitem__(self, idx):
        video_path = self.video_paths[idx]
        label = self.labels[idx]
        
        # Extract frames
        frames = self.frame_extractor.extract_uniform_frames(video_path, self.num_frames)
        
        if not frames:
            # Return empty tensor if no frames extracted
            return torch.zeros(3, 224, 224), label
        
        # Convert frames to tensors
        frame_tensors = []
        for frame in frames:
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # Convert to tensor
            frame_tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).float() / 255.0
            frame_tensors.append(frame_tensor)
        
        # Stack frames
        frames_tensor = torch.stack(frame_tensors)
        
        return frames_tensor, label
