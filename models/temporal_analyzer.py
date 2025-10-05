"""
Temporal consistency analysis for deepfake detection.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Tuple
import cv2


class TemporalConsistencyAnalyzer:
    """
    Analyzes temporal consistency in video sequences for deepfake detection.
    """
    
    def __init__(self, window_size: int = 10, threshold: float = 0.5):
        """
        Initialize temporal analyzer.
        
        Args:
            window_size: Size of temporal window for analysis
            threshold: Threshold for consistency detection
        """
        self.window_size = window_size
        self.threshold = threshold
        
    def analyze_optical_flow(self, frames: List[np.ndarray]) -> Dict[str, float]:
        """
        Analyze optical flow consistency across frames.
        
        Args:
            frames: List of video frames
            
        Returns:
            Optical flow analysis results
        """
        if len(frames) < 2:
            return {'flow_consistency': 0.0, 'flow_variance': 0.0}
        
        # Calculate optical flow between consecutive frames using Farneback method
        flow_magnitudes = []
        flow_directions = []
        
        for i in range(len(frames) - 1):
            # Convert to grayscale
            gray1 = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
            gray2 = cv2.cvtColor(frames[i + 1], cv2.COLOR_BGR2GRAY)
            
            # Use Farneback method for dense optical flow
            flow_dense = cv2.calcOpticalFlowFarneback(gray1, gray2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            
            # Calculate flow magnitude and direction
            flow_x = flow_dense[..., 0]
            flow_y = flow_dense[..., 1]
            
            # Sample flow at regular intervals to avoid too much data
            step = 10
            flow_x_sampled = flow_x[::step, ::step]
            flow_y_sampled = flow_y[::step, ::step]
            
            # Calculate magnitudes and directions
            magnitudes = np.sqrt(flow_x_sampled**2 + flow_y_sampled**2)
            directions = np.arctan2(flow_y_sampled, flow_x_sampled)
            
            # Filter out very small flows (noise)
            valid_mask = magnitudes > 0.1
            if np.any(valid_mask):
                flow_magnitudes.extend(magnitudes[valid_mask])
                flow_directions.extend(directions[valid_mask])
        
        if not flow_magnitudes:
            return {'flow_consistency': 0.0, 'flow_variance': 0.0}
        
        # Calculate consistency metrics
        magnitude_variance = np.var(flow_magnitudes)
        direction_variance = np.var(flow_directions)
        
        # Consistency score (lower variance = higher consistency)
        flow_consistency = 1.0 / (1.0 + magnitude_variance + direction_variance)
        
        return {
            'flow_consistency': float(flow_consistency),
            'flow_variance': float(magnitude_variance),
            'direction_variance': float(direction_variance),
            'mean_flow_magnitude': float(np.mean(flow_magnitudes))
        }
    
    def analyze_face_landmarks(self, frames: List[np.ndarray]) -> Dict[str, float]:
        """
        Analyze face landmark consistency across frames.
        
        Args:
            frames: List of video frames
            
        Returns:
            Face landmark analysis results
        """
        # This is a simplified implementation
        # In practice, you would use a face detection library like dlib or MTCNN
        
        if len(frames) < 2:
            return {'landmark_consistency': 0.0, 'landmark_variance': 0.0}
        
        # Simulate landmark detection (replace with actual implementation)
        landmark_variance = np.random.uniform(0.1, 0.5)  # Placeholder
        landmark_consistency = 1.0 / (1.0 + landmark_variance)
        
        return {
            'landmark_consistency': float(landmark_consistency),
            'landmark_variance': float(landmark_variance)
        }
    
    def analyze_temporal_smoothness(self, predictions: List[float]) -> Dict[str, float]:
        """
        Analyze temporal smoothness of predictions.
        
        Args:
            predictions: List of prediction probabilities
            
        Returns:
            Temporal smoothness analysis
        """
        if len(predictions) < 2:
            return {'temporal_smoothness': 0.0, 'prediction_variance': 0.0}
        
        # Calculate prediction differences
        diffs = np.diff(predictions)
        variance = np.var(diffs)
        
        # Smoothness score (lower variance = higher smoothness)
        smoothness = 1.0 / (1.0 + variance)
        
        return {
            'temporal_smoothness': float(smoothness),
            'prediction_variance': float(variance),
            'max_prediction_jump': float(np.max(np.abs(diffs))),
            'mean_prediction': float(np.mean(predictions))
        }
    
    def analyze_frame_quality(self, frames: List[np.ndarray]) -> Dict[str, float]:
        """
        Analyze frame quality consistency.
        
        Args:
            frames: List of video frames
            
        Returns:
            Frame quality analysis
        """
        if not frames:
            return {'quality_consistency': 0.0, 'quality_variance': 0.0}
        
        # Calculate quality metrics for each frame
        quality_scores = []
        
        for frame in frames:
            # Convert to grayscale for analysis
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Calculate Laplacian variance (sharpness measure)
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            
            # Calculate brightness
            brightness = np.mean(gray)
            
            # Calculate contrast
            contrast = np.std(gray)
            
            # Combined quality score
            quality = (laplacian_var / 1000.0) + (brightness / 255.0) + (contrast / 255.0)
            quality_scores.append(quality)
        
        # Calculate consistency metrics
        quality_variance = np.var(quality_scores)
        quality_consistency = 1.0 / (1.0 + quality_variance)
        
        return {
            'quality_consistency': float(quality_consistency),
            'quality_variance': float(quality_variance),
            'mean_quality': float(np.mean(quality_scores)),
            'min_quality': float(np.min(quality_scores)),
            'max_quality': float(np.max(quality_scores))
        }
    
    def comprehensive_analysis(self, frames: List[np.ndarray], 
                             predictions: List[float]) -> Dict[str, float]:
        """
        Perform comprehensive temporal analysis.
        
        Args:
            frames: List of video frames
            predictions: List of prediction probabilities
            
        Returns:
            Comprehensive analysis results
        """
        # Perform all analyses
        flow_analysis = self.analyze_optical_flow(frames)
        landmark_analysis = self.analyze_face_landmarks(frames)
        smoothness_analysis = self.analyze_temporal_smoothness(predictions)
        quality_analysis = self.analyze_frame_quality(frames)
        
        # Combine results
        combined_consistency = (
            flow_analysis['flow_consistency'] * 0.3 +
            landmark_analysis['landmark_consistency'] * 0.2 +
            smoothness_analysis['temporal_smoothness'] * 0.3 +
            quality_analysis['quality_consistency'] * 0.2
        )
        
        return {
            'combined_consistency': float(combined_consistency),
            'flow_analysis': flow_analysis,
            'landmark_analysis': landmark_analysis,
            'smoothness_analysis': smoothness_analysis,
            'quality_analysis': quality_analysis,
            'is_temporally_consistent': combined_consistency > self.threshold
        }
