"""
Ensemble DeepFake Detection Model
Combines multiple ResNet architectures for robust deepfake detection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple
import numpy as np


class EnsembleDeepFakeDetector(nn.Module):
    """
    Ensemble model combining multiple ResNet architectures for deepfake detection.
    
    Architecture:
    - ResNet-50, ResNet-101, ResNet-152 feature extractors
    - Custom classification heads for each model
    - Ensemble voting mechanism
    - Temporal consistency analysis
    """
    
    def __init__(self, num_classes: int = 2, dropout_rate: float = 0.3):
        """
        Initialize ensemble deepfake detector.
        
        Args:
            num_classes: Number of output classes (2 for real/fake)
            dropout_rate: Dropout rate for regularization
        """
        super(EnsembleDeepFakeDetector, self).__init__()
        
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        
        # Load pre-trained ResNet models
        self._load_resnet_models()
        
        # Custom classification heads
        self._build_classification_heads()
        
        # Ensemble fusion layer
        self.fusion_layer = nn.Linear(num_classes * 3, num_classes)
        self.dropout = nn.Dropout(dropout_rate)
        
    def _load_resnet_models(self):
        """Load pre-trained ResNet models."""
        try:
            # Load ResNet models (remove final classification layer)
            self.resnet50 = torch.hub.load('pytorch/vision', 'resnet50', pretrained=True)
            self.resnet101 = torch.hub.load('pytorch/vision', 'resnet101', pretrained=True)
            self.resnet152 = torch.hub.load('pytorch/vision', 'resnet152', pretrained=True)
            
            # Remove final classification layers
            self.resnet50 = nn.Sequential(*list(self.resnet50.children())[:-1])
            self.resnet101 = nn.Sequential(*list(self.resnet101.children())[:-1])
            self.resnet152 = nn.Sequential(*list(self.resnet152.children())[:-1])
            
            # Freeze early layers for transfer learning
            self._freeze_early_layers()
            
        except Exception as e:
            raise RuntimeError(f"Failed to load ResNet models: {e}")
    
    def _freeze_early_layers(self):
        """Freeze early layers for transfer learning."""
        for model in [self.resnet50, self.resnet101, self.resnet152]:
            for param in list(model.parameters())[:-10]:  # Freeze all but last 10 layers
                param.requires_grad = False
    
    def _build_classification_heads(self):
        """Build custom classification heads for each ResNet."""
        # Each ResNet outputs 2048 features
        feature_dim = 2048
        
        self.classifier50 = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(512, self.num_classes)
        )
        
        self.classifier101 = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(512, self.num_classes)
        )
        
        self.classifier152 = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(512, self.num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through ensemble model.
        
        Args:
            x: Input tensor of shape (batch_size, 3, 224, 224)
            
        Returns:
            Dictionary containing predictions from each model and ensemble
        """
        # Extract features from each ResNet
        features50 = self.resnet50(x).squeeze(-1).squeeze(-1)  # Remove spatial dimensions
        features101 = self.resnet101(x).squeeze(-1).squeeze(-1)
        features152 = self.resnet152(x).squeeze(-1).squeeze(-1)
        
        # Get predictions from each model
        pred50 = self.classifier50(features50)
        pred101 = self.classifier101(features101)
        pred152 = self.classifier152(features152)
        
        # Ensemble fusion
        ensemble_features = torch.cat([pred50, pred101, pred152], dim=1)
        ensemble_pred = self.fusion_layer(self.dropout(ensemble_features))
        
        return {
            'resnet50': pred50,
            'resnet101': pred101,
            'resnet152': pred152,
            'ensemble': ensemble_pred
        }
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get probability predictions.
        
        Args:
            x: Input tensor
            
        Returns:
            Probability tensor
        """
        with torch.no_grad():
            outputs = self.forward(x)
            return F.softmax(outputs['ensemble'], dim=1)
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get class predictions.
        
        Args:
            x: Input tensor
            
        Returns:
            Class predictions
        """
        with torch.no_grad():
            outputs = self.forward(x)
            return torch.argmax(outputs['ensemble'], dim=1)
    
    def get_confidence_scores(self, x: torch.Tensor) -> Dict[str, float]:
        """
        Get confidence scores for each model.
        
        Args:
            x: Input tensor
            
        Returns:
            Dictionary of confidence scores
        """
        with torch.no_grad():
            outputs = self.forward(x)
            probs = F.softmax(outputs['ensemble'], dim=1)
            max_prob = torch.max(probs, dim=1)[0]
            
            return {
                'ensemble_confidence': float(max_prob.item()),
                'resnet50_confidence': float(torch.max(F.softmax(outputs['resnet50'], dim=1), dim=1)[0].item()),
                'resnet101_confidence': float(torch.max(F.softmax(outputs['resnet101'], dim=1), dim=1)[0].item()),
                'resnet152_confidence': float(torch.max(F.softmax(outputs['resnet152'], dim=1), dim=1)[0].item())
            }
    
    def analyze_temporal_consistency(self, video_frames: List[torch.Tensor]) -> Dict[str, float]:
        """
        Analyze temporal consistency across video frames.
        
        Args:
            video_frames: List of frame tensors
            
        Returns:
            Temporal analysis results
        """
        if not video_frames:
            return {'temporal_consistency': 0.0, 'frame_variance': 0.0}
        
        # Get predictions for all frames
        frame_predictions = []
        for frame in video_frames:
            with torch.no_grad():
                pred = self.predict_proba(frame.unsqueeze(0))
                frame_predictions.append(pred.cpu().numpy())
        
        frame_predictions = np.array(frame_predictions)
        
        # Calculate temporal consistency
        fake_probabilities = frame_predictions[:, 0, 1]  # Probability of being fake
        temporal_variance = np.var(fake_probabilities)
        temporal_consistency = 1.0 / (1.0 + temporal_variance)  # Higher variance = lower consistency
        
        return {
            'temporal_consistency': float(temporal_consistency),
            'frame_variance': float(temporal_variance),
            'mean_fake_probability': float(np.mean(fake_probabilities)),
            'std_fake_probability': float(np.std(fake_probabilities))
        }
