"""
Individual ResNet models for deepfake detection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict


class ResNetDetector(nn.Module):
    """
    Individual ResNet model for deepfake detection.
    """
    
    def __init__(self, model_name: str = 'resnet50', num_classes: int = 2, 
                 pretrained: bool = True, dropout_rate: float = 0.3):
        """
        Initialize ResNet detector.
        
        Args:
            model_name: Name of ResNet model ('resnet50', 'resnet101', 'resnet152')
            num_classes: Number of output classes
            pretrained: Whether to use pre-trained weights
            dropout_rate: Dropout rate for regularization
        """
        super(ResNetDetector, self).__init__()
        
        self.model_name = model_name
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        
        # Load base ResNet model
        self._load_base_model(pretrained)
        
        # Add custom classification head
        self._build_classification_head()
        
    def _load_base_model(self, pretrained: bool):
        """Load base ResNet model."""
        try:
            if self.model_name == 'resnet50':
                self.base_model = torch.hub.load('pytorch/vision', 'resnet50', pretrained=pretrained)
            elif self.model_name == 'resnet101':
                self.base_model = torch.hub.load('pytorch/vision', 'resnet101', pretrained=pretrained)
            elif self.model_name == 'resnet152':
                self.base_model = torch.hub.load('pytorch/vision', 'resnet152', pretrained=pretrained)
            else:
                raise ValueError(f"Unsupported model: {self.model_name}")
            
            # Remove final classification layer
            self.base_model = nn.Sequential(*list(self.base_model.children())[:-1])
            
        except Exception as e:
            raise RuntimeError(f"Failed to load {self.model_name}: {e}")
    
    def _build_classification_head(self):
        """Build custom classification head."""
        # ResNet outputs 2048 features
        feature_dim = 2048
        
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(256, self.num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the model.
        
        Args:
            x: Input tensor of shape (batch_size, 3, 224, 224)
            
        Returns:
            Classification logits
        """
        # Extract features
        features = self.base_model(x).squeeze(-1).squeeze(-1)
        
        # Classify
        output = self.classifier(features)
        
        return output
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Get probability predictions."""
        with torch.no_grad():
            logits = self.forward(x)
            return F.softmax(logits, dim=1)
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Get class predictions."""
        with torch.no_grad():
            logits = self.forward(x)
            return torch.argmax(logits, dim=1)
    
    def get_attention_maps(self, x: torch.Tensor) -> torch.Tensor:
        """
        Generate attention maps for visualization.
        
        Args:
            x: Input tensor
            
        Returns:
            Attention maps
        """
        # This is a simplified attention mechanism
        # In practice, you might want to use Grad-CAM or similar methods
        with torch.no_grad():
            features = self.base_model(x)
            # Global average pooling for attention
            attention = F.adaptive_avg_pool2d(features, (1, 1))
            return attention.squeeze(-1).squeeze(-1)


class MultiScaleResNetDetector(nn.Module):
    """
    Multi-scale ResNet detector for improved deepfake detection.
    """
    
    def __init__(self, num_classes: int = 2):
        """
        Initialize multi-scale detector.
        
        Args:
            num_classes: Number of output classes
        """
        super(MultiScaleResNetDetector, self).__init__()
        
        self.num_classes = num_classes
        
        # Multiple ResNet models at different scales
        self.resnet_small = ResNetDetector('resnet50', num_classes)
        self.resnet_medium = ResNetDetector('resnet101', num_classes)
        self.resnet_large = ResNetDetector('resnet152', num_classes)
        
        # Fusion layer
        self.fusion = nn.Linear(num_classes * 3, num_classes)
        
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through multi-scale detector.
        
        Args:
            x: Input tensor
            
        Returns:
            Dictionary of predictions
        """
        # Get predictions from each scale
        pred_small = self.resnet_small(x)
        pred_medium = self.resnet_medium(x)
        pred_large = self.resnet_large(x)
        
        # Fuse predictions
        fused_features = torch.cat([pred_small, pred_medium, pred_large], dim=1)
        fused_pred = self.fusion(fused_features)
        
        return {
            'small_scale': pred_small,
            'medium_scale': pred_medium,
            'large_scale': pred_large,
            'fused': fused_pred
        }
