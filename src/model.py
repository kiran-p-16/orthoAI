"""
Model module for OrthoAI.
"""
import torch
import torch.nn as nn
from torchvision import models
import os
import logging
from typing import Dict, Any

from src import CLASS_NAMES

logger = logging.getLogger(__name__)

class OrthoAIModel(nn.Module):
    """
    OrthoAI Model utilizing ResNet50 backbone.
    """
    def __init__(self, num_classes: int = 4, pretrained: bool = True):
        """
        Initialize the OrthoAIModel.
        
        Args:
            num_classes (int): Number of output classes. Defaults to 4.
            pretrained (bool): Whether to use pretrained weights. Defaults to True.
        """
        super().__init__()
        # Load ResNet50
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet50(weights=weights)
        
        # Replace fc layer
        self.backbone.fc = nn.Identity()
        
        # Create classifier
        self.classifier = nn.Sequential(
            nn.Linear(2048, 1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, num_classes)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x (torch.Tensor): Input tensor.
            
        Returns:
            torch.Tensor: Output logits.
        """
        features = self.backbone(x)
        return self.classifier(features)
        
    def get_gradcam_target_layer(self) -> nn.Module:
        """
        Get the target layer for Grad-CAM.
        
        Returns:
            nn.Module: Target layer.
        """
        return self.backbone.layer4[-1]

def load_model(checkpoint_path: str, device = 'cpu', num_classes: int = 4) -> OrthoAIModel:
    """
    Load a saved model checkpoint.
    
    Args:
        checkpoint_path (str): Path to the checkpoint file.
        device (str): Device to map the model to. Defaults to 'cpu'.
        num_classes (int): Number of output classes. Defaults to 4.
        
    Returns:
        OrthoAIModel: The loaded model in evaluation mode.
    """
    model = OrthoAIModel(num_classes=num_classes, pretrained=False)
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")
        
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        # Fallback if the raw state dict was saved
        model.load_state_dict(checkpoint)
        
    model.to(device)
    model.eval()
    logger.info(f"Model loaded from {checkpoint_path} on {device}")
    
    return model

def save_model(model: OrthoAIModel, path: str, epoch: int = 0, accuracy: float = 0.0) -> None:
    """
    Save the model state dict and metadata.
    
    Args:
        model (OrthoAIModel): Model to save.
        path (str): Destination path for the checkpoint.
        epoch (int): Current epoch. Defaults to 0.
        accuracy (float): Current accuracy. Defaults to 0.0.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    checkpoint: Dict[str, Any] = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'accuracy': accuracy,
        'classes': CLASS_NAMES
    }
    torch.save(checkpoint, path)
    logger.info(f"Model saved to {path} (Epoch: {epoch}, Acc: {accuracy:.4f})")
