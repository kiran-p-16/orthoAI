import pytest
import torch
from PIL import Image
from src.model import OrthoAIModel
from src.explainability import GradCAMExplainer

def test_explainer_initialization():
    model = OrthoAIModel(num_classes=4, pretrained=False)
    explainer = GradCAMExplainer(model)
    assert explainer.model == model

def test_heatmap_generation(tmp_path):
    model = OrthoAIModel(num_classes=4, pretrained=False)
    explainer = GradCAMExplainer(model)
    
    img_path = tmp_path / "dummy.png"
    Image.new('RGB', (224, 224), color=(128, 128, 128)).save(img_path)
    
    result = explainer.generate_heatmap(str(img_path))
    assert "overlay_image" in result
    assert "original_image" in result
    assert "probabilities" in result
    assert "predicted_class" in result
    assert "confidence" in result

def test_heatmap_overlay_shape(tmp_path):
    model = OrthoAIModel(num_classes=4, pretrained=False)
    explainer = GradCAMExplainer(model)
    
    img_path = tmp_path / "dummy2.png"
    Image.new('RGB', (224, 224), color=(128, 128, 128)).save(img_path)
    
    result = explainer.generate_heatmap(str(img_path))
    overlay = result["overlay_image"]
    assert overlay.size == (224, 224)

def test_predictions_sum_to_one(tmp_path):
    model = OrthoAIModel(num_classes=4, pretrained=False)
    explainer = GradCAMExplainer(model)
    
    img_path = tmp_path / "dummy3.png"
    Image.new('RGB', (224, 224), color=(128, 128, 128)).save(img_path)
    
    result = explainer.generate_heatmap(str(img_path))
    probs = result["probabilities"]
    assert abs(sum(probs.values()) - 1.0) < 1e-4
