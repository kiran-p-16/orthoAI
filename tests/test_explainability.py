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

def test_heatmap_with_non_square_image(tmp_path):
    """Test that heatmap generation works with non-224x224 images (the critical fix)."""
    model = OrthoAIModel(num_classes=4, pretrained=False)
    explainer = GradCAMExplainer(model)
    
    img_path = tmp_path / "large.png"
    Image.new('RGB', (512, 768), color=(100, 150, 200)).save(img_path)
    
    result = explainer.generate_heatmap(str(img_path))
    overlay = result["overlay_image"]
    original = result["original_image"]
    # Overlay should match original dimensions, not 224x224
    assert overlay.size == original.size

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

def test_heatmap_various_sizes(tmp_path):
    """Test heatmap generation with various image sizes to verify resize robustness."""
    model = OrthoAIModel(num_classes=4, pretrained=False)
    explainer = GradCAMExplainer(model)
    
    for w, h in [(100, 100), (640, 480), (1024, 1024), (300, 600)]:
        img_path = tmp_path / f"img_{w}x{h}.png"
        Image.new('RGB', (w, h), color=(128, 128, 128)).save(img_path)
        result = explainer.generate_heatmap(str(img_path))
        assert result["overlay_image"].size == result["original_image"].size
