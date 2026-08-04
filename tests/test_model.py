import pytest
import torch
import os
from src.model import OrthoAIModel, save_model, load_model

def test_model_output_shape():
    model = OrthoAIModel(num_classes=4, pretrained=False)
    dummy_input = torch.randn(1, 3, 224, 224)
    output = model(dummy_input)
    assert output.shape == (1, 4)

def test_model_gradcam_layer():
    model = OrthoAIModel(num_classes=4, pretrained=False)
    layer = model.get_gradcam_target_layer()
    assert layer is not None
    assert isinstance(layer, torch.nn.Module)

def test_model_save_load(tmp_path):
    model = OrthoAIModel(num_classes=4, pretrained=False)
    save_path = tmp_path / "test_model.pth"
    save_model(model, str(save_path))
    assert save_path.exists()
    
    loaded_model = load_model(str(save_path), device='cpu', num_classes=4)
    
    # Check outputs are same
    dummy_input = torch.randn(1, 3, 224, 224)
    model.eval()
    loaded_model.eval()
    with torch.no_grad():
        out1 = model(dummy_input)
        out2 = loaded_model(dummy_input)
    assert torch.allclose(out1, out2, atol=1e-5)

def test_model_pretrained_initialization():
    model = OrthoAIModel(num_classes=4, pretrained=True)
    assert model.backbone is not None
